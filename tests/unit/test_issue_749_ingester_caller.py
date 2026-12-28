"""Configured ADR-001 backfill callers (#749)."""
import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import conformance_gate, memory_capture, memory_ingest
from agent_crew.memory_runtime import SQLiteMemoryStorage
from agent_crew.server import create_app
from tests.unit.test_issue_615_server_merge_gate import _submit_test
from tests.unit.test_task_outcome_corpus import task_db_at

ROOT = Path(__file__).resolve().parents[2]
ENV = "AGENT_CREW_MEMORY_INGEST_CONFIG"
CORE = "truhojunbot-tech/quota-core"
OPS = "truhojunbot-tech/quota-ops"
SECRET = "ghp_" + "x" * 36


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _repo(root, *paths):
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    for path in paths:
        doc = root / path
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text(f"# Policy\n\n{SECRET}\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "policy")
    return str(root)


def _tasks(path, count=1):
    task_db_at(path)
    with sqlite3.connect(path) as db:
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            (f"review-{i}", "review", "approved", "main", "{}", "completed",
             i, "agent_crew", SECRET, "approve", json.dumps([{"detail": SECRET}]), None)
            for i in range(count)])
    return str(path)


def _config(tmp_path, **options):
    db = tmp_path / "memory.db"
    SQLiteMemoryStorage(str(db))
    config = tmp_path / "ingest.json"
    config.write_text(json.dumps({"memory_db": str(db), **options}))
    return str(config)


def _cli(config):
    return subprocess.run([sys.executable, "-m", "agent_crew.memory_ingest", "--config", config],
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                          text=True, capture_output=True, check=False, timeout=15)


def test_quota_layouts_need_configured_patterns_and_keep_project_scope(tmp_path):
    repos = {CORE: _repo(tmp_path / "core", "docs/context-economics.md"),
             OPS: _repo(tmp_path / "ops", "docs/tokenomics-completion-plan.md")}
    assert memory_ingest.run_configured_ingest(_config(tmp_path, repos=repos)) == (0, 0)
    patterns = json.loads((ROOT / "deploy/memory_ingest.example.json").read_text())["doc_patterns"]
    config = _config(tmp_path, repos=repos, doc_patterns=patterns)
    assert memory_ingest.run_configured_ingest(config) == (0, 2)
    assert memory_ingest.run_configured_ingest(config) == (0, 0)
    with sqlite3.connect(tmp_path / "memory.db") as db:
        rows = db.execute("SELECT value,scope FROM adr001_memory").fetchall()
    assert SECRET not in str(rows)
    assert {(json.loads(v)["repo"], json.loads(s)["project"]) for v, s in rows} == {
        (CORE, "quota-core"), (OPS, "quota-ops")}


@pytest.mark.parametrize("bad_kind", ["missing", "fetch"])
def test_bad_repo_does_not_block_later_valid_repo(tmp_path, caplog, bad_kind):
    bad = tmp_path / "missing"
    if bad_kind == "fetch":
        _repo(bad, "CLAUDE.md")
        _git(bad, "remote", "add", "origin", str(tmp_path / "no-remote.git"))
    config = _config(tmp_path, repos={OPS: str(bad), CORE: _repo(tmp_path / "good", "CLAUDE.md")})
    with caplog.at_level(logging.INFO):
        assert memory_ingest.run_configured_ingest(config) == (0, 1)
    assert f"repo {OPS} failed" in caplog.text
    assert f"failed_repos=['{OPS}']" in caplog.text


def test_cli_bad_task_db_does_not_block_good_db_or_document_pass(tmp_path):
    missing = tmp_path / "missing-tasks.db"
    config = _config(tmp_path, task_dbs=[str(missing), _tasks(tmp_path / "good.db")],
                     repos={CORE: _repo(tmp_path / "repo", "CLAUDE.md")})
    result = _cli(config)
    assert result.returncode == 0, result.stderr
    assert str(missing) in result.stderr and not missing.exists()
    with sqlite3.connect(tmp_path / "memory.db") as db:
        rows = db.execute("SELECT key,value,scope FROM adr001_memory").fetchall()
    assert SECRET not in str(rows)
    assert {(key.split(":")[0], json.loads(scope)["project"]) for key, _, scope in rows} == {
        ("doc", "quota-core"), ("task_outcome", "agent_crew")}


def test_two_servers_skip_overlapping_run(tmp_path, monkeypatch):
    config = _config(tmp_path, repos={CORE: _repo(tmp_path / "repo", "CLAUDE.md")})
    entered, release = threading.Event(), threading.Event()
    backfill = memory_ingest.backfill_document_pointers

    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return backfill(*args, **kwargs)

    monkeypatch.setattr(memory_ingest, "backfill_document_pointers", pause)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(memory_ingest.run_configured_ingest, config)
        try:
            assert entered.wait(3)
            assert memory_ingest.run_configured_ingest(config) is None
        finally:
            release.set()
        assert first.result() == (0, 1)
    with sqlite3.connect(tmp_path / "memory.db") as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone() == (1,)


def test_nonexistent_memory_database_is_not_created(tmp_path):
    missing = tmp_path / "typo" / "memory.db"
    config = _config(tmp_path, memory_db=str(missing))
    with pytest.raises(FileNotFoundError):
        memory_ingest.run_configured_ingest(config)
    result = _cli(config)
    assert result.returncode != 0 and str(missing) in result.stderr
    assert not missing.parent.exists()


@pytest.mark.parametrize("change", [
    {}, {"memory_db": ""}, {"memory_db": None}, {"task_dbs": "bad"},
    {"task_dbs": [12]}, {"repos": []}, {"repos": {"repo": 12}},
    {"interval_seconds": 59}, {"interval_seconds": 3601}, {"interval_seconds": True},
    {"batch_size": 0}, {"batch_size": True}, {"batch_size": 1.2},
    {"explicit_files": {CORE: [1]}}, {"historic_files": {CORE: [["path"]]}},
    {"doc_patterns": {CORE: "*.md"}}, {"doc_patterns": {CORE: [None]}},
])
def test_load_config_rejects_invalid_fields(tmp_path, change):
    config = tmp_path / "ingest.json"
    config.write_text(json.dumps({"memory_db": "memory.db", "repos": {CORE: "repo"},
                                  **change} if change else {}))
    with pytest.raises(ValueError):
        memory_ingest.load_config(str(config))


@pytest.mark.parametrize("mode", ["valid", "invalid", "unset"])
def test_lifespan_only_starts_valid_schedule(tmp_path, monkeypatch, caplog, mode):
    config = _config(tmp_path, interval_seconds=5 if mode == "invalid" else 60)
    started = threading.Event()
    calls = []

    async def periodic(path, interval, *, own_project, events_path):
        assert events_path == str(tmp_path / "context_events.jsonl")
        calls.append((path, interval, own_project))
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(memory_ingest, "periodic_ingest", periodic)
    if mode == "unset":
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, config)
    with TestClient(create_app(str(tmp_path / "tasks.db"), project="agent_crew",
                               watchdog_disabled=True, anomaly_disabled=True)):
        if mode == "valid":
            assert started.wait(3)
    assert calls == ([(config, 60, "agent_crew")] if mode == "valid" else [])
    assert ("memory ingest schedule configuration invalid" in caplog.text) == (mode == "invalid")


def test_periodic_caller_logs_failed_tick_and_retries(monkeypatch, caplog):
    calls = []

    def fail(path, *, own_project, events_path):
        calls.append(path)
        raise RuntimeError("ingest failure")

    async def sleep(interval):
        assert interval == 60
        if len(calls) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(memory_ingest, "run_configured_ingest", fail)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(memory_ingest.periodic_ingest("configured.json", 60))
    assert calls == ["configured.json"] * 2
    assert "ingest failure" in caplog.text


@pytest.mark.parametrize("status", ["open", "merged", "unset"])
def test_server_merge_refreshes_published_doc_unless_disabled(tmp_path, monkeypatch, status):
    remote, checkout = tmp_path / "remote", tmp_path / "checkout"
    _repo(remote, "docs/context-economics.md")
    _git(tmp_path, "clone", "-q", str(remote), str(checkout))
    config = _config(tmp_path, repos={CORE: str(checkout)}, doc_patterns={CORE: ["docs/*.md"]})
    assert memory_ingest.run_configured_ingest(config) == (0, 1)
    (remote / "docs/context-economics.md").write_text("# Revised policy\n")
    _git(remote, "commit", "-qam", "merged change")
    revised = _git(remote, "rev-parse", "HEAD")
    if status == "unset":
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, config)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr(conformance_gate, "_conformance_gate_allows_merge", lambda *a, **kw: True)
    # Only the merge path can deliver the new commit in this test.
    async def no_tick(*args, **kwargs):
        pass

    monkeypatch.setattr(memory_ingest, "periodic_ingest", no_tick)
    workers, launched = [], []
    launch = memory_ingest.launch_postmerge_ingest
    monkeypatch.setattr(memory_ingest, "launch_postmerge_ingest",
                        lambda path, **kwargs: (launched.append(kwargs),
                                                workers.append(launch(path, **kwargs))))
    _, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                            change_type="modify", pr_status="merged" if status == "merged" else "open")
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive()
    assert ("merge" in calls) == (status != "merged")
    assert len(workers) == int(status != "unset")
    assert all(Path(kwargs["events_path"]).name == "context_events.jsonl" for kwargs in launched)
    with sqlite3.connect(tmp_path / "memory.db") as db:
        keys = [r[0] for r in db.execute("SELECT key FROM adr001_memory")]
    assert (f"doc:{CORE}:docs/context-economics.md@{revised}" in keys) == (status != "unset")


def test_cron_is_inert():
    lines = (ROOT / "deploy/cron/memory_ingest.cron").read_text().splitlines()
    assert any("python -m agent_crew.memory_ingest --config" in line for line in lines)
    assert all(not line.strip() or line.lstrip().startswith("#") for line in lines)


def test_batch_lock_duration_and_reader_visibility(tmp_path, monkeypatch):
    config = _config(tmp_path, batch_size=2, task_dbs=[_tasks(tmp_path / "tasks.db", 5)],
                     repos={CORE: _repo(tmp_path / "repo", *(f"docs/specs/{i}.md" for i in range(5)))})
    memory = str(tmp_path / "memory.db")
    connect = sqlite3.connect
    durations, visible = [], []

    def read_count():
        with closing(connect(memory, timeout=0)) as reader:
            return reader.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]

    class TimedWriter(sqlite3.Connection):
        def execute(self, sql, *args):
            result = super().execute(sql, *args)
            if sql == "BEGIN IMMEDIATE":
                self.started = time.monotonic()
            return result

        def commit(self):
            writing = self.in_transaction
            super().commit()
            if writing:
                durations.append(time.monotonic() - self.started)
                visible.append(pool.submit(read_count).result(timeout=2))

    def timed_connect(path, *args, **kwargs):
        if str(path) == memory:
            kwargs["factory"] = TimedWriter
        return connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", timed_connect)
    with ThreadPoolExecutor(1) as pool:
        assert memory_ingest.run_configured_ingest(config) == (5, 5)
    assert visible == [2, 4, 5, 7, 9, 10]
    assert max(durations) <= 5


def test_over_budget_batch_rolls_back_and_can_retry(tmp_path, monkeypatch, caplog):
    config = _config(tmp_path, task_dbs=[_tasks(tmp_path / "tasks.db", 3)])
    with monkeypatch.context() as patch:
        patch.setattr(memory_capture, "_BACKFILL_WRITE_SECONDS", 0)
        assert memory_ingest.run_configured_ingest(config) == (0, 0)
    assert "task DB" in caplog.text
    with sqlite3.connect(tmp_path / "memory.db") as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone() == (0,)
    assert memory_ingest.run_configured_ingest(config) == (3, 0)


def test_configured_historic_and_explicit_sources(tmp_path):
    root = tmp_path / "repo"
    _repo(root, "old.md")
    old = _git(root, "rev-parse", "HEAD")
    _git(root, "rm", "-q", "old.md")
    _git(root, "commit", "-qm", "removed")
    (root / "local.json").write_text(json.dumps({"verdict": SECRET}))
    config = _config(tmp_path, repos={CORE: str(root)}, explicit_files={CORE: ["local.json"]},
                     historic_files={CORE: [["old.md", old[:10]]]})
    assert memory_ingest.run_configured_ingest(config) == (0, 2)
    assert memory_ingest.run_configured_ingest(config) == (0, 0)
    with sqlite3.connect(tmp_path / "memory.db") as db:
        values = [json.loads(r[0]) for r in db.execute("SELECT value FROM adr001_memory")]
    assert SECRET not in str(values)
    assert {(v["path"], v["source_state"]) for v in values} == {
        ("old.md", "committed"), ("local.json", "working_file")}
