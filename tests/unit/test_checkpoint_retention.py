"""#1088 — checkpoint history is bounded independently for each logical family."""
import json
import logging
import sqlite3
import threading

import pytest

from agent_crew import memory_runtime as mr

FLAG = "AGENT_CREW_CHECKPOINT_RETENTION"
SCOPE = mr.MemoryScope(project="athena")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv(FLAG + "_N", "2")
    monkeypatch.setenv(FLAG + "_BATCH_SIZE", "3")
    return mr.SQLiteMemoryStorage(str(tmp_path / "memory.db"))


def history(store, key="state", scope=SCOPE, count=7, layer="checkpoint"):
    for version in range(1, count + 1):
        store.put(mr.MemoryRecord(layer, key, {"v": version}, scope, version))


def rows(store):
    with sqlite3.connect(store.path) as db:
        return db.execute("SELECT layer,key,scope,version,value FROM adr001_memory "
                          "ORDER BY rowid").fetchall()


def test_retains_head_and_n_per_logical_key_and_full_scope(store, monkeypatch, caplog):
    sibling = mr.MemoryScope(project="athena", task_id="other")
    history(store)
    history(store, scope=sibling, count=4)
    history(store, key="state@v-neighbour", count=5)
    history(store, key="short", count=2)
    for layer in ("authoritative", "procedural", "episodic", "decision", "failure_pattern"):
        history(store, layer=layer)
    store.put(mr.MemoryRecord("authoritative", "owner:message", {"text": "owner"}, SCOPE))
    with sqlite3.connect(store.path) as db:
        mr.build_family_index(db)
        db.execute("UPDATE adr001_memory SET value=? WHERE layer='checkpoint' AND version=1",
                   (json.dumps({"v": "한글"}, ensure_ascii=False),))
    before = rows(store)
    last_pruned = {("state", ""): 4, ("state", "other"): 1, ("state@v-neighbour", ""): 2}
    victims = []
    for row in before:
        layer, key, scope, version, _ = row
        family = (mr._logical_revision_key(key), json.loads(scope)["task_id"])
        if layer == "checkpoint" and version <= last_pruned.get(family, 0):
            victims.append(row)
    caplog.set_level(logging.INFO, logger=mr.__name__)
    for mode in ("dry-run", "on"):
        monkeypatch.setenv(FLAG, mode)
        caplog.clear()
        mr.prune_checkpoint_revisions(store.path)
        if mode == "dry-run":
            assert rows(store) == before
        for scope in {r[2] for r in victims}:
            sizes = [len(r[4].encode()) for r in victims if r[2] == scope]
            assert any(scope in line and f"pruned_rows={len(sizes)}" in line and
                       f"freed_bytes={sum(sizes)}" in line for line in caplog.messages)
    assert rows(store) == [r for r in before if r not in victims]
    assert store.retrieve(SCOPE, exact_key="state", layers={"checkpoint"})[0].version == 7
    caplog.clear()
    mr.prune_checkpoint_revisions(store.path)
    assert "pruned_rows=0 freed_bytes=0" in caplog.text
    assert rows(store) == [r for r in before if r not in victims]


def test_each_delete_batch_commits_before_the_next(store, monkeypatch):
    history(store, count=11)
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(FLAG + "_N", "0")
    connect = sqlite3.connect
    visible = []
    plans = []

    def trace(db, sql):
        if sql.startswith("DELETE"):
            plans.append([r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql)])
        if sql == "COMMIT":
            # An independent reader still sees the previous committed batch.
            with connect(store.path) as reader:
                visible.append(reader.execute("SELECT count(*) FROM adr001_memory").fetchone()[0])

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(lambda sql: trace(db, sql))
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    mr.prune_checkpoint_revisions(store.path)
    assert visible == [11, 8, 5, 2]
    assert len(plans) == 4
    for plan in plans:
        assert any("SEARCH adr001_memory USING INTEGER PRIMARY KEY (rowid=?)" in p for p in plan)
    assert [r[3] for r in rows(store)] == [11]


def test_batch_rechecks_supersession_before_deleting(store, monkeypatch):
    history(store, count=8)
    monkeypatch.setenv(FLAG, "on")
    with sqlite3.connect(store.path) as db:
        # Change a candidate after ranking but before the second batch.
        db.execute("""CREATE TRIGGER restore_checkpoint AFTER DELETE ON adr001_memory
                      WHEN old.version=1 BEGIN
                      UPDATE adr001_memory SET superseded_by=NULL WHERE version=4;
                      END""")
    mr.prune_checkpoint_revisions(store.path)
    assert [r[3] for r in rows(store)] == [4, 6, 7, 8]


def test_failed_batch_keeps_prior_commits_and_reports_only_those(store, monkeypatch, caplog):
    history(store, count=10)
    monkeypatch.setenv(FLAG, "on")
    caplog.set_level(logging.INFO, logger=mr.__name__)
    with sqlite3.connect(store.path) as db:
        db.execute("""CREATE TRIGGER fail_batch BEFORE DELETE ON adr001_memory
                      WHEN old.version=5 BEGIN SELECT RAISE(ABORT, 'blocked'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="blocked"):
        mr.prune_checkpoint_revisions(store.path)
    assert [r[3] for r in rows(store)] == list(range(4, 11))
    assert "pruned_rows=3 freed_bytes=24" in caplog.text
    with sqlite3.connect(store.path) as db:
        db.execute("DROP TRIGGER fail_batch")
    mr.prune_checkpoint_revisions(store.path)
    assert [r[3] for r in rows(store)] == [8, 9, 10]


@pytest.mark.parametrize("mode", [None, "off", "typo", "dry-run"])
def test_disabled_and_dry_run_do_not_modify_database(store, mode, monkeypatch, caplog):
    history(store)
    if mode:
        monkeypatch.setenv(FLAG, mode)
    before = rows(store)
    caplog.set_level(logging.INFO, logger=mr.__name__)
    mr.prune_checkpoint_revisions(store.path)
    assert rows(store) == before
    if mode == "dry-run":
        assert "dry_run=True" in caplog.text
        assert "pruned_rows=4 freed_bytes=32" in caplog.text


@pytest.mark.parametrize("setting,value", [("_N", "-1"), ("_N", "bad"), ("_BATCH_SIZE", "0")])
def test_bad_configuration_fails_closed(store, monkeypatch, setting, value):
    history(store)
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(FLAG + setting, value)
    mr.prune_checkpoint_revisions(store.path)
    assert len(rows(store)) == 7


def test_serve_runs_retention_on_existing_db(store, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from agent_crew import server

    history(store)
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.delenv("AGENT_CREW_MEMORY_DB", raising=False)
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", store.path)
    finished = threading.Event()
    prune = mr.prune_checkpoint_revisions

    def run(path):
        prune(path)
        finished.set()

    monkeypatch.setattr(server, "prune_checkpoint_revisions", run)
    app = server.create_app(str(tmp_path / "tasks.db"), watchdog_disabled=True,
                            anomaly_disabled=True)
    with TestClient(app):
        assert finished.wait(timeout=5)
        assert [r[3] for r in rows(store)] == [5, 6, 7]
