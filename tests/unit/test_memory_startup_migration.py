"""#1158: startup migrations are durable, atomic and bounded on subsequent opens."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from agent_crew.memory_runtime import SQLiteMemoryStorage

MARKER = "generation_zero_v1"


def legacy_db(path, generation=0):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE adr001_memory (layer TEXT,key TEXT,value TEXT,scope TEXT,"
                   "version INTEGER,created REAL, PRIMARY KEY(layer,key,scope))")
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                   ("procedural", "rule", "{}", json.dumps({"project": "p",
                    "context_generation": generation}), 1, 1.0))


def marker(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT name FROM adr001_migrations WHERE name=?", (MARKER,)).fetchone()


def trace_connections(monkeypatch):
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    return statements


def test_legacy_migrates_once(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    legacy_db(path)
    SQLiteMemoryStorage(str(path))
    assert marker(path) == (MARKER,)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT json_extract(scope,'$.context_generation') FROM adr001_memory").fetchall() == [(None,)]
    statements = trace_connections(monkeypatch)
    SQLiteMemoryStorage(str(path))
    assert not any("FROM adr001_memory" in sql for sql in statements)


def test_old_migrated_database_is_marked_without_data_change(tmp_path):
    path = tmp_path / "old.db"
    legacy_db(path, generation=None)
    # #716 adds a nullable ``incarnation`` column on open: a schema addition,
    # not a data change. Every legacy column must be untouched and the new
    # column must carry no value for an existing row.
    legacy = "SELECT rowid,layer,key,value,scope,version,created FROM adr001_memory"
    with sqlite3.connect(path) as db:
        before = db.execute(legacy).fetchall()
    SQLiteMemoryStorage(str(path))
    assert marker(path) == (MARKER,)
    with sqlite3.connect(path) as db:
        assert db.execute(legacy).fetchall() == before
        assert db.execute("SELECT incarnation FROM adr001_memory").fetchall() == [(None,)] * len(before)


def test_migration_failure_rolls_back_rows_and_marker(tmp_path, monkeypatch):
    path = tmp_path / "failed.db"
    legacy_db(path)
    migrate = SQLiteMemoryStorage._migrate_legacy_generation_zero

    def fail(db):
        migrate(db)
        raise RuntimeError("simulated crash before commit")

    monkeypatch.setattr(SQLiteMemoryStorage, "_migrate_legacy_generation_zero", staticmethod(fail))
    with pytest.raises(RuntimeError, match="simulated crash"):
        SQLiteMemoryStorage(str(path))
    assert marker(path) is None
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT json_extract(scope,'$.context_generation') FROM adr001_memory").fetchone() == (0,)
    monkeypatch.setattr(SQLiteMemoryStorage, "_migrate_legacy_generation_zero", staticmethod(migrate))
    SQLiteMemoryStorage(str(path))
    assert marker(path) == (MARKER,)


def test_concurrent_constructors_migrate_once(tmp_path, monkeypatch):
    path = tmp_path / "concurrent.db"
    legacy_db(path)
    migrate = SQLiteMemoryStorage._migrate_legacy_generation_zero
    calls = []
    barrier = threading.Barrier(2)

    def tracked(db):
        calls.append(1)
        migrate(db)

    monkeypatch.setattr(SQLiteMemoryStorage, "_migrate_legacy_generation_zero", staticmethod(tracked))

    def open_store():
        barrier.wait(timeout=10)
        return SQLiteMemoryStorage(str(path))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: open_store(), range(2)))
    assert calls == [1]
    assert marker(path) == (MARKER,)


def test_existing_does_not_write_marker(tmp_path, monkeypatch):
    path = tmp_path / "readonly.db"
    legacy_db(path)
    statements = trace_connections(monkeypatch)
    SQLiteMemoryStorage.existing(str(path))
    assert statements == ["PRAGMA table_info(adr001_memory)"]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='adr001_migrations'").fetchone() is None


@pytest.mark.parametrize("hybrid", [False, True])
def test_second_open_large_database_is_bounded(tmp_path, monkeypatch, hybrid):
    from agent_crew.memory_hybrid import HybridMemoryStorage

    storage = HybridMemoryStorage if hybrid else SQLiteMemoryStorage
    path = tmp_path / "large.db"
    storage(str(path))
    with sqlite3.connect(path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                       (("procedural", str(i), json.dumps({"text": "x" * 65536}),
                         '{"project":"p"}', 1, 1.0) for i in range(800)))
    assert path.stat().st_size > 50_000_000
    statements = trace_connections(monkeypatch)

    def rchar():
        return int(dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())["rchar"])

    before = rchar() if Path("/proc/self/io").exists() else None
    storage(str(path))
    if before is not None:
        read_bytes = rchar() - before
        print(f"{storage.__name__}: second-open rchar={read_bytes} bytes")
        assert read_bytes < 10_000_000
    assert not any("FROM adr001_memory" in sql or "count(*)" in sql.lower()
                   for sql in statements)


def test_hybrid_migration_failure_is_atomic(tmp_path, monkeypatch):
    from agent_crew import memory_hybrid

    path = tmp_path / "hybrid-failed.db"
    legacy_db(path, generation=None)
    SQLiteMemoryStorage(str(path))
    ensure = memory_hybrid.ensure_index_schema

    def fail(db):
        ensure(db)
        raise RuntimeError("after hybrid backfill")

    monkeypatch.setattr(memory_hybrid, "ensure_index_schema", fail)
    with pytest.raises(RuntimeError, match="after hybrid backfill"):
        memory_hybrid.HybridMemoryStorage(str(path))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT 1 FROM adr001_migrations WHERE name='hybrid_index_v1'").fetchone() is None
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='adr001_fts'").fetchone() is None
        assert "invalidated_at" not in {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}
    monkeypatch.setattr(memory_hybrid, "ensure_index_schema", ensure)
    memory_hybrid.HybridMemoryStorage(str(path))


def test_daily_backup_does_not_gate_health(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from agent_crew import memory_hybrid
    from agent_crew.server import create_app

    path = tmp_path / "hybrid.db"
    memory_hybrid.HybridMemoryStorage(str(path))
    monkeypatch.setenv("AGENT_CREW_MEMORY_BACKEND", "hybrid")
    monkeypatch.setenv("AGENT_CREW_MEMORY_DB", str(path))
    started, release = threading.Event(), threading.Event()

    def slow_backup(path):
        started.set()
        assert release.wait(timeout=10)

    monkeypatch.setattr(memory_hybrid, "backup_daily", slow_backup)
    app = create_app(str(tmp_path / "tasks.db"), watchdog_disabled=True,
                     anomaly_disabled=True)
    assert not started.is_set()
    with TestClient(app) as client:
        try:
            assert started.wait(timeout=5)
            assert client.get("/health").status_code == 200
        finally:
            release.set()
