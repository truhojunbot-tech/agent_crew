"""``HybridMemoryStorage(read_only=True)`` never changes the store it reads (#1493)."""
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from agent_crew.memory_capture import backfill_document_pointers, backfill_task_outcomes
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import (
    MemoryRecord, MemoryScope, MemoryStoreReadOnly, MemoryWriteRefused, SQLiteMemoryStorage,
)
from agent_crew.memory_vectors import StorageRole

SCOPE = MemoryScope(project="alfred")
TABLES = ("adr001_memory", "adr001_fts_data", "adr001_vec")


class Embedder:
    model_id = "test-model"

    def __call__(self, text):
        return [1.0, 0.0]


def record(key, text, layer="episodic", project="alfred"):
    return MemoryRecord(layer, key, {"text": text}, MemoryScope(project=project))


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source" / "memory.db"
    path.parent.mkdir()
    store = HybridMemoryStorage(str(path), embedder=Embedder())
    for index in range(12):
        store.put(record(f"k{index}", "signal " * (index % 4 + 1) + f"filler{index}"))
    store.put(record("pattern", "signal pattern", layer="failure_pattern"))
    store.put(record("foreign", "signal", project="other"))
    with sqlite3.connect(path) as db:  # A real vector row, so its count can move.
        columns = [r for r in db.execute("PRAGMA table_info(adr001_vec)") if r[3] or r[5]]
        db.execute(f"INSERT INTO adr001_vec({','.join(c[1] for c in columns)}) "
                   f"VALUES ({','.join('?' * len(columns))})", [1] * len(columns))
    db.close()
    return path


def copy(source, tmp_path, name):
    target = tmp_path / name / "memory.db"
    target.parent.mkdir()
    shutil.copy(source, target)
    return target


def make_wal(path):
    db = sqlite3.connect(path)
    assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    db.close()
    assert os.listdir(path.parent) == ["memory.db"]


def files(path):
    """Every file beside the store: sha256 of the database, size of the rest."""
    return {entry.name: (entry.stat().st_size,
                         hashlib.sha256(entry.read_bytes()).hexdigest()
                         if entry == path or entry.name.endswith("-wal") else None)
            for entry in path.parent.iterdir()}


def counts(path, tmp_path):
    probe = tmp_path / "probe.db"  # Count on a copy: the check must not touch the store.
    shutil.copy(path, probe)
    with sqlite3.connect(probe) as db:
        result = [db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in TABLES]
    db.close()
    probe.unlink()
    return result


def rows(result):
    return [(r["layer"], r["key"], r["value"]) for r in result["head"] + result["middle"]]


def hybrid(store, query="signal filler3"):
    return store.retrieve_ranked(SCOPE, query, "implementer", 20, 20000)


def fallback(store, query="signal"):
    """The degraded branch of ``retrieve_ranked``, plus the plain search."""
    with pytest.MonkeyPatch.context() as patch:
        def fail(*args, **kwargs):
            raise sqlite3.OperationalError("ranking failed")
        patch.setattr(store, "_rank_middle", fail)
        degraded = hybrid(store, query)
    assert degraded["mode"] == "fallback"
    return rows(degraded), [(r.layer, r.key, r.value) for r in store.retrieve(SCOPE, query)]


@pytest.mark.parametrize("wal", [False, True])
def test_reads_leave_bytes_sidecars_and_counts_unchanged(source, tmp_path, wal):
    path = copy(source, tmp_path, "ro")
    if wal:
        make_wal(path)
    before, before_counts = files(path), counts(path, tmp_path)
    assert all(before_counts)
    store = HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True)
    assert files(path) == before
    assert rows(hybrid(store))
    assert files(path) == before
    assert all(fallback(store))
    assert files(path) == before
    assert counts(path, tmp_path) == before_counts


@pytest.mark.parametrize("wal", [False, True])
@pytest.mark.parametrize("query", ["signal filler3", "filler7", "signal", "nothingmatches"])
def test_same_rows_and_order_as_default_mode(source, tmp_path, query, wal):
    paths = [copy(source, tmp_path, name) for name in ("ro", "rw")]
    if wal:
        for path in paths:
            make_wal(path)
    read_only = HybridMemoryStorage(str(paths[0]), embedder=Embedder(), read_only=True)
    default = HybridMemoryStorage(str(paths[1]), embedder=Embedder())
    left, right = hybrid(read_only, query), hybrid(default, query)
    assert rows(left) == rows(right)
    assert left["mode"] == right["mode"] == "lexical_only"
    assert left["head_hash"] == right["head_hash"]
    assert fallback(read_only, query) == fallback(default, query)


@pytest.mark.parametrize("wal", [False, True])
def test_file_mode_0444(source, tmp_path, wal):
    path = copy(source, tmp_path, "ro")
    if wal:
        make_wal(path)
    os.chmod(path, 0o444)
    before = files(path)
    store = HybridMemoryStorage(str(path), embedder=None, read_only=True)
    assert rows(hybrid(store)) and all(fallback(store))
    assert files(path) == before


def break_store(path, how):
    if how == "missing_file":
        path.unlink()
        return
    if how == "legacy":
        path.unlink()
        SQLiteMemoryStorage(str(path))
        return
    with sqlite3.connect(path) as db:
        if how == "no_fts":
            for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
                db.execute(f'DROP TRIGGER "{name}"')
            db.execute("DROP TABLE adr001_fts")
        else:
            db.execute("DELETE FROM adr001_migrations WHERE name='hybrid_index_v1'")
    db.close()


@pytest.mark.parametrize("how,reason", [
    ("no_fts", "schema_incomplete"), ("legacy", "schema_incomplete"),
    ("no_marker", "schema_incomplete"), ("missing_file", "error")])
def test_incomplete_store_is_a_typed_fallback_not_a_migration(source, tmp_path, how, reason):
    path = copy(source, tmp_path, "ro")
    break_store(path, how)
    before = files(path)
    result = hybrid(HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True))
    assert result["status"] == "PARTIAL"
    assert reason in str(result)
    assert rows(result) == []
    assert files(path) == before


WRITES = {
    "put": lambda s: s.put(record("new", "signal")),
    "put_many": lambda s: s.put_many([record("new", "signal")]),
    "put_many_shadow": lambda s: s.put_many_shadow([record("new", "signal")]),
    "backfill": lambda s: s.backfill(),
    "backfill_vectors": lambda s: s.backfill_vectors(),
    "ingest_vectors": lambda s: s.ingest_vectors(),
    "maintain_vectors": lambda s: s.maintain_vectors(),
    "capture_outcomes": lambda s: backfill_task_outcomes(s, []),
    "capture_documents": lambda s: backfill_document_pointers(s, []),
}


@pytest.mark.parametrize("name", WRITES)
def test_every_write_is_refused_typed(source, tmp_path, name):
    path = copy(source, tmp_path, "ro")
    store = HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True)
    before = files(path)
    with pytest.raises(MemoryStoreReadOnly) as refused:
        WRITES[name](store)
    assert isinstance(refused.value, MemoryWriteRefused)
    assert refused.value.reason == "READ_ONLY_STORE"
    assert files(path) == before


def test_connections_refuse_writes_even_without_the_guards(source):
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    db = store._connect(store.path)
    try:
        assert db.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM adr001_memory")
        db.execute("PRAGMA query_only=OFF")  # mode=ro still holds on its own.
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM adr001_memory")
    finally:
        db.close()


def test_serving_role_is_refused_without_creating_its_lease(source):
    before = files(source)
    with pytest.raises(MemoryStoreReadOnly):
        HybridMemoryStorage(str(source), embedder=None, role=StorageRole.SERVING, read_only=True)
    assert files(source) == before


def test_beside_an_in_process_writer(source):
    """Reader sees commits still in the log, and never makes the writer read-only."""
    make_wal(source)
    writer = sqlite3.connect(source)
    insert = ("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
              "SELECT layer,?,?,scope,1,created+1 FROM adr001_memory WHERE key='k1'")
    try:
        writer.execute(insert, ("late", '{"text": "zebra"}'))
        writer.commit()
        store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
        before = files(source)
        assert "late" in [key for _, key, _ in rows(hybrid(store, "zebra"))]
        assert files(source) == before
        held = store._connect(store.path)
        try:
            held.execute("BEGIN")
            held.execute("SELECT count(*) FROM adr001_memory").fetchone()
            writer.execute(insert, ("later", '{"text": "zebra"}'))
            writer.commit()
        finally:
            held.close()
        assert "later" in [key for _, key, _ in rows(hybrid(store, "zebra"))]
    finally:
        writer.close()


def test_reader_opened_first_leaves_a_later_in_process_writer_writable(source):
    """SQLite shares the WAL index per process: a read-only mapping would stick."""
    make_wal(source)
    code = ("import os,sqlite3,sys\n"
            "db=sqlite3.connect(sys.argv[1])\n"
            "db.execute(\"UPDATE adr001_memory SET created=created+1\")\n"
            "db.commit()\n"
            "os._exit(0)\n")  # Die without closing: the log and its index stay behind.
    subprocess.run([sys.executable, "-c", code, str(source)], check=True, timeout=30)
    before = files(source)
    assert before["memory.db-wal"][0] and before["memory.db-shm"][0]
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    assert rows(hybrid(store))
    assert files(source) == before
    reader = store._connect(store.path)
    writer = sqlite3.connect(source)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM adr001_memory").fetchone()
        writer.execute("UPDATE adr001_memory SET created=created+1")
        writer.commit()
    finally:
        reader.close()
        writer.close()


def test_reading_does_not_drop_an_in_process_write_lock(source):
    """Closing any descriptor of a file releases this process's POSIX locks on it."""
    writer = sqlite3.connect(source)
    try:
        writer.execute("BEGIN IMMEDIATE")
        store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
        assert rows(hybrid(store))
        code = ("import sqlite3,sys\n"
                "db=sqlite3.connect(sys.argv[1],timeout=0)\n"
                "try: db.execute('BEGIN IMMEDIATE')\n"
                "except sqlite3.OperationalError: print('locked')\n")
        other = subprocess.run([sys.executable, "-c", code, str(source)],
                               capture_output=True, text=True, timeout=30)
        assert other.stdout.strip() == "locked"
    finally:
        writer.close()


def test_log_without_its_index_is_a_typed_fallback(source, tmp_path):
    make_wal(source)
    writer = sqlite3.connect(source)
    target = tmp_path / "ro" / "memory.db"
    target.parent.mkdir()
    try:
        writer.execute("UPDATE adr001_memory SET created=created+1")
        writer.commit()
        shutil.copy(source, target)
        shutil.copy(f"{source}-wal", f"{target}-wal")
    finally:
        writer.close()
    before = files(target)
    result = hybrid(HybridMemoryStorage(str(target), embedder=None, read_only=True))
    assert result["status"] == "PARTIAL" and rows(result) == []
    assert files(target) == before
