"""``HybridMemoryStorage(read_only=True)`` never changes the store it reads (#1493).

SQLite's own ``-wal``/``-shm`` may appear beside it, as for any ``mode=ro`` reader.
"""
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_capture import backfill_document_pointers, backfill_task_outcomes
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import (
    MemoryRecord,
    MemoryScope,
    MemoryStoreReadOnly,
    MemoryWriteRefused,
    SQLiteMemoryStorage,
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


@pytest.fixture(autouse=True)
def no_latency_budget(monkeypatch):
    """A loaded machine must not turn a proven read into a deadline fallback."""
    monkeypatch.setattr(memory_hybrid, "_DEFAULT_BUDGET_CLOCK", memory_hybrid.RetrievalBudgetClock(
        clock=lambda: 0.0, wait_event=lambda event, timeout: event.wait(60)))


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
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content(path, tmp_path):
    """Bytes of the main file, every schema object and the row counts."""
    probe = tmp_path / "probe.db"  # On a copy: the check must not touch the store.
    shutil.copy(path, probe)
    with sqlite3.connect(probe) as db:
        schema = db.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
        counts = [db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in TABLES]
    db.close()
    probe.unlink()
    assert all(counts)
    return digest(path), schema, counts


def assert_only_sqlite_files(path):
    assert set(os.listdir(path.parent)) <= {path.name, path.name + "-wal", path.name + "-shm"}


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
def test_reads_leave_content_unchanged(source, tmp_path, wal):
    path = copy(source, tmp_path, "ro")
    if wal:
        make_wal(path)
    before = content(path, tmp_path)
    store = HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True)
    assert content(path, tmp_path) == before
    assert rows(hybrid(store))
    assert content(path, tmp_path) == before
    assert all(fallback(store))
    assert content(path, tmp_path) == before
    assert_only_sqlite_files(path)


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
    before = content(path, tmp_path)
    store = HybridMemoryStorage(str(path), embedder=None, read_only=True)
    assert rows(hybrid(store)) and all(fallback(store))
    assert content(path, tmp_path) == before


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
    before = path.exists() and digest(path)
    result = hybrid(HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True))
    assert result["status"] == "PARTIAL"
    assert reason in str(result)
    assert rows(result) == []
    assert (path.exists() and digest(path)) == before
    assert_only_sqlite_files(path)


INDEXES = ("idx_adr001_owner_principle", "idx_adr001_standing_scope", "idx_adr001_candidate_facts",
           "idx_adr001_candidate_order", "idx_adr001_candidate_expiry")


def change_indexes(path, names, replacement=""):
    """Drop indexes; ``replacement`` columns recreate them under the same name."""
    with sqlite3.connect(path) as db:
        for name in names:
            db.execute(f"DROP INDEX {name}")
            if replacement:
                db.execute(f"CREATE INDEX {name} ON adr001_memory({replacement})")
    db.close()


@pytest.mark.parametrize("names,replacement", [
    (INDEXES, ""), *(((name,), "") for name in INDEXES), *(((name,), "layer,key") for name in INDEXES)])
def test_store_without_the_bounded_read_indexes_is_incomplete(source, tmp_path, names, replacement):
    """``hybrid_index_v1`` predates these indexes, so the marker does not prove them."""
    path = copy(source, tmp_path, "ro")
    change_indexes(path, names, replacement)
    before = content(path, tmp_path)
    store = HybridMemoryStorage(str(path), embedder=Embedder(), read_only=True)
    result = hybrid(store)
    assert (result["status"], result["reason"], rows(result)) == ("PARTIAL", "schema_incomplete", [])
    head = store.render_head("alfred")
    assert (head["mode"], head["status"], head["reason"], head["records"]) == (
        "fallback", "PARTIAL", "schema_incomplete", [])
    assert content(path, tmp_path) == before
    assert_only_sqlite_files(path)
    HybridMemoryStorage(str(path), embedder=None)  # The default mode provisions what is missing.
    assert hybrid(store)["status"] == ("PARTIAL" if replacement else "COMPLETE")


def test_provisioned_store_is_ready_and_other_indexes_do_not_matter(source, tmp_path):
    path = copy(source, tmp_path, "ro")
    with sqlite3.connect(path) as db:
        present = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        db.execute("CREATE INDEX idx_adr001_candidate_scope ON adr001_memory(layer)")  # Retired.
    db.close()
    assert set(INDEXES) <= present and len(memory_hybrid._BOUNDED_READ_INDEXES) == len(INDEXES)
    default = HybridMemoryStorage(str(source), embedder=None)
    store = HybridMemoryStorage(str(path), embedder=None, read_only=True)
    assert store.render_head("alfred") == default.render_head("alfred")
    result = hybrid(store)
    assert result["status"] == "COMPLETE"
    assert rows(result) and rows(result) == rows(hybrid(default))


def test_one_request_checks_the_store_once(source, monkeypatch):
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    checks, check = [], store._read_only_gap
    monkeypatch.setattr(store, "_read_only_gap", lambda deadline: checks.append(1) or check(deadline))
    assert hybrid(store)["status"] == "COMPLETE" and len(checks) == 1
    assert store.render_head("alfred").get("mode") != "fallback" and len(checks) == 2


def test_fts_payload_and_rejoin_reads_share_the_read_only_connection(source, monkeypatch):
    """The reads that rely on the checked indexes all open through ``_connect``."""
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    callers, connect = [], store._connect

    def recorded(target, **kwargs):
        callers.append(sys._getframe(1).f_code.co_name)
        return connect(target, **kwargs)
    monkeypatch.setattr(store, "_connect", recorded)
    assert rows(hybrid(store))
    assert {"_read_only_gap", "render_head", "read", "_payload_db", "effective_rows"} <= set(callers)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_store_sqlite_cannot_open_is_a_typed_fallback(source, tmp_path):
    """A WAL store needs its index, which this directory does not let SQLite create."""
    path = make_wal(copy(source, tmp_path, "ro"))
    before = content(path, tmp_path)
    os.chmod(path.parent, 0o555)
    try:
        result = hybrid(HybridMemoryStorage(str(path), embedder=None, read_only=True))
    finally:
        os.chmod(path.parent, 0o755)
    assert result["status"] == "PARTIAL" and "error" in str(result) and rows(result) == []
    assert content(path, tmp_path) == before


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
    before = content(path, tmp_path)
    with pytest.raises(MemoryStoreReadOnly) as refused:
        WRITES[name](store)
    assert isinstance(refused.value, MemoryWriteRefused)
    assert refused.value.reason == "READ_ONLY_STORE"
    assert content(path, tmp_path) == before


def test_every_connection_is_mode_ro_and_query_only(source, monkeypatch):
    opened, real = [], sqlite3.connect

    def connect(target, **kwargs):
        db = real(target, **kwargs)
        if str(source) in str(target):
            opened.append((target, kwargs.get("uri"), db))
        return db
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    close, modes = sqlite3.Connection.close, []

    class Checked(sqlite3.Connection):
        def close(self):
            modes.append(self.execute("PRAGMA query_only").fetchone()[0])
            close(self)
    monkeypatch.setattr(sqlite3, "connect", lambda target, **kwargs: connect(
        target, factory=Checked, **kwargs))
    assert rows(hybrid(store)) and all(fallback(store))
    assert opened and {(target, uri) for target, uri, _ in opened} == {
        (source.as_uri() + "?mode=ro", True)}
    assert modes == [1] * len(opened)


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
    before = digest(source)
    with pytest.raises(MemoryStoreReadOnly):
        HybridMemoryStorage(str(source), embedder=None, role=StorageRole.SERVING, read_only=True)
    assert os.listdir(source.parent) == ["memory.db"] and digest(source) == before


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
        before, log = digest(source), digest(source.parent / "memory.db-wal")
        assert "late" in [key for _, key, _ in rows(hybrid(store, "zebra"))]
        assert (digest(source), digest(source.parent / "memory.db-wal")) == (before, log)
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


COMMIT = ("import os,sqlite3,sys\n"
          "db=sqlite3.connect(sys.argv[1])\n"
          "db.execute(\"UPDATE adr001_memory SET created=created+1\")\n"
          "db.commit()\n")


def test_reader_opened_first_leaves_a_later_in_process_writer_writable(source):
    """SQLite shares the WAL index per process: a read-only mapping would stick."""
    make_wal(source)
    other = subprocess.Popen([sys.executable, "-c", COMMIT + "print(1,flush=True)\ninput()\n",
                              str(source)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline()
        store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
        assert hybrid(store)["status"] == "COMPLETE"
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
    finally:
        other.communicate(b"\n", timeout=30)


@pytest.mark.parametrize("query", ["signal filler3", "zebra"])
def test_same_rows_as_default_mode_during_another_processs_transaction(source, query):
    """Commits still in the log are seen, uncommitted rows are not, nobody waits."""
    make_wal(source)
    code = ("import sqlite3,sys\ndb=sqlite3.connect(sys.argv[1])\n"
            "def add(key): db.execute(\"INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
            "SELECT layer,?,'{\\\"text\\\": \\\"signal zebra\\\"}',scope,1,created+1 "
            "FROM adr001_memory WHERE key='k1'\",(key,))\n"
            "add('committed'); db.commit(); add('pending'); print(1,flush=True); input()\n"
            "db.commit(); print(2,flush=True); input()\n")
    default = HybridMemoryStorage(str(source), embedder=None)
    read_only = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writer = subprocess.Popen([sys.executable, "-c", code, str(source)], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for expected in ({"committed"}, {"committed", "pending"}):
            assert writer.stdout.readline()
            left, right = hybrid(read_only, query), hybrid(default, query)
            assert left["status"] == right["status"] == "COMPLETE"
            assert rows(left) == rows(right)
            assert {key for _, key, _ in rows(left)} & {"committed", "pending"} == expected
            assert fallback(read_only, query) == fallback(default, query)
            writer.stdin.write("\n")
            writer.stdin.flush()
        assert writer.wait(30) == 0
    finally:
        writer.kill()
        writer.communicate()


def test_log_of_a_crashed_writer_is_read_but_not_applied(source, tmp_path):
    make_wal(source)
    subprocess.run([sys.executable, "-c", COMMIT.replace(
        "created=created+1", "invalidated_at='x' WHERE key='k1'") + "os._exit(0)\n", str(source)],
        check=True, timeout=30)
    log = source.parent / "memory.db-wal"
    before = digest(source), digest(log)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    keys = [key for _, key, _ in rows(hybrid(store, "signal"))]
    assert "k2" in keys and "k1" not in keys
    assert (digest(source), digest(log)) == before
