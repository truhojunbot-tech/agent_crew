"""``HybridMemoryStorage(read_only=True)`` never changes the store it reads (#1493)."""
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from agent_crew import memory_hybrid, memory_readonly
from agent_crew.memory_capture import backfill_document_pointers, backfill_task_outcomes
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_readonly import MemoryReadUnproven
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
        before = files(source)
        assert before["memory.db-wal"][0] and before["memory.db-shm"][0]
        store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
        assert hybrid(store)["status"] == "COMPLETE"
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
    finally:
        other.communicate(b"\n", timeout=30)


def test_log_and_index_of_a_crashed_writer_are_a_typed_fallback(source):
    """Nobody is attached, so SQLite would truncate and rebuild the index."""
    make_wal(source)
    subprocess.run([sys.executable, "-c", COMMIT + "os._exit(0)\n", str(source)],
                   check=True, timeout=30)
    before = files(source)
    assert before["memory.db-wal"][0] and before["memory.db-shm"][0]
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    result = hybrid(store)
    assert result["status"] == "PARTIAL" and rows(result) == []
    with pytest.raises(MemoryReadUnproven):
        store.retrieve(SCOPE, "signal")
    assert files(source) == before
    writer = sqlite3.connect(source)  # The next writer recovers the store and cleans up.
    writer.execute("UPDATE adr001_memory SET created=created+1")
    writer.commit()
    writer.close()
    assert hybrid(store)["status"] == "COMPLETE"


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


# --- Writer lifecycle between choosing how to open the store and reading it ---

@pytest.fixture
def boundary(monkeypatch):
    """Run ``action`` once at that point: before the open, or before its first read."""
    state = SimpleNamespace(action=None, when="before_open", fired=0)

    def fire(when):
        if state.action is not None and state.when == when:
            action, state.action = state.action, None
            action()
            state.fired += 1

    def connect(*args, **kwargs):
        fire("before_open")
        db = sqlite3.connect(*args, **kwargs)
        fire("before_read")
        return db
    monkeypatch.setattr(memory_readonly, "sqlite3", SimpleNamespace(connect=connect))
    return state


def arm(state, store, monkeypatch, at, when, action):
    """At the first connection of a call, or only at the final authority rejoin."""
    state.when = when
    if at == "first":
        state.action = action
        return
    rejoin = store._rejoin_authority

    def armed(*args):
        if not state.fired:
            state.action = action
        return rejoin(*args)
    monkeypatch.setattr(store, "_rejoin_authority", armed)


NEW_ROW = ("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
           "SELECT layer,'late','{\"text\": \"zebra\"}',scope,1,created+1 "
           "FROM adr001_memory WHERE key='k1'")
SUPERSEDE = "UPDATE adr001_memory SET invalidated_at='2026-01-01' WHERE key='k1'"
WHEN = pytest.mark.parametrize("when", ["before_open", "before_read"])
AT = pytest.mark.parametrize("at", ["first", "rejoin"])


def open_writer(path):
    """Ranked retrieval runs the barrier in its worker thread."""
    return sqlite3.connect(path, check_same_thread=False)


def assert_writable(path):
    db = sqlite3.connect(path, timeout=0)
    db.execute("UPDATE adr001_memory SET created=created+1")
    db.commit()
    db.close()


@AT
@WHEN
def test_writer_closing_at_the_boundary_ranked(source, boundary, monkeypatch, at, when):
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writer = open_writer(source)
    writer.execute(NEW_ROW)
    writer.commit()
    before = files(source)
    assert set(before) == {"memory.db", "memory.db-wal", "memory.db-shm"}
    arm(boundary, store, monkeypatch, at, when, writer.close)
    result = hybrid(store, "zebra")
    assert boundary.fired == 1
    if at == "rejoin":  # Every connection was proven, the last one across the close.
        assert result["status"] == "COMPLETE"
        assert rows(result)[0][1] == "late"
    else:  # Later connections find an index nobody uses any more.
        assert result["status"] == "PARTIAL"
        assert not result["as_of"]
    assert files(source) == before
    assert_writable(source)
    assert os.listdir(source.parent) == ["memory.db"]  # No pin outlives its read.
    assert rows(hybrid(store, "zebra"))[0][1] == "late"


@WHEN
def test_writer_closing_at_the_boundary_plain(source, boundary, monkeypatch, when):
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writer = open_writer(source)
    writer.execute(NEW_ROW)
    writer.commit()
    # Indexes grow with the log and never shrink in use; a rebuild would shrink this one.
    os.truncate(f"{source}-shm", 65536)
    before = files(source)
    assert before["memory.db-shm"][0] == 65536
    arm(boundary, store, monkeypatch, "first", when, writer.close)
    assert "late" in [r.key for r in store.retrieve(SCOPE, "zebra")]
    assert boundary.fired == 1 and files(source) == before
    assert_writable(source)


@WHEN
def test_writer_in_another_process_closing_at_the_boundary(source, boundary, monkeypatch, when):
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    code = COMMIT.replace("created=created+1", "invalidated_at='x' WHERE key='k1'")
    other = subprocess.Popen([sys.executable, "-c", code + "print(1,flush=True)\ninput()\ndb.close()\n",
                              str(source)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline()
        before = files(source)
        assert set(before) == {"memory.db", "memory.db-wal", "memory.db-shm"}
        arm(boundary, store, monkeypatch, "first", when,
            lambda: other.communicate(b"\n", timeout=30))
        assert "k1" not in [r.key for r in store.retrieve(SCOPE, "signal")]
        assert boundary.fired == 1 and other.returncode == 0
        assert files(source) == before
    finally:
        if other.poll() is None:
            other.kill()
            other.communicate()
    assert_writable(source)


@AT
@WHEN
@pytest.mark.parametrize("change", [NEW_ROW, SUPERSEDE])
def test_writer_committing_at_the_boundary_ranked(source, boundary, monkeypatch, at, when, change):
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writers, after = [], []

    def commit():
        writers.append(open_writer(source))
        writers[0].execute(change)
        writers[0].commit()
        after.append(files(source))
    arm(boundary, store, monkeypatch, at, when, commit)
    try:
        result = hybrid(store, "signal zebra")
        assert boundary.fired == 1
        assert result["status"] == "PARTIAL" and result["as_of"] is None
        assert files(source) == after[0]
        writers[0].execute("UPDATE adr001_memory SET created=created+1 WHERE key='k2'")
        writers[0].commit()
        current = hybrid(store, "signal zebra")
        assert current["status"] == "COMPLETE"
        keys = [key for _, key, _ in rows(current)]
        assert ("late" in keys) == (change is NEW_ROW)
        assert ("k1" in keys) == (change is NEW_ROW)
    finally:
        writers[0].close()


@WHEN
@pytest.mark.parametrize("stays", [True, False])
def test_writer_committing_at_the_boundary_plain(source, boundary, monkeypatch, when, stays):
    """Never the old row: also when the writer is gone again, checkpoint included."""
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writers = []

    def commit():
        writers.append(open_writer(source))
        writers[0].execute(SUPERSEDE)
        writers[0].commit()
        if not stays:
            writers[0].execute("PRAGMA wal_checkpoint(TRUNCATE)")
            writers[0].close()
    arm(boundary, store, monkeypatch, "first", when, commit)
    try:
        with pytest.raises(MemoryReadUnproven):
            store.retrieve(SCOPE, "signal")
        assert boundary.fired == 1
    finally:
        writers[0].close()
    assert_writable(source)
    assert "k1" not in [r.key for r in store.retrieve(SCOPE, "signal")]


@WHEN
def test_degraded_branch_never_serves_the_superseded_row(source, boundary, monkeypatch, when):
    make_wal(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    writers = []

    def commit():
        writers.append(open_writer(source))
        writers[0].execute(SUPERSEDE)
        writers[0].commit()

    def fail(*args, **kwargs):
        boundary.when, boundary.action = when, commit  # The next open is the recheck.
        raise sqlite3.OperationalError("ranking failed")
    monkeypatch.setattr(store, "_rank_middle", fail)
    try:
        result = hybrid(store, "signal")
        assert boundary.fired == 1
        assert result["status"] == "PARTIAL"
        assert "k1" not in [key for _, key, _ in rows(result)]
    finally:
        writers[0].close()


@WHEN
def test_rollback_store_cannot_turn_into_wal_during_a_read(source, boundary, monkeypatch, when):
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    before, refused = files(source), []

    def convert():
        db = sqlite3.connect(source, timeout=0)
        try:
            db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError as exc:
            refused.append(str(exc))
        finally:
            db.close()
    arm(boundary, store, monkeypatch, "first", when, convert)
    assert store.retrieve(SCOPE, "signal")
    assert refused == ["database is locked"] and files(source) == before
    make_wal(source)  # Only the read held it off.


def test_replaced_store_file_voids_the_read(source, tmp_path, boundary, monkeypatch):
    make_wal(source)
    other = copy(source, tmp_path, "other")
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    arm(boundary, store, monkeypatch, "first", "before_open", lambda: os.replace(other, source))
    with pytest.raises(MemoryReadUnproven):
        store.retrieve(SCOPE, "signal")
    assert store.retrieve(SCOPE, "signal")


def test_exclusive_writer_is_a_typed_fallback(source):
    writer = sqlite3.connect(source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    try:
        writer.execute("BEGIN EXCLUSIVE")
        result = hybrid(store)
        assert result["status"] == "PARTIAL" and rows(result) == []
    finally:
        writer.close()
    assert hybrid(store)["status"] == "COMPLETE"


def test_connection_dropped_without_close_releases_its_pin(source):
    make_wal(source)
    db = memory_readonly.connect_read_only(str(source))
    db.execute("SELECT count(*) FROM adr001_memory").fetchone()
    del db
    assert_writable(source)
    assert os.listdir(source.parent) == ["memory.db"]


def test_reads_racing_writer_lifecycles_are_current_or_refused(source):
    """Each accepted read is at least as new as the last commit before it began."""
    make_wal(source)
    committed, stop, errors = [0], threading.Event(), []

    def write():
        try:
            while not stop.is_set():
                db = sqlite3.connect(source, timeout=10)
                db.execute(f"PRAGMA user_version={committed[0] + 1}")
                db.commit()
                committed[0] += 1
                db.close()
                time.sleep(.001)
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=write)
    thread.start()
    try:
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            floor = committed[0]
            try:
                db = memory_readonly.connect_read_only(str(source), timeout=.05)
                try:
                    seen = db.execute("PRAGMA user_version").fetchone()[0]
                finally:
                    db.close()
            except sqlite3.OperationalError:
                continue
            assert seen >= floor
    finally:
        stop.set()
        thread.join(30)
    assert errors == [] and committed[0]
    assert_writable(source)
    assert os.listdir(source.parent) == ["memory.db"]
