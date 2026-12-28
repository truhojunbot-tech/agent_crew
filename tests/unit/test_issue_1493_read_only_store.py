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
    return path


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
    """Run ``action`` once at that point: after the last look at the names, before
    SQLite's open, or before its first read."""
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
    same_files = memory_readonly._Pin.same_files

    def looked(pin):
        same_files(pin)
        if len(pin.names) == 3 and pin.links is None:
            fire("after_stat")
    monkeypatch.setattr(memory_readonly._Pin, "same_files", looked)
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


@WHEN
@pytest.mark.parametrize("kind", ["rollback", "clean-wal", "active-wal"])
@pytest.mark.parametrize("path", ["first", "read", "rejoin"])
def test_replaced_store_file_voids_the_read(source, tmp_path, boundary, monkeypatch,
                                            when, kind, path):
    """The pinned file is read or refused; neither file ever gains a sidecar."""
    other = make_wal(copy(source, tmp_path, "other"))
    writer = None
    if kind != "rollback":
        make_wal(source)
    if kind == "active-wal":
        writer = open_writer(source)
        writer.execute(NEW_ROW)
        writer.commit()
    aside = tmp_path / "aside"
    aside.mkdir()
    before, replacement = files(source), files(other)
    pinned = os.stat(source).st_ino

    def replace():
        os.link(source, aside / "memory.db")  # Keeps the pinned file inspectable.
        os.replace(other, source)
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    arm(boundary, store, monkeypatch, "rejoin" if path == "rejoin" else "first", when, replace)
    try:
        if path == "read":
            with pytest.raises(MemoryReadUnproven):
                store.retrieve(SCOPE, "signal")
        else:
            result = hybrid(store)
            assert result["status"] == "PARTIAL" and result["as_of"] is None
        assert boundary.fired == 1
        after = files(source)
        assert after.pop("memory.db") == replacement["memory.db"]
        assert os.stat(aside / "memory.db").st_ino == pinned
        assert files(aside / "memory.db") == {"memory.db": before.pop("memory.db")}
        assert after == before  # No sidecar added, resized or rewritten.
        assert os.listdir(other.parent) == []
    finally:
        if writer is not None:
            writer.close()


@WHEN
def test_file_swapped_out_and_back_is_never_read(source, tmp_path, boundary, monkeypatch, when):
    """A check of the path afterwards cannot see this; the binding must hold."""
    other = make_wal(copy(source, tmp_path, "other"))
    db = sqlite3.connect(other)
    db.execute(SUPERSEDE)
    db.commit()
    db.close()
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    aside = tmp_path / "aside.db"

    def out():
        os.rename(source, aside)
        os.rename(other, source)
    arm(boundary, store, monkeypatch, "first", when, out)
    verify = memory_readonly._Pin.verify

    def back(pin):
        if aside.exists():
            os.rename(source, other)
            os.rename(aside, source)
        verify(pin)
    monkeypatch.setattr(memory_readonly._Pin, "verify", back)
    assert "k1" in [r.key for r in store.retrieve(SCOPE, "signal")]
    assert os.listdir(source.parent) == ["memory.db"]
    assert os.listdir(other.parent) == ["memory.db"]


@pytest.fixture
def live(source, tmp_path):
    """A store with a live writer, and how to replace it, sidecars and all."""
    make_wal(source)
    other = make_wal(copy(source, tmp_path, "other"))
    writer = open_writer(source)
    writer.execute(NEW_ROW)
    writer.commit()
    aside = tmp_path / "aside" / "memory.db"
    aside.parent.mkdir()
    before, replacement = files(source), files(other)
    assert set(before) == {"memory.db", "memory.db-wal", "memory.db-shm"}

    def replace():
        for suffix in ("", "-wal", "-shm"):
            os.rename(f"{source}{suffix}", f"{aside}{suffix}")
        os.replace(other, source)

    def assert_untouched(replaced=True):
        if replaced:
            assert files(source) == replacement and files(aside) == before
        else:
            assert files(source) == before
        assert not any(file.pins for file in memory_readonly._FILES.values())
    yield SimpleNamespace(replace=replace, assert_untouched=assert_untouched, writer=writer)
    writer.close()


LIVE_WHEN = pytest.mark.parametrize("when", ["after_stat", "before_open", "before_read"])


@LIVE_WHEN
@pytest.mark.parametrize("at", ["first", "read", "rejoin"])
def test_live_store_moved_away_with_its_sidecars(source, live, boundary, monkeypatch, at, when):
    """Nothing is left at the path to join: SQLite would create it all anew."""
    store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
    arm(boundary, store, monkeypatch, "rejoin" if at == "rejoin" else "first", when, live.replace)
    if at == "read":
        with pytest.raises(MemoryReadUnproven, match="replaced"):
            store.retrieve(SCOPE, "signal")
    else:
        assert hybrid(store)["status"] == "PARTIAL"
    assert boundary.fired == 1
    live.assert_untouched()


@LIVE_WHEN
def test_live_read_stays_on_the_pinned_files(source, live, boundary, when):
    boundary.when, boundary.action = when, live.replace
    db = memory_readonly.connect_read_only(str(source))
    assert boundary.fired == 1
    assert db.execute("SELECT count(*) FROM adr001_memory WHERE key='late'").fetchone() == (1,)
    with pytest.raises(MemoryReadUnproven, match="replaced"):
        db.close()
    live.assert_untouched()


def test_live_read_never_opens_the_stores_own_name(source, live, monkeypatch):
    opened, real = [], sqlite3.connect
    monkeypatch.setattr(memory_readonly, "sqlite3", SimpleNamespace(
        connect=lambda name, **kwargs: opened.append(name) or real(name, **kwargs)))
    db = memory_readonly.connect_read_only(str(source))
    (_, _, name), = db.execute("PRAGMA database_list").fetchall()
    assert len(opened) == 1 and "/.memory.db.read-only-" in opened[0]
    assert os.path.samefile(name, source) and name != str(source)
    assert sorted(os.listdir(os.path.dirname(name))) == ["store", "store-shm", "store-wal"]
    db.close()
    live.assert_untouched(replaced=False)  # The private names are gone too.


@pytest.mark.parametrize("failure", [
    FileNotFoundError(2, "no /proc"), OSError(18, "EXDEV"), PermissionError(1, "EPERM"),
    NotImplementedError("linkat")])
@pytest.mark.parametrize("after", [0, 1, 2])
def test_unlinkable_live_store_is_refused_before_any_open(source, live, monkeypatch, failure, after):
    real, calls, opened = os.link, [], []

    def link(*args, **kwargs):
        calls.append(args)
        if len(calls) > after:
            raise failure
        return real(*args, **kwargs)
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(memory_readonly, "sqlite3", SimpleNamespace(
        connect=lambda *args, **kwargs: opened.append(args)))
    with pytest.raises(MemoryReadUnproven, match="cannot link"):
        memory_readonly.connect_read_only(str(source))
    assert len(calls) == after + 1 and opened == []
    live.assert_untouched(replaced=False)


def test_unwritable_directory_refuses_a_live_read(source, live, monkeypatch):
    def refuse(**kwargs):
        raise PermissionError(13, "read-only directory")
    monkeypatch.setattr(memory_readonly.tempfile, "mkdtemp", refuse)
    with pytest.raises(MemoryReadUnproven):
        memory_readonly.connect_read_only(str(source))
    live.assert_untouched(replaced=False)


def test_links_of_a_killed_reader_are_removed_those_in_use_are_not(source, live):
    code = ("import os,sys\nfrom agent_crew.memory_readonly import connect_read_only\n"
            "db=connect_read_only(sys.argv[1])\nos._exit(0)\n")
    package = os.path.dirname(os.path.dirname(memory_readonly.__file__))
    subprocess.run([sys.executable, "-c", code, str(source)], check=True, timeout=30,
                   env={**os.environ, "PYTHONPATH": package})

    def private():
        return {name for name in os.listdir(source.parent) if ".read-only-" in name}
    left = private()
    assert len(left) == 1
    read_once(source)
    assert private() == left  # Too young to tell from one that is being made.
    held = memory_readonly.connect_read_only(str(source))
    used = private() - left
    for name in private():
        os.utime(source.parent / name, (0, 0))
    read_once(source)
    assert private() == used and len(used) == 1
    assert held.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]
    held.close()
    live.assert_untouched(replaced=False)


@pytest.mark.parametrize("wal", [True, False])
@pytest.mark.parametrize("missing", ["sqlite3_deserialize", "sqlite3_auto_extension"])
def test_unbindable_descriptor_is_refused(source, monkeypatch, wal, missing):
    if wal:
        make_wal(source)
    before, real = files(source), memory_readonly._library

    class Without:
        def __init__(self, library):
            self._library = library

        def __getattr__(self, name):
            if name == missing:
                raise AttributeError(name)
            return getattr(self._library, name)
    monkeypatch.setattr(memory_readonly, "_library",
                        lambda path=None: Without(real(path)) if path else real())
    with pytest.raises(MemoryReadUnproven):
        memory_readonly.connect_read_only(str(source))
    assert files(source) == before
    assert not any(file.pins for file in memory_readonly._FILES.values())
    assert_writable(source)


def test_crashed_rollback_writer_is_refused_a_live_one_is_not(source, tmp_path):
    writer = sqlite3.connect(source)
    target = tmp_path / "crashed" / "memory.db"
    target.parent.mkdir()
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE adr001_memory SET created=created+1")
        assert os.path.getsize(f"{source}-journal")
        store = HybridMemoryStorage(str(source), embedder=None, read_only=True)
        assert store.retrieve(SCOPE, "signal")
        shutil.copy(source, target)
        journal = bytearray((source.parent / "memory.db-journal").read_bytes())
        journal[:8] = bytes.fromhex("d9d505f920a163d7")  # Written out only at the commit.
        (target.parent / "memory.db-journal").write_bytes(journal)
        writer.commit()
    finally:
        writer.close()
    before = files(target)
    with pytest.raises(MemoryReadUnproven, match="journal"):
        HybridMemoryStorage(str(target), embedder=None, read_only=True).retrieve(SCOPE, "signal")
    assert files(target) == before


def test_persistent_journal_of_a_finished_writer_is_harmless(source):
    writer = sqlite3.connect(source)
    writer.execute("PRAGMA journal_mode=PERSIST")
    writer.execute("UPDATE adr001_memory SET created=created+1")
    writer.commit()
    writer.close()
    assert os.path.getsize(f"{source}-journal")
    before = files(source)
    assert HybridMemoryStorage(str(source), embedder=None, read_only=True).retrieve(SCOPE, "signal")
    assert files(source) == before


# --- Descriptors of replaced files ---

def descriptors(path):
    """Descriptors of this process for the store, its replacements and its sidecars."""
    found = []
    for name in os.listdir("/proc/self/fd"):
        try:
            found.append(os.readlink(f"/proc/self/fd/{name}"))
        except FileNotFoundError:
            pass
    return [name for name in found if name.startswith(str(path.parent))]


def read_once(path):
    db = memory_readonly.connect_read_only(str(path))
    try:
        return db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]
    finally:
        db.close()


@pytest.mark.parametrize("wal", [True, False])
def test_replacements_do_not_pile_up_descriptors(source, wal):
    if wal:
        make_wal(source)
    for _ in range(100):
        assert read_once(source)
        fresh = source.parent / "fresh"
        shutil.copy(source, fresh)
        os.replace(fresh, source)
        assert len(descriptors(source)) <= 1
    read_once(source)
    assert len(descriptors(source)) == 1
    assert not any(file.pins for file in memory_readonly._FILES.values())


def test_replaced_files_stay_cached_while_they_have_a_name(source):
    for turn in range(5):
        read_once(source)
        fresh = source.parent / "fresh"
        shutil.copy(source, fresh)
        os.rename(source, source.parent / f"old{turn}")
        os.replace(fresh, source)
    read_once(source)
    assert len(descriptors(source)) == 6
    for turn in range(5):
        os.unlink(source.parent / f"old{turn}")
    read_once(source)
    assert len(descriptors(source)) == 1


def test_retirement_never_drops_the_lock_of_a_concurrent_open(source, monkeypatch):
    """A writer opens the old file by its new name right after the descriptor count."""
    fresh, aside = source.parent / "fresh", source.parent / "old.db"
    shutil.copy(source, fresh)
    read_once(source)
    inode = os.stat(source).st_ino
    os.rename(source, aside)
    os.replace(fresh, source)
    writers, looks, real = [], [], (memory_readonly._descriptors, os.fstat)

    def begin():
        if not writers:
            writers.append(sqlite3.connect(aside, timeout=0))
            writers[0].execute("BEGIN IMMEDIATE")
            writers[0].execute("UPDATE adr001_memory SET created=created+1")

    def count(identity):
        result = real[0](identity)
        if identity[1] == inode:
            begin()
        return result

    def fstat(fd):
        result = real[1](fd)
        if result.st_ino == inode and not looks:
            looks.append(fd)
            begin()
        return result
    monkeypatch.setattr(memory_readonly, "_descriptors", count)
    monkeypatch.setattr(os, "fstat", fstat)

    def probe():
        code = ("import sqlite3,sys\ndb=sqlite3.connect(sys.argv[1],timeout=0)\n"
                "try:\n db.execute('BEGIN IMMEDIATE'); print('free')\n"
                "except sqlite3.OperationalError: print('locked')\n")
        return subprocess.run([sys.executable, "-c", code, str(aside)], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    try:
        read_once(source)
        assert writers and probe() == "locked"
        read_once(source)
        assert probe() == "locked"
        writers[0].rollback()
        assert probe() == "free"
    finally:
        for writer in writers:
            writer.close()


@pytest.mark.parametrize("wal", [True, False])
def test_replacement_keeps_a_live_writers_locks(source, tmp_path, wal):
    """Closing our descriptor would drop them: another process could then write too."""
    if wal:
        make_wal(source)
    fresh = source.parent / "fresh"
    shutil.copy(source, fresh)  # Now: a copy made later would itself drop the locks.
    read_once(source)
    writer = sqlite3.connect(source, timeout=0)
    aside = source.parent / "aside.db"
    try:
        writer.execute("BEGIN IMMEDIATE")
        # In WAL the store file itself carries only the shared lock: probe that one.
        probe = ("import sqlite3,sys\ndb=sqlite3.connect(sys.argv[1],timeout=0)\n"
                 "try:\n db.execute(sys.argv[2]).fetchall();"
                 " print(db.execute('PRAGMA journal_mode').fetchone()[0])\n"
                 "except sqlite3.OperationalError: print('locked')\n")
        ask = "PRAGMA journal_mode=DELETE" if wal else "BEGIN IMMEDIATE"
        if wal:  # Its sidecars move along, so the probe meets the same log.
            for suffix in ("-wal", "-shm"):
                os.rename(f"{source}{suffix}", f"{aside}{suffix}")
        os.rename(source, aside)
        os.replace(fresh, source)
        for _ in range(3):
            read_once(source)
        inode = os.stat(aside).st_ino
        assert any(key[2] == inode for key in memory_readonly._FILES)
        done = subprocess.run([sys.executable, "-c", probe, str(aside), ask],
                              capture_output=True, text=True, timeout=30)
        assert done.stdout.strip() == "locked", done.stderr
        writer.rollback()
    finally:
        writer.close()
    read_once(source)
    assert any(key[2] == inode for key in memory_readonly._FILES)  # It still has a name.
    os.unlink(aside)
    read_once(source)
    assert not any(key[2] == inode for key in memory_readonly._FILES)


def test_unlinked_file_with_a_live_writer_keeps_its_descriptor(source):
    """No name is left, but the writer's connection from before still has its locks."""
    fresh = source.parent / "fresh"
    shutil.copy(source, fresh)
    read_once(source)
    inode = os.stat(source).st_ino
    writer = sqlite3.connect(source, timeout=0)
    try:
        writer.execute("BEGIN IMMEDIATE")
        os.replace(fresh, source)
        read_once(source)
        assert any(key[2] == inode for key in memory_readonly._FILES)
    finally:
        writer.close()
    read_once(source)
    assert not any(key[2] == inode for key in memory_readonly._FILES)


def test_reads_leave_other_threads_connections_alone(source):
    """The hook that reports our own connection runs in every thread's opens."""
    make_wal(source)
    stop, errors = threading.Event(), []

    def churn():
        try:
            while not stop.is_set():
                db = sqlite3.connect(":memory:")
                assert db.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)
                db.close()
        except Exception as exc:
            errors.append(exc)

    def read():
        try:
            for _ in range(200):
                assert read_once(source)
        except Exception as exc:
            errors.append(exc)
    churners = [threading.Thread(target=churn) for _ in range(2)]
    readers = [threading.Thread(target=read) for _ in range(3)]
    for thread in churners + readers:
        thread.start()
    for thread in readers:
        thread.join(60)
    stop.set()
    for thread in churners:
        thread.join(30)
    assert errors == []
    assert_writable(source)


def test_close_from_the_wrong_thread_keeps_the_pin(source):
    db = memory_readonly.connect_read_only(str(source))
    raised = []

    def close():
        try:
            db.close()
        except sqlite3.ProgrammingError as exc:
            raised.append(exc)
    thread = threading.Thread(target=close)
    thread.start()
    thread.join(30)
    assert raised
    assert db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]
    db.close()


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
