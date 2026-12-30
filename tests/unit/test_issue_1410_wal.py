"""#1410: crew tasks.db runs in WAL so readers never block writers."""

import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from agent_crew import queue as queue_mod
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from scripts.runtime_swap import snapshot_db


def _task(task_id):
    return TaskRequest(task_id=task_id, task_type="implement", description="work", branch="main")


def _ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=2)


def test_queue_opens_db_in_persistent_wal_with_normal_sync(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    with closing(sqlite3.connect(tmp_db)) as db:
        # journal_mode lives in the file header: a fresh connection sees it.
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with closing(queue._connect()) as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 1000
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == 64 * 1024 * 1024


def test_inlined_journal_size_limit_literal_matches_constant(tmp_db, monkeypatch):
    # The PRAGMA SQL is literal for the #1081 guard; it must track the constant.
    assert queue_mod._WAL_JOURNAL_SIZE_LIMIT == 67108864
    with closing(sqlite3.connect(tmp_db)) as conn:
        queue_mod._apply_wal_connection_pragmas(conn)
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == queue_mod._WAL_JOURNAL_SIZE_LIMIT


def test_existing_rollback_journal_db_is_converted_and_keeps_rows(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    TaskQueue(tmp_db).enqueue(_task("before"))
    with closing(sqlite3.connect(tmp_db)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
    queue = TaskQueue(tmp_db)
    with closing(sqlite3.connect(tmp_db)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert queue.get_task_status("before") == "pending"


def test_open_read_transaction_does_not_block_enqueue(tmp_db, monkeypatch):
    """The 12-25 failure: one reader's snapshot stalled every writer."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    queue.enqueue(_task("seed"))
    with closing(_ro(tmp_db)) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1
        started = time.monotonic()
        for index in range(5):
            queue.enqueue(_task(f"while-reading-{index}"))
        elapsed = time.monotonic() - started
        # The reader's snapshot is stable; the writer committed regardless.
        assert reader.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1
        reader.rollback()
        assert reader.execute("SELECT count(*) FROM tasks").fetchone()[0] == 6
    # Rollback-journal mode waits out the 10 s busy_timeout and then fails.
    assert elapsed < 5


def test_mode_ro_consumer_reads_while_server_connection_is_open(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    held = queue._connect()  # a live server connection keeps -wal/-shm present
    try:
        queue.enqueue(_task("visible"))
        assert os.path.exists(tmp_db + "-wal") and os.path.exists(tmp_db + "-shm")
        with closing(_ro(tmp_db)) as reader:
            assert reader.execute(
                "SELECT task_id FROM tasks WHERE task_id='visible'").fetchone() == ("visible",)
    finally:
        held.close()
    # With no connection left the sidecars are gone; ro still opens and reads.
    with closing(_ro(tmp_db)) as reader:
        assert reader.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1


def test_read_only_queue_reads_a_wal_db(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    TaskQueue(tmp_db).enqueue(_task("ro-visible"))
    assert TaskQueue(tmp_db, read_only=True).get_task_status("ro-visible") == "pending"


def test_read_only_queue_reopens_without_write_access(tmp_path):
    db = tmp_path / "tasks #1?.db"
    TaskQueue(str(db))
    reader = TaskQueue(str(db), read_only=True)
    with closing(reader._connect()) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TABLE unexpected (id INTEGER)")
    db.unlink()
    with pytest.raises(sqlite3.OperationalError):
        reader.get_task("p1")
    assert not db.exists()


def test_snapshot_carries_uncheckpointed_wal_commits(tmp_path):
    live = tmp_path / "tasks.db"
    writer = sqlite3.connect(live)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")  # keep commits in -wal only
        writer.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, status TEXT)")
        writer.executemany("INSERT INTO tasks VALUES (?, 'pending')",
                           [(f"t{i}",) for i in range(200)])
        writer.commit()
        assert (tmp_path / "tasks.db-wal").stat().st_size > 0
        with closing(sqlite3.connect(f"{live.as_uri()}?mode=ro&immutable=1", uri=True)) as main_only:
            # The main file alone lacks the commits: a file copy would lose them.
            assert main_only.execute(
                "SELECT count(*) FROM sqlite_master WHERE name='tasks'").fetchone()[0] == 0
        target = tmp_path / "tasks.db.pre"
        snapshot_db(live, target)
    finally:
        writer.close()
    assert not (tmp_path / "tasks.db.pre-wal").exists()
    assert not (tmp_path / "tasks.db.pre-shm").exists()
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with closing(sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)) as copy:
        assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert copy.execute("SELECT count(*) FROM tasks").fetchone()[0] == 200
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest


def test_crash_mid_write_recovers_committed_rows_from_wal(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    TaskQueue(tmp_db)
    child = textwrap.dedent(f"""
        import os, sqlite3
        db = sqlite3.connect({tmp_db!r})
        db.execute("PRAGMA wal_autocheckpoint=0")
        # A scratch table: task rows need an admission receipt (ADR P2).
        db.execute("CREATE TABLE crash_probe (name TEXT)")
        db.execute("INSERT INTO crash_probe VALUES ('committed')")
        db.commit()
        db.execute("INSERT INTO crash_probe VALUES ('torn')")
        os._exit(9)  # no rollback, no checkpoint, no close
    """)
    result = subprocess.run([sys.executable, "-c", child], timeout=60)
    assert result.returncode == 9
    assert os.path.getsize(tmp_db + "-wal") > 0
    TaskQueue(tmp_db)  # the next opener replays the -wal
    with closing(sqlite3.connect(tmp_db)) as db:
        assert db.execute("SELECT name FROM crash_probe").fetchall() == [("committed",)]
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_long_reader_in_thread_does_not_delay_concurrent_writer(tmp_db, monkeypatch):
    """A reader holding its snapshot for the whole write window (stands in for 10 min)."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    holding, release = threading.Event(), threading.Event()

    def reader():
        with closing(_ro(tmp_db)) as db:
            db.execute("BEGIN")
            db.execute("SELECT count(*) FROM tasks").fetchone()
            holding.set()
            release.wait(30)

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        assert holding.wait(10)
        started = time.monotonic()
        queue.enqueue(_task("during-long-read"))
        assert time.monotonic() - started < 5
        assert thread.is_alive()
    finally:
        release.set()
        thread.join(30)
    assert queue.get_task_status("during-long-read") == "pending"


class _ScriptedConn:
    """Answers journal_mode PRAGMAs like a filesystem without shared memory."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.sql = []

    def execute(self, sql):
        self.sql.append(sql)
        answer = self.answers.pop(0)

        class _Cursor:
            def fetchone(self):
                return (answer,)
        return _Cursor()


def test_enable_wal_keeps_serving_and_warns_when_sqlite_refuses_wal(tmp_db, caplog):
    conn = _ScriptedConn(["delete", "delete"])
    with caplog.at_level("WARNING", logger="agent_crew.queue"):
        assert queue_mod._enable_wal(conn, tmp_db) == "delete"
    assert conn.sql == ["PRAGMA journal_mode", "PRAGMA journal_mode=WAL"]
    assert "WAL unavailable" in caplog.text


def test_non_wal_fallback_keeps_full_sync_and_default_journal_limit(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(queue_mod, "_wal_sidecars_shareable", lambda path: False)
    queue = TaskQueue(tmp_db)
    with closing(queue._connect()) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        # A rollback journal is not power-loss safe under NORMAL.
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == -1
    queue.enqueue(_task("fallback-ok"))
    assert queue.get_task_status("fallback-ok") == "pending"


def test_startup_retries_when_initial_wal_switch_hits_a_lock(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    real = queue_mod._enable_wal
    calls, sleeps = [], []

    def locked_once(conn, path):
        calls.append(path)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(conn, path)

    monkeypatch.setattr(queue_mod, "_enable_wal", locked_once)
    monkeypatch.setattr(queue_mod.time, "sleep", sleeps.append)
    TaskQueue(tmp_db)
    assert len(calls) == 2 and sleeps == [0.5]
    with closing(sqlite3.connect(tmp_db)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def _track_connections(monkeypatch):
    opened, real = [], sqlite3.connect

    def connect(*args, **kwargs):
        conn = real(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(queue_mod.sqlite3, "connect", connect)
    return opened


def _closed(conn):
    try:
        conn.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def test_startup_retries_while_another_connection_holds_begin_exclusive(tmp_db, monkeypatch):
    """Review of b2805e39: a journal_mode PRAGMA in _connect() ran before the
    busy_timeout=3000 + backoff loop, so a held EXCLUSIVE lock failed startup
    once after 10 s and leaked the connection."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    with closing(sqlite3.connect(tmp_db)) as seed:
        seed.execute("CREATE TABLE seed (a)")
        seed.commit()
    holder = sqlite3.connect(tmp_db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")  # rollback journal: blocks even readers
    sleeps = []

    def sleep(delay):
        sleeps.append(delay)
        if holder.in_transaction:
            holder.execute("ROLLBACK")  # the other process lets go during backoff

    monkeypatch.setattr(queue_mod.time, "sleep", sleep)
    opened = _track_connections(monkeypatch)
    try:
        started = time.monotonic()
        queue = TaskQueue(tmp_db)
        elapsed = time.monotonic() - started
    finally:
        holder.close()
    assert sleeps[:1] == [0.5]  # the first attempt entered the retry loop
    assert elapsed < 9  # bounded by busy_timeout=3000, not the 10 s connect timeout
    assert queue._wal_enabled
    assert opened and all(_closed(conn) for conn in opened)
    with closing(sqlite3.connect(tmp_db)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    queue.enqueue(_task("after-lock"))
    assert queue.get_task_status("after-lock") == "pending"


def test_connect_takes_no_lock_for_the_wal_decision(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)
    statements = []
    real = queue_mod.sqlite3.connect

    def connect(*args, **kwargs):
        conn = real(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(queue_mod.sqlite3, "connect", connect)
    with closing(queue._connect()) as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
    assert not any("journal_mode" in sql.lower() for sql in statements), statements


def test_post_open_pragma_failure_closes_the_connection(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    queue = TaskQueue(tmp_db)

    def broken(conn):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(queue_mod, "_apply_wal_connection_pragmas", broken)
    opened = _track_connections(monkeypatch)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        queue._connect()
    assert len(opened) == 1 and _closed(opened[0])


@pytest.mark.skipif(shutil.which("setfacl") is None, reason="needs setfacl")
def test_acl_shared_db_stays_out_of_wal_until_shared_through_setgid_group(tmp_path, monkeypatch):
    """alfred/tasks.db is shared with crew-authz via ACL; -wal/-shm would not carry it."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    home = tmp_path / "proj"
    home.mkdir()
    db = home / "tasks.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE seed (a)")
        conn.commit()
    me = str(os.getuid())
    subprocess.run(["setfacl", "-m", f"u:{me}:rw-", str(db)], check=True)
    os.chmod(home, 0o755)
    os.chmod(db, 0o644)
    TaskQueue(str(db))
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    # What owner_root_enforce_setup.sh applies: setgid group dir + group rw.
    os.chmod(home, 0o2775)
    os.chmod(db, 0o664)
    assert queue_mod._wal_sidecars_shareable(str(db))
    TaskQueue(str(db))
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        conn.execute("INSERT INTO seed VALUES (1)")
        conn.commit()
        assert os.stat(str(db) + "-wal").st_gid == os.stat(home).st_gid
        assert os.stat(str(db) + "-wal").st_mode & 0o060 == 0o060


def test_snapshot_refuses_a_copy_that_stays_in_wal(tmp_path, monkeypatch):
    live = tmp_path / "tasks.db"
    with closing(sqlite3.connect(live)) as db:
        db.execute("CREATE TABLE tasks (task_id TEXT)")
        db.commit()
    import scripts.runtime_swap as runtime_swap
    real_connect = sqlite3.connect

    class _StuckTarget(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "PRAGMA journal_mode=DELETE":
                return super().execute("PRAGMA journal_mode")
            return super().execute(sql, *args)

    def connect(path, *a, **kw):
        if Path(path).name != "tasks.db.pre":
            return real_connect(path, *a, **kw)
        conn = real_connect(path, *a, factory=_StuckTarget, **kw)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    monkeypatch.setattr(runtime_swap.sqlite3, "connect", connect)
    with pytest.raises(RuntimeError, match="journal_mode=wal"):
        runtime_swap.snapshot_db(live, tmp_path / "tasks.db.pre")
