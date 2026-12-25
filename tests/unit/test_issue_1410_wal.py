"""#1410: crew tasks.db runs in WAL so readers never block writers."""

import hashlib
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import closing
from pathlib import Path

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
