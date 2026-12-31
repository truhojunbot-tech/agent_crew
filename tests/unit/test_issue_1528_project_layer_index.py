"""Project-memory reads use the active, non-checkpoint rows in creation order."""
import sqlite3

import pytest

from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import SQLiteMemoryStorage

INDEX = "idx_adr001_project_layer_created"
READ = """
    SELECT key, scope, created FROM adr001_memory
    WHERE COALESCE(json_extract(scope,'$.project'),'')=? AND layer=?
      AND superseded_by IS NULL AND invalidated_at IS NULL
      AND (key<'checkpoint:' OR key>='checkpoint;')
    ORDER BY created DESC
"""


def indexes(db):
    return {row[1] for row in db.execute("PRAGMA index_list(adr001_memory)")}


@pytest.fixture
def revision_db(tmp_path):
    path = str(tmp_path / "memory.db")
    SQLiteMemoryStorage(path)
    with sqlite3.connect(path) as db:
        SQLiteMemoryStorage._ensure_revision_columns(db)
    return path


def test_legacy_table_skips_project_layer_index(tmp_path):
    path = str(tmp_path / "legacy.db")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE adr001_memory (layer TEXT, key TEXT, value TEXT, scope TEXT, "
                   "version INTEGER, created REAL, PRIMARY KEY(layer,key,scope))")
    SQLiteMemoryStorage(path)
    with sqlite3.connect(path) as db:
        assert INDEX not in indexes(db)


def test_first_hybrid_open_provisions_index_with_revision_columns(tmp_path):
    path = str(tmp_path / "hybrid.db")
    HybridMemoryStorage(path, embedder=None)
    with sqlite3.connect(path) as db:
        assert INDEX in indexes(db)


def test_project_layer_index_follows_hybrid_rollback_and_reopen(tmp_path):
    from scripts.drop_hybrid_memory import drop_hybrid_schema

    path = tmp_path / "hybrid.db"
    HybridMemoryStorage(str(path), embedder=None).close()
    drop_hybrid_schema(path, apply=False)
    with sqlite3.connect(path) as db:
        assert INDEX in indexes(db)

    drop_hybrid_schema(path, apply=True)
    with sqlite3.connect(path) as db:
        assert INDEX not in indexes(db)

    HybridMemoryStorage(str(path), embedder=None).close()
    with sqlite3.connect(path) as db:
        assert INDEX in indexes(db)


def test_writable_open_creates_index_once(revision_db):
    SQLiteMemoryStorage(revision_db)
    with sqlite3.connect(revision_db) as db:
        assert INDEX in indexes(db)
        version = db.execute("PRAGMA schema_version").fetchone()
        SQLiteMemoryStorage(revision_db)
        assert db.execute("PRAGMA schema_version").fetchone() == version


def test_read_only_and_existing_leave_revision_schema_untouched(revision_db):
    with sqlite3.connect(revision_db) as db:
        version = db.execute("PRAGMA schema_version").fetchone()
        SQLiteMemoryStorage.existing(revision_db)
        HybridMemoryStorage(revision_db, read_only=True, embedder=None)
        assert db.execute("PRAGMA schema_version").fetchone() == version
        assert INDEX not in indexes(db)


def test_project_layer_plan_and_rows(revision_db):
    scope = '{"project":"p"}'
    params = ("p", "episodic")
    with sqlite3.connect(revision_db) as db:
        db.executemany("""
            INSERT INTO adr001_memory(layer,key,scope,created,superseded_by,invalidated_at)
            VALUES (?,?,?,?,?,?)
        """, [
            ("episodic", "checkpoint", scope, 1, None, None),
            ("episodic", "checkpoint:", scope, 2, None, None),
            ("episodic", "checkpoint:abc", scope, 3, None, None),
            ("episodic", "checkpoint;", scope, 4, None, None),
            ("episodic", "new", scope, 5, None, None),
            ("episodic", "old", scope, 6, "new", None),
            ("episodic", "invalid", scope, 7, None, 8),
            ("episodic", "foreign", '{"project":"q"}', 8, None, None),
            ("procedural", "other", scope, 9, None, None),
        ])
        assert INDEX not in indexes(db)
        before = db.execute(READ, params).fetchall()
        assert before == [("new", scope, 5), ("checkpoint;", scope, 4), ("checkpoint", scope, 1)]

    SQLiteMemoryStorage(revision_db)
    with sqlite3.connect(revision_db) as db:
        plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + READ, params))
        assert INDEX in plan
        assert "TEMP B-TREE" not in plan
        assert db.execute(READ, params).fetchall() == before
        # The partial index itself should contain only the five eligible rows across all scopes.
        db.execute(f"ANALYZE {INDEX}")
        stat, = db.execute("SELECT stat FROM sqlite_stat1 WHERE idx=?", (INDEX,)).fetchone()
        assert int(stat.split()[0]) == 5
