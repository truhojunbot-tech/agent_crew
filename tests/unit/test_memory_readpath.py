"""Read-path regressions for alfred#564 / agent_crew#1088."""
import sqlite3

import pytest

from agent_crew.context_pack import FailurePatternProvider, RetrievalQuery
from agent_crew.memory_hybrid import (
    HybridMemoryStorage,
    _effective_sql,
    _row_record,
    _scope_sql,
)
from agent_crew.memory_runtime import MemoryRecord, MemoryScope

SCOPE = MemoryScope(project="alfred")


@pytest.fixture
def store(tmp_path):
    return HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)


def put(store, key, layer="episodic", text="signal", scope=SCOPE):
    store.put(MemoryRecord(layer, key, {"text": text}, scope))


def legacy_candidates(db, query):
    clause, params = _scope_sql(SCOPE)
    prefix = ("SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created "
              "FROM adr001_memory m ")
    rows = []
    if query:
        rows = db.execute(prefix + "JOIN adr001_fts ON adr001_fts.rowid=m.rowid WHERE "
                          + clause + " AND " + _effective_sql()
                          + " AND adr001_fts MATCH ? ORDER BY bm25(adr001_fts) LIMIT 96",
                          [*params, query]).fetchall()
    seen = {r[0] for r in rows}
    if len(rows) < 96:
        recent = db.execute(prefix + "WHERE " + clause + " AND " + _effective_sql()
                            + " ORDER BY m.created DESC,m.rowid DESC LIMIT 96", params).fetchall()
        rows.extend(r for r in recent if r[0] not in seen)
    return [_row_record(r) for r in rows[:96] if r[1] != "checkpoint"]


@pytest.mark.parametrize("query", ["signal", ""])
def test_checkpoint_exclusion(store, query):
    put(store, "ordinary")
    put(store, "checkpoint", layer="checkpoint")
    with sqlite3.connect(store.path) as db:
        expected = legacy_candidates(db, query)
        assert store._candidates(db, SCOPE, query) == expected


@pytest.mark.parametrize("count", [3, 110])
@pytest.mark.parametrize("query", ["signal", ""])
def test_noncheckpoint_order_unchanged(store, count, query):
    for i in range(count):
        put(store, str(i), text="signal " * (i % 3 + 1))
    with sqlite3.connect(store.path) as db:
        assert store._candidates(db, SCOPE, query) == legacy_candidates(db, query)


def test_only_checkpoint_match_uses_recent(store):
    put(store, "ordinary", text="unrelated")
    put(store, "checkpoint", layer="checkpoint")
    with sqlite3.connect(store.path) as db:
        rows = store._candidates(db, SCOPE, "signal")
    assert [r["key"] for r in rows] == ["ordinary"]


def test_failure_provider_uses_layer_index_and_preserves_scope(store, monkeypatch):
    put(store, "local", layer="failure_pattern")
    put(store, "fleet", layer="failure_pattern", scope=MemoryScope(fleet="shared"))
    put(store, "foreign", layer="failure_pattern", scope=MemoryScope(project="athena"))
    put(store, "noise")
    query = RetrievalQuery(project="alfred", keywords=("signal",))
    baseline = [r for r in store.retrieve(SCOPE, query="signal") if r.layer == "failure_pattern"]
    assert {r.key for r in baseline} == {"local", "fleet"}
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    artifacts = FailurePatternProvider(store).retrieve(query)
    assert {a.artifact_id for a in artifacts} == {"memory:" + r.key for r in baseline}
    sql = next(s for s in statements if s.startswith("SELECT layer,key,value,scope,version"))
    with connect(store.path) as db:
        plan = " ".join(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql))
    assert "SCAN adr001_memory" not in plan
    assert "SEARCH adr001_memory USING INDEX sqlite_autoindex_adr001_memory_1 (layer=?)" in plan


def test_match_error_propagates_to_existing_ranked_handler(store):
    class BrokenMatch:
        def execute(self, sql, params):
            raise sqlite3.OperationalError("fts5: syntax error")
    with pytest.raises(sqlite3.OperationalError, match="syntax error"):
        store._candidates(BrokenMatch(), SCOPE, "signal")


@pytest.mark.parametrize("query", ["signal", ""])
def test_payload_fetch_happens_after_bounded_rowid_selection(store, query):
    put(store, "ordinary")
    statements = []
    with sqlite3.connect(store.path) as db:
        db.set_trace_callback(statements.append)
        store._candidates(db, SCOPE, query)
    ranked = [sql for sql in statements if sql.startswith("SELECT") and "ORDER BY" in sql]
    assert ranked
    # #1485: the recent read is a lazy index walk per scope; its merge stops at
    # the limit (test_issue_1485_candidate_scope_index), so only FTS has LIMIT.
    walks = [sql for sql in ranked if sql.startswith("SELECT m.created,m.rowid,m.layer,")]
    fts = [sql for sql in ranked if sql not in walks]
    assert walks and bool(fts) == bool(query)
    assert all(sql.startswith("SELECT m.rowid FROM ") and "LIMIT 96" in sql for sql in fts)
    assert any("WHERE rowid IN (" in sql for sql in statements)


def test_benchmark_only_opens_readonly_connections(store, monkeypatch):
    import runpy
    from pathlib import Path

    script = runpy.run_path(str(Path(__file__).parents[2] / "scripts/benchmark_memory_readpath.py"))
    connect = sqlite3.connect
    opened = []

    def readonly(database, **kwargs):
        assert database.endswith("?mode=ro")
        assert kwargs["uri"] is True
        opened.append(database)
        return connect(database, **kwargs)

    before = Path(store.path).read_bytes()
    monkeypatch.setattr(sqlite3, "connect", readonly)
    result = script["benchmark"](Path(store.path), "signal")
    assert len(result["results"]) == 9
    assert len(opened) == 19
    assert Path(store.path).read_bytes() == before


def test_project_and_authoritative_layer_use_primary_key(tmp_path, monkeypatch):
    from agent_crew.memory_runtime import SQLiteMemoryStorage

    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="athena")
    put(storage, "owner:local", layer="authoritative", scope=scope)
    put(storage, "owner:foreign", layer="authoritative")
    put(storage, "history", layer="checkpoint", scope=scope)
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert [r.key for r in storage.retrieve(scope, layers={"authoritative"})] == ["owner:local"]
    sql = next(s for s in statements if s.startswith("SELECT layer,key,value,scope,version"))
    assert "'athena'" in sql
    with connect(storage.path) as db:
        plan = " ".join(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql))
    assert "SEARCH adr001_memory" in plan and "(layer=?)" in plan
    assert "sqlite_autoindex_adr001_memory_1" in plan or "PRIMARY KEY" in plan
    assert "idx_adr001_shadow_project_pr" not in plan
    assert "SCAN adr001_memory" not in plan
