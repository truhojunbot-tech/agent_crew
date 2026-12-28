"""Layer-first FTS parity and deterministic row-scan regression coverage.

CPU timing is benchmarked outside CI by scripts/bench_1111_capture.py.
"""
import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_crew import memory_runtime as runtime

SCOPE = runtime.MemoryScope(project="athena")
CONNECT = sqlite3.connect


class LegacyConnection(sqlite3.Connection):
    """Run the pre-1111 MATCH and rank while retaining every other clause."""

    def execute(self, sql, parameters=()):
        if "JOIN adr001_fts" in sql:
            sql = sql.replace("bm25(adr001_fts, 0.0, 1.0, 1.0)", "bm25(adr001_fts)")
            parameters = list(parameters)
            for i, value in enumerate(parameters):
                if isinstance(value, str) and value.startswith('layer:"'):
                    parameters[i] = value.split(" AND (", 1)[1][:-1]
        return super().execute(sql, parameters)


def read(reader, query="owner statement decision", layer="episodic"):
    return reader.retrieve_layer_ranked(SCOPE, layer, query, 10000, 10000000)


def serialized(result):
    return json.dumps(result, default=asdict, sort_keys=True).encode()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("fts")
    store = runtime.SQLiteMemoryStorage(str(tmp_path / "source.db"))
    for layer in sorted(runtime.LAYERS):
        for i, scope in enumerate((
            SCOPE, runtime.MemoryScope(fleet="shared"), runtime.MemoryScope(),
            runtime.MemoryScope(project="other"), runtime.MemoryScope(project="athena", issue="1"),
        )):
            for j, text in enumerate(("owner statement", "decision", "checkpoint", "signal signal", "signal")):
                store.put(runtime.MemoryRecord(layer, f"{i}-{j}", {"text": text}, scope))
        for key in ("invalid", "retired"):
            store.put(runtime.MemoryRecord(layer, key, {"text": "owner decision signal"}, SCOPE))
    for scope in (SCOPE, runtime.MemoryScope(fleet="shared")):
        store.put(runtime.MemoryRecord("episodic", "tie", {"text": "signal"}, scope))
    first = None
    for i in range(55):
        text = f"owner statement {i}"
        record = runtime.capture_owner_statement(
            store, project="athena", target_project="athena", text=text, source_ref="test",
            proof={"status": "VERIFIED", "chat_id": "42", "user_id": "42",
                   "message_id": str(i), "ts": "now",
                   "text_sha256": hashlib.sha256(text.encode()).hexdigest()},
            supersedes=[first.key] if i == 1 else [])
        first = first or record
    with CONNECT(store.path) as db:
        db.execute("UPDATE adr001_memory SET invalidated_at=1 WHERE key='invalid'")
        db.execute("UPDATE adr001_memory SET superseded_by='0-0' WHERE key='retired'")
        db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) SELECT rowid,layer,key,value FROM adr001_memory")
        db.commit()
        with CONNECT(tmp_path / "snapshot.db") as dest:
            db.backup(dest)
    path = tmp_path / "snapshot.db"
    path.chmod(0o444)
    return runtime.SQLiteMemoryStorage.existing(str(path))


def legacy(monkeypatch):
    monkeypatch.setattr(runtime.sqlite3, "connect",
                        lambda *a, **kw: CONNECT(*a, factory=LegacyConnection, **kw))


@pytest.mark.parametrize("query", ["owner statement decision", "decision", "checkpoint", "signal", "", "!!!"])
@pytest.mark.parametrize("layer", ["episodic", "procedural"])
def test_byte_parity(snapshot, monkeypatch, query, layer):
    # A worker pause can exhaust the 250 ms production deadline on just one
    # read. Compare completed reads here and exercise expiry in test_deadline.
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "10")
    before = Path(snapshot.path).read_bytes()
    actual = read(snapshot, query, layer)
    with monkeypatch.context() as patch:
        legacy(patch)
        expected = read(snapshot, query, layer)
    assert actual["status"] == "AVAILABLE", actual["reason"]
    assert expected["status"] == "AVAILABLE", expected["reason"]
    assert serialized(actual) == serialized(expected)
    assert Path(snapshot.path).read_bytes() == before


def test_owner_and_every_layer_parity(snapshot, monkeypatch):
    def capture():
        return (
            runtime._scoped_owner_records(snapshot, "athena"),
            runtime.effective_owner_statements(snapshot, "athena"),
            [snapshot.retrieve(SCOPE, layers={layer}) for layer in sorted(runtime.LAYERS)],
        )
    actual = capture()
    with monkeypatch.context() as patch:
        legacy(patch)
        assert actual == capture()
    assert len(actual[0]) == 55
    assert len(actual[1]) == 54
    # Authority is complete and correction precedence is preserved.
    assert actual[0][0].key not in {r.key for r in actual[1]}


@pytest.mark.parametrize("fts", ["missing", "legacy"])
def test_fallback(snapshot, tmp_path, monkeypatch, fts):
    import shutil
    path = tmp_path / "fallback.db"
    shutil.copyfile(snapshot.path, path)
    snapshot = runtime.SQLiteMemoryStorage.existing(str(path))
    with CONNECT(snapshot.path) as db:
        db.execute("DROP TABLE adr001_fts")
        if fts == "legacy":
            db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(key,body)")
            db.execute("INSERT INTO adr001_fts(rowid,key,body) SELECT rowid,key,value FROM adr001_memory")
    actual = read(snapshot, "signal")
    with monkeypatch.context() as patch:
        legacy(patch)
        assert actual == read(snapshot, "signal")


def test_deadline(snapshot, monkeypatch):
    ticks = iter([0, 0, 1])
    monkeypatch.setattr(runtime.time, "monotonic", lambda: next(ticks, 1))
    assert read(snapshot) == {"status": "UNKNOWN", "reason": "deadline",
                              "rows": [], "bytes": 0, "truncated": False}


def test_quoted_layer_rejected_before_sql(snapshot, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("unsupported quoted layer must not access the database")
    monkeypatch.setattr(runtime.sqlite3, "connect", forbidden)
    assert read(snapshot, layer='episodic" OR checkpoint')['reason'] == "UNSUPPORTED_LAYER"


class CountingMixin:
    """Record the ranked query and count every SQLite VM step it costs.

    The VM step count and the FTS rows the MATCH selects are deterministic for
    a given database and SQLite build, unlike wall or CPU time (#1111: a
    single-sample CPU ratio failed 1 of 8 runs at host load ~10).
    """

    def execute(self, sql, parameters=()):
        if "JOIN adr001_fts" in sql:
            self.ranked = (sql, list(parameters))
        return super().execute(sql, parameters)

    def set_progress_handler(self, handler, n):
        def counted():
            self.steps += 1
            return handler() if handler and self.steps % n == 0 else 0
        self.steps = 0
        return super().set_progress_handler(counted if handler else None, 1)


class CountingConnection(CountingMixin, sqlite3.Connection):
    pass


class CountingLegacyConnection(LegacyConnection, CountingConnection):
    """Counts the legacy statement as SQLite actually runs it."""


def counted_read(store, monkeypatch, factory, query):
    connections = []
    def connect(*a, **kw):
        db = CONNECT(*a, factory=factory, **kw)
        connections.append(db)
        return db
    with monkeypatch.context() as patch:
        patch.setattr(runtime.sqlite3, "connect", connect)
        result = read(store, query)
    db, = connections
    sql, params = db.ranked
    match = next(p for p in params if isinstance(p, str) and '"' in p)
    with CONNECT(store.path) as plain:
        matched = plain.execute("SELECT count(*) FROM adr001_fts WHERE adr001_fts MATCH ?",
                                [match]).fetchone()[0]
    return result, sql, match, matched, db.steps


def test_layer_match_and_row_scan(tmp_path, monkeypatch):
    store = runtime.SQLiteMemoryStorage(str(tmp_path / "large.db"))
    with CONNECT(store.path) as db:
        rows = [(layer, f"k{i}", '{"text":"owner statement decision"}',
                 json.dumps(asdict(SCOPE)), 1, 0)
                for layer, count in (("episodic", 100), ("checkpoint", 60000))
                for i in range(count)]
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES(?,?,?,?,?,?)", rows)
        db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) SELECT rowid,layer,key,value FROM adr001_memory")
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS", "10")
    actual, sql, match, after_rows, after_steps = counted_read(
        store, monkeypatch, CountingConnection, "owner")
    expected, legacy_sql, legacy_match, before_rows, before_steps = counted_read(
        store, monkeypatch, CountingLegacyConnection, "owner")
    assert actual["status"] == "AVAILABLE" and len(actual["rows"]) == 100
    assert actual == expected
    # The fast path is chosen, and it intersects postings before the join:
    # only the requested layer's rows reach the join, scope filter and sort.
    assert (match, legacy_match) == ('layer:"episodic" AND ("owner")', '"owner"')
    assert "ORDER BY bm25(adr001_fts, 0.0, 1.0, 1.0),m.key,m.rowid" in sql
    assert "ORDER BY bm25(adr001_fts),m.key,m.rowid" in legacy_sql
    assert (after_rows, before_rows) == (100, 60100)
    print(f"synthetic retrieve VM steps: before={before_steps} after={after_steps}")
    assert after_steps <= before_steps * .5


def test_match_is_layer_first_and_rank_ignores_layer(snapshot, monkeypatch):
    statements = []
    def traced(*args, **kwargs):
        db = CONNECT(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db
    monkeypatch.setattr(runtime.sqlite3, "connect", traced)
    assert read(snapshot, "owner signal")["status"] == "AVAILABLE"
    sql = next(s for s in statements if "JOIN adr001_fts" in s)
    assert """layer:"episodic" AND ("owner" OR "signal")""" in sql
    assert "ORDER BY bm25(adr001_fts, 0.0, 1.0, 1.0),m.key,m.rowid" in sql


def traced_sql(monkeypatch, fn):
    statements = []
    def traced(*args, **kwargs):
        db = CONNECT(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db
    with monkeypatch.context() as patch:
        patch.setattr(runtime.sqlite3, "connect", traced)
        result = fn()
    return result, next(s for s in statements if "JOIN adr001_fts" in s)


@pytest.fixture
def layer_term_store(tmp_path):
    """r0 review repro plus variable-length rows mentioning layer names."""
    store = runtime.SQLiteMemoryStorage(str(tmp_path / "layer.db"))
    scope = json.dumps(asdict(SCOPE))
    rows = [("episodic", "a", json.dumps({"text": "x " * 25}), scope, 1, 0),
            ("episodic", "z", json.dumps({"text": "x"}), scope, 1, 0)]
    rows += [("checkpoint", f"c{i}", json.dumps({"text": "x episodic"}), scope, 1, 0)
             for i in range(30)]
    rows += [(layer, f"{layer}-{i}", json.dumps({"text": " ".join(
                 ["procedural decision owner"] * (i % 4 + 1) + ["pad"] * (i * 3))}), scope, 1, 0)
             for layer in ("episodic", "procedural", "decision") for i in range(12)]
    with CONNECT(store.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                       "VALUES(?,?,?,?,?,?)", rows)
        db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) "
                   "SELECT rowid,layer,key,value FROM adr001_memory")
    return store


def bounded_reads(store, query, layer):
    return [store.retrieve_layer_ranked(SCOPE, layer, query, k, budget)
            for k, budget in ((1, 10000000), (3, 10000000), (10000, 10000000), (10000, 300))]


def assert_legacy_parity(store, monkeypatch, query, layer):
    actual = bounded_reads(store, query, layer)
    with monkeypatch.context() as patch:
        legacy(patch)
        expected = bounded_reads(store, query, layer)
    assert all(r["status"] == "AVAILABLE" for r in actual)
    assert serialized(actual) == serialized(expected)
    return actual


def test_review_repro_requested_layer_term_keeps_legacy_order(tmp_path, monkeypatch):
    store = runtime.SQLiteMemoryStorage(str(tmp_path / "repro.db"))
    scope = json.dumps(asdict(SCOPE))
    rows = [("episodic", "a", json.dumps({"text": "x " * 25}), scope, 1, 0),
            ("episodic", "z", json.dumps({"text": "x"}), scope, 1, 0)]
    rows += [("checkpoint", f"c{i}", json.dumps({"text": "x"}), scope, 1, 0) for i in range(30)]
    with CONNECT(store.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                       "VALUES(?,?,?,?,?,?)", rows)
        db.execute("CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) "
                   "SELECT rowid,layer,key,value FROM adr001_memory")
        order = ("SELECT key FROM adr001_fts WHERE adr001_fts MATCH ? "
                 "AND layer='episodic' ORDER BY {},key")
        original = [r[0] for r in db.execute(order.format("bm25(adr001_fts)"), ['"episodic"'])]
        zeroed = [r[0] for r in db.execute(order.format("bm25(adr001_fts, 0.0, 1.0, 1.0)"),
                                           ['layer:"episodic" AND ("episodic")'])]
    # The r0 fast path would reorder this workload; retrieve must not.
    assert original == ["z", "a"] and zeroed == ["a", "z"]
    actual = assert_legacy_parity(store, monkeypatch, "episodic", "episodic")
    assert [r.key for r in actual[0]["rows"]] == ["z"]
    assert [r.key for r in actual[2]["rows"]] == ["z", "a"]


@pytest.mark.parametrize("query", ["episodic", "EPISODIC", "Episodic owner", "épisodic",
                                   "x episodic_x", "owner EpIsOdIc pad"])
def test_requested_layer_term_uses_original_query(layer_term_store, monkeypatch, query):
    assert_legacy_parity(layer_term_store, monkeypatch, query, "episodic")
    _, sql = traced_sql(monkeypatch, lambda: read(layer_term_store, query))
    assert 'layer:"' not in sql
    assert "ORDER BY bm25(adr001_fts),m.key,m.rowid" in sql


@pytest.mark.parametrize("query,layer", [
    ("procedural", "procedural"), ("PROCEDURAL decision owner", "procedural"),
    ("decision", "episodic"), ("procedural", "episodic"), ("decision owner pad", "procedural"),
    ("checkpoint", "episodic"), ("x pad", "episodic"), ("owner", "procedural")])
def test_layer_name_and_mixed_terms_parity(layer_term_store, monkeypatch, query, layer):
    assert_legacy_parity(layer_term_store, monkeypatch, query, layer)


@pytest.mark.parametrize("query,fast", [
    ("owner", True), ("x pad", True), ("owner_x PAD 42", True),
    ("decision", True), ("checkpoint owner", True), ("FAILURE", True),
    ("procedural", True), ("owner statement decision", True),
    ("episodic", False), ("decision Episodic", False), ("x_episodic_", False)])
def test_fast_path_only_for_plain_ascii_non_layer_terms(layer_term_store, monkeypatch, query, fast):
    _, sql = traced_sql(monkeypatch, lambda: read(layer_term_store, query))
    assert ('layer:"episodic" AND (' in sql) is fast


def build_store(path, rows, fts_ddl="CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)"):
    store = runtime.SQLiteMemoryStorage(str(path))
    scope = json.dumps(asdict(SCOPE))
    with CONNECT(store.path) as db:
        db.executemany("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                       "VALUES(?,?,?,?,?,?)",
                       [(layer, key, json.dumps({"text": text}), scope, 1, 0)
                        for layer, key, text in rows])
        db.execute(fts_ddl)
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) "
                   "SELECT rowid,layer,key,value FROM adr001_memory")
    return store


REPRO_ROWS = ([("episodic", "a", "x " * 25), ("episodic", "z", "x")]
              + [("checkpoint", f"c{i}", "x") for i in range(30)])


def test_r1_review_repro_unicode61_separator_uses_legacy(tmp_path, monkeypatch):
    store = build_store(tmp_path / "sep.db", REPRO_ROWS)
    query = "\u19b0episodic"
    with CONNECT(store.path) as db:
        # Python sees one \w term; unicode61 splits it and hits the layer column.
        order = ("SELECT key FROM adr001_fts WHERE adr001_fts MATCH ? "
                 "AND layer='episodic' ORDER BY {},key")
        original = [r[0] for r in db.execute(order.format("bm25(adr001_fts)"),
                                             ['"' + query + '"'])]
        zeroed = [r[0] for r in db.execute(order.format("bm25(adr001_fts, 0.0, 1.0, 1.0)"),
                                           ['layer:"episodic" AND ("' + query + '")'])]
    assert original == ["z", "a"] and zeroed == ["a", "z"]
    actual = assert_legacy_parity(store, monkeypatch, query, "episodic")
    assert [r.key for r in actual[0]["rows"]] == ["z"]
    assert [r.key for r in actual[2]["rows"]] == ["z", "a"]
    assert actual[3]["truncated"] == (len(actual[3]["rows"]) < 2)
    _, sql = traced_sql(monkeypatch, lambda: read(store, query))
    assert 'layer:"' not in sql


@pytest.mark.parametrize("query,fast", [
    ("\u19b0episodic", False), ("caf\u00e9 x", False), ("\u8a18\u61b6 x", False),
    ("\u00e9pisodic", False), ("\uff58", False), ("x\u0660", False),
    # NBSP and a lone combining mark are not \w: the MATCH only ever sees
    # separate plain ASCII terms, so these stay on the fast path.
    ("x\u00a0y", True), ("x\u0301 owner", True)])
def test_non_ascii_terms_use_legacy(layer_term_store, monkeypatch, query, fast):
    _, sql = traced_sql(monkeypatch, lambda: read(layer_term_store, query))
    assert ('layer:"' in sql) is fast
    assert_legacy_parity(layer_term_store, monkeypatch, query, "episodic")


@pytest.mark.parametrize("ddl", [
    "CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body,tokenize='trigram')",
    "CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body,tokenize='porter unicode61')",
    "CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body,extra)",
    "CREATE VIRTUAL TABLE adr001_fts USING fts5(key,layer,body)"])
def test_non_default_fts_schema_uses_legacy(tmp_path, monkeypatch, ddl):
    store = build_store(tmp_path / "schema.db", REPRO_ROWS + [("episodic", "o", "owner x")], ddl)
    _, sql = traced_sql(monkeypatch, lambda: read(store, "owner"))
    assert 'layer:"' not in sql
    assert "ORDER BY bm25(adr001_fts),m.key,m.rowid" in sql
    assert_legacy_parity(store, monkeypatch, "owner", "episodic")


@pytest.mark.parametrize("query", ["owner", "signal", "owner statement", "signal_x 7"])
@pytest.mark.parametrize("layer", ["episodic", "procedural"])
def test_ascii_fast_path_snapshot_parity(snapshot, monkeypatch, query, layer):
    actual, sql = traced_sql(monkeypatch, lambda: read(snapshot, query, layer))
    assert f'layer:"{layer}" AND (' in sql
    with monkeypatch.context() as patch:
        legacy(patch)
        expected = read(snapshot, query, layer)
    assert actual["status"] == "AVAILABLE"
    assert serialized(actual) == serialized(expected)


@pytest.mark.parametrize("layer", ["episodic", "procedural"])
def test_issue_baseline_query_takes_fast_path(layer_term_store, snapshot, monkeypatch, layer):
    query = "owner statement decision"
    for store in (layer_term_store, snapshot):
        _, sql = traced_sql(monkeypatch, lambda: read(store, query, layer))
        assert f'layer:"{layer}" AND ("owner" OR "statement" OR "decision")' in sql
        assert_legacy_parity(store, monkeypatch, query, layer)


@pytest.mark.parametrize("query,layer", [
    ("decision", "episodic"), ("checkpoint", "procedural"), ("checkpoint owner", "episodic"),
    ("failure_pattern x", "episodic"), ("authoritative", "procedural")])
def test_other_layer_name_fast_path_parity(tmp_path, monkeypatch, query, layer):
    # Other-layer rows whose layer column hits the term, with variable lengths,
    # must not change the requested layer's order.
    rows = [(layer, "a", "x " * 25 + query), (layer, "z", "x " + query), (layer, "m", "x")]
    rows += [(other, f"{other}-{i}", " ".join([query] * (i % 3 + 1) + ["pad"] * i))
             for other in ("decision", "checkpoint", "failure_pattern", "authoritative")
             for i in range(15)]
    store = build_store(tmp_path / "other.db", rows)
    _, sql = traced_sql(monkeypatch, lambda: read(store, query, layer))
    assert f'layer:"{layer}" AND (' in sql
    actual = assert_legacy_parity(store, monkeypatch, query, layer)
    hits_m = "x" in query.split()
    assert {r.key for r in actual[2]["rows"]} == {"a", "z"} | ({"m"} if hits_m else set())


@pytest.mark.parametrize("layer,terms,safe", [
    ("failure_pattern", ["failure"], False), ("failure_pattern", ["PATTERN"], False),
    ("failure_pattern", ["x_failure"], False), ("failure_pattern", ["failurepattern"], True),
    ("failure_pattern", ["episodic"], True), ("episodic", ["failure_pattern"], True),
    ("episodic", ["Episodic"], False), ("episodic", ["owner"], True),
    ("episodic", ["AND"], False), ("episodic", ["near"], False), ("episodic", ["x_or"], False)])
def test_requested_layer_tokens_and_operators(layer, terms, safe):
    assert runtime._layer_first_fts_safe(
        runtime._DEFAULT_FTS_SQL, layer, " ".join(terms), terms) is safe


@pytest.mark.parametrize("query", ["body:owner", "layer: episodic", "key:x", "owner*", '"owner"',
                                   "^owner", "owner AND x", "x OR pad", "NOT owner",
                                   "NEAR(owner x)", "owner (x)"])
def test_fts_syntax_collision_uses_legacy(layer_term_store, monkeypatch, query):
    _, sql = traced_sql(monkeypatch, lambda: read(layer_term_store, query))
    assert 'layer:"' not in sql
    assert_legacy_parity(layer_term_store, monkeypatch, query, "episodic")
