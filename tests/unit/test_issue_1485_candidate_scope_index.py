"""The recent and lexical candidate reads are bounded by the scope index (#1485)."""
import hashlib
import json
import random
import sqlite3
import threading
from contextlib import closing

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import (CANDIDATE_LAYERS, MIDDLE_CANDIDATE_LIMIT, HybridMemoryStorage,
                                      _bytes, _effective_sql, _row_record, _scope_sql, _value_size)
from agent_crew.memory_runtime import LAYERS, MemoryScope, procedural_row_servable, procedural_servable_sql

READ = MemoryScope(project="alfred", fleet="fleet")
READS = {
    "project+fleet": READ,
    "project": MemoryScope(project="alfred"),
    "fleet": MemoryScope(fleet="fleet"),
    "empty": MemoryScope(),
    "task": MemoryScope(project="alfred", fleet="fleet", task_id="t1"),
    "all narrow": MemoryScope(project="alfred", fleet="fleet", worktree="w", issue="7",
                              task_id="t1", context_generation=0, provider_session="s"),
}


def _legacy_recent(db, scope):
    """The recent query as it was before #1485."""
    clause, params = _scope_sql(scope)
    layers = ",".join(f"'{layer}'" for layer in CANDIDATE_LAYERS)
    return [row[0] for row in db.execute(
        f"SELECT m.rowid FROM adr001_memory m WHERE m.layer IN ({layers}) AND {clause} AND "
        f"{_effective_sql()} ORDER BY m.created DESC,m.rowid DESC LIMIT ?",
        [*params, MIDDLE_CANDIDATE_LIMIT])]


def _legacy_fts(db, scope, expression):
    """The lexical query as it was before #1485."""
    clause, params = _scope_sql(scope)
    layers = ",".join(f"'{layer}'" for layer in CANDIDATE_LAYERS)
    return [row[0] for row in db.execute(
        "SELECT m.rowid FROM adr001_memory m JOIN adr001_fts ON adr001_fts.rowid=m.rowid "
        f"WHERE m.layer IN ({layers}) AND {clause} AND {_effective_sql()} AND adr001_fts MATCH ? "
        "ORDER BY bm25(adr001_fts,0.0,1.0,1.0) LIMIT ?",
        [*params, expression, MIDDLE_CANDIDATE_LIMIT])]


def _insert(db, key, *, layer="episodic", value=None, scope='{"project":"alfred"}', created=1.0,
            superseded=None, invalidated=None):
    return db.execute(
        "INSERT INTO adr001_memory(layer,key,value,scope,version,created,superseded_by,"
        "invalidated_at) VALUES(?,?,?,?,1,?,?,?)",
        (layer, key, json.dumps(value or {"text": "signal " + key}), scope, created,
         superseded, invalidated)).lastrowid


def _expired():
    return {"lifecycle": {"status": "active", "adoption_receipt": {}, "procedure": {
        "state": "active", "expires_at": 1, "procedure_id": "x", "version": 1,
        "title": "old", "rule": "signal expired"}}}


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """Rows over every layer, scope shape and state, with many created ties."""
    store = HybridMemoryStorage(str(tmp_path_factory.mktemp("m1485") / "memory.db"), embedder=None)
    rng = random.Random(1485)
    with sqlite3.connect(store.path) as db:
        for i in range(4000):
            scope = {}
            for name, values in (
                    ("project", ["alfred", "alfred", "alfred", "other", "", None]),
                    ("fleet", ["fleet", "fleet", "", "elsewhere", None]),
                    ("worktree", [None] * 6 + ["", "w", "x"]), ("issue", [None] * 6 + ["", "7", 7]),
                    ("task_id", [None] * 4 + ["", "t1", "t2"]),
                    ("context_generation", [None] * 6 + [0, 1]),
                    ("provider_session", [None] * 6 + ["", "s"])):
                value = rng.choice(values)
                if value is not None or rng.random() < .3:
                    scope[name] = value
            layer = rng.choice(sorted(LAYERS))
            _insert(db, f"k{i}", layer=layer, scope=json.dumps(scope),
                    value=_expired() if layer == "procedural" and i % 3 == 0 else None,
                    created=rng.choice([None, 1, 2.5, 3, 3, 4.0]),
                    superseded="new" if i % 17 == 0 else None,
                    invalidated=1 if i % 19 == 0 else None)
    return store


@pytest.mark.parametrize("name", READS)
def test_recent_rows_and_order_match_the_old_query(mixed, name):
    with closing(sqlite3.connect(mixed.path)) as db:
        expected = _legacy_recent(db, READS[name])
        assert expected
        assert [row["rowid"] for row in mixed._candidates(db, READS[name], "")] == expected


@pytest.mark.parametrize("name", READS)
def test_lexical_rows_and_order_match_the_old_query(mixed, name):
    layers = "layer:(" + " OR ".join(f'"{layer}"' for layer in CANDIDATE_LAYERS) + ")"
    with closing(sqlite3.connect(mixed.path)) as db:
        lexical = _legacy_fts(db, READS[name], layers + ' AND ("signal")')
        recent = [rowid for rowid in _legacy_recent(db, READS[name]) if rowid not in lexical]
        assert lexical
        assert [row["rowid"] for row in mixed._candidates(db, READS[name], "signal")] == (
            lexical + recent)[:MIDDLE_CANDIDATE_LIMIT]


def test_recent_exclusions_and_ties(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        first = _insert(db, "tie-1", created=5)
        second = _insert(db, "tie-2", created=5, scope='{"project":"alfred","fleet":"fleet"}')
        third = _insert(db, "tie-3", created=5)
        older = _insert(db, "older", created=4, layer="decision")
        _insert(db, "expired", layer="procedural", value=_expired(), created=9)
        _insert(db, "invalidated", invalidated=1, created=9)
        _insert(db, "superseded", superseded="new", created=9)
        _insert(db, "checkpoint", layer="checkpoint", created=9)
        _insert(db, "foreign", scope='{"project":"other"}', created=9)
        _insert(db, "narrow", scope='{"project":"alfred","task_id":"t"}', created=9)
    with closing(sqlite3.connect(store.path)) as db:
        assert [row["rowid"] for row in store._candidates(db, READ, "")] == [
            third, second, first, older]


def test_unservable_newest_rows_do_not_shorten_the_result(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(150):
            _insert(db, f"live{i}", created=i)
        for i in range(250):
            _insert(db, f"old{i}", layer="procedural", value=_expired(), created=1000 + i)
    with closing(sqlite3.connect(store.path)) as db:
        rows = [row["rowid"] for row in store._candidates(db, READ, "")]
        assert rows == _legacy_recent(db, READ) and len(rows) == MIDDLE_CANDIDATE_LIMIT


def _recent_steps(path, read):
    steps = [0]

    def tick():
        steps[0] += 1

    with closing(sqlite3.connect(path)) as db:
        db.set_progress_handler(tick, 100)
        assert len(read(db)) == MIDDLE_CANDIDATE_LIMIT
    return steps[0]


def test_recent_read_cost_is_independent_of_the_row_count(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(20_000):
            _insert(db, f"k{i}", created=i, scope=json.dumps(
                {"project": "alfred" if i % 2 else f"other{i % 50}"}))
    scopes = memory_hybrid._applicable_scopes(READ)
    seen = []
    with closing(sqlite3.connect(store.path)) as db:
        db.set_trace_callback(seen.append)
        store._recent_rows(db, scopes)
        db.set_trace_callback(None)
        walks = [sql for sql in seen if "ORDER BY m.created DESC" in sql]
        assert len(walks) == len(scopes) == 3
        for sql in walks:
            plan = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql)]
            # Only runs of equal timestamps are sorted, never the scope.
            assert plan[1:] == ["USE TEMP B-TREE FOR RIGHT PART OF ORDER BY"]
            assert "INDEX idx_adr001_candidate_scope (" in plan[0]
            assert plan[0].count("<expr>=?") == 7
    bounded = _recent_steps(store.path, lambda db: store._recent_rows(db, scopes))
    # Negative control: the old query visits every candidate row.
    unbounded = _recent_steps(store.path, lambda db: _legacy_recent(db, READ))
    assert bounded * 20 < unbounded, (bounded, unbounded)


def test_index_is_added_to_a_migrated_store_without_rewriting_rows(tmp_path):
    path = str(tmp_path / "memory.db")
    with sqlite3.connect(HybridMemoryStorage(path, embedder=None).path) as db:
        _insert(db, "a")
        db.execute("DROP INDEX idx_adr001_candidate_scope")
        before = db.execute("SELECT rowid,* FROM adr001_memory").fetchall()
    HybridMemoryStorage(path, embedder=None)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT rowid,* FROM adr001_memory").fetchall() == before
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='idx_adr001_candidate_scope'"
                          ).fetchone()


def test_fts_overrun_serves_recent_rows_and_says_so(tmp_path, monkeypatch):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(5):
            _insert(db, f"k{i}", created=i)
    assert store.retrieve_ranked(READ, "signal", "bot", 30, 16000)["lexical_unavailable"] == ""
    monkeypatch.setattr(memory_hybrid, "FTS_BUDGET_SHARE", 0)
    result = store.retrieve_ranked(READ, "signal", "bot", 30, 16000)
    assert result["mode"] == "lexical_only" and result["status"] == "COMPLETE"
    assert result["lexical_unavailable"] == "FTS_BUDGET_EXCEEDED"
    assert [row["key"] for row in result["middle"]] == ["k4", "k3", "k2", "k1", "k0"]


def test_fts_slots_are_released_and_errors_are_not_hidden(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    store._local.deadline = store._budget_clock().clock() + 30
    try:
        with closing(sqlite3.connect(store.path)) as db:
            for _ in range(memory_hybrid.RANKED_WORKERS * 3):
                assert store._fts_rows(db, "SELECT 1", []) == [(1,)]
            with pytest.raises(sqlite3.OperationalError):
                store._fts_rows(db, "SELECT nope", [])
            assert store._fts_rows(db, "SELECT 1", []) == [(1,)]
            held = [memory_hybrid._FTS_SLOTS.acquire(blocking=False)
                    for _ in range(memory_hybrid.RANKED_WORKERS)]
            assert all(held)
            assert store._fts_rows(db, "SELECT 1", []) is None
            for _ in held:
                memory_hybrid._FTS_SLOTS.release()
    finally:
        del store._local.deadline


def test_spent_deadline_is_a_typed_fallback(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        _insert(db, "k")
    result = store.retrieve_ranked(READ, "signal", "bot", 30, 16000, deadline=0,
                                   fallback_marker=threading.Event())
    assert result["mode"] == "fallback" and result["status"] == "PARTIAL"
    assert result["head"] == result["middle"] == []


# ── standing decisions ─────────────────────────────────────────────────────


def _legacy_standing(db, project, fleet):
    """The standing read as it was before its index: whole layer, then sort."""
    clause, params = _scope_sql(MemoryScope(project=project, fleet=fleet))
    return [row[0] for row in db.execute(
        "SELECT m.rowid FROM adr001_memory m INDEXED BY sqlite_autoindex_adr001_memory_1 "
        f"WHERE {clause} AND {_effective_sql()} AND m.layer='decision' "
        "AND json_extract(m.value,'$.kind')='standing_decision' ORDER BY "
        "json_extract(m.value,'$.verb'),json_extract(m.value,'$.subject'),"
        "json_extract(m.value,'$.source_message_id')", params)]


def test_standing_rows_and_order_match_the_old_query(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    rng = random.Random(1485)
    scopes = ['{"project":"alfred"}', '{"project":"alfred","fleet":"fleet"}', '{"fleet":"fleet"}',
              "{}", '{"project":"other"}', '{"project":"alfred","task_id":"t"}']
    with sqlite3.connect(store.path) as db:
        for i in range(400):
            # Few distinct sort keys, missing ones included, so ties are common.
            value = {"kind": rng.choice(["standing_decision"] * 3 + ["plain"]), "n": i}
            for name in ("verb", "subject", "source_message_id"):
                if rng.random() < .8:
                    value[name] = rng.choice(["a", "b", 3])
            _insert(db, f"k{rng.randrange(10**6)}", value=value, scope=rng.choice(scopes),
                    layer=rng.choice(["decision"] * 4 + ["episodic"]),
                    superseded="new" if i % 11 == 0 else None,
                    invalidated=1 if i % 13 == 0 else None)
    for project, fleet in (("alfred", "fleet"), ("alfred", ""), ("", "fleet")):
        head = store.render_head(project, fleet)
        with closing(sqlite3.connect(store.path)) as db:
            expected = _legacy_standing(db, project, fleet)
        assert expected
        assert [r["rowid"] for r in head["records"] + head["standing_overflow"]] == expected


# ── payloads only for rendered rows ────────────────────────────────────────


def _digest(row):
    return hashlib.sha256(json.dumps(row["value"], sort_keys=True).encode()).hexdigest()


def _eager_middle(store, scope, k, byte_budget):
    """The middle as it was built before: read all 96 payloads, then select."""
    head = store.render_head(scope.project, scope.fleet)
    with closing(sqlite3.connect(store.path)) as db:
        rows = [_row_record(db.execute(
            "SELECT rowid,layer,key,value,scope,version,created,incarnation FROM adr001_memory "
            "WHERE rowid=?", (rowid,)).fetchone()) for rowid in _legacy_recent(db, scope)]
    rows = [r for r in rows if procedural_row_servable(r["layer"], r["value"])]
    decisions = {_digest(r) for r in rows if r["layer"] == "decision"}
    rows = [r for r in rows if r["layer"] != "episodic" or _digest(r) not in decisions]
    overflow = {r["rowid"] for r in head["standing_overflow"]}
    in_head = {r["rowid"] for r in head["records"]}
    rows = head["standing_overflow"] + [r for r in rows if r["rowid"] not in overflow | in_head]
    emitted, selected, used = {(r["layer"], r["key"]) for r in head["records"]}, [], 0
    for row in rows:
        if len(selected) >= k:
            break
        if (row["layer"], row["key"]) in emitted:
            continue
        if used + _bytes(row) <= byte_budget:
            selected.append(row)
            used += _bytes(row)
            emitted.add((row["layer"], row["key"]))
    return selected


@pytest.fixture(scope="module")
def varied(tmp_path_factory):
    """Mixed sizes, escapes, repeated values, expired rows and standing rows."""
    store = HybridMemoryStorage(str(tmp_path_factory.mktemp("v1485") / "memory.db"), embedder=None)
    rng = random.Random(7)
    texts = ["x", "\ud55c\uae00 ", "\U0001f600", "C:\\\\users ", "\u00e9\"", "\x01"]
    with sqlite3.connect(store.path) as db:
        for i in range(140):
            layer = rng.choice(sorted(CANDIDATE_LAYERS))
            value = {"text": rng.choice(texts) * rng.choice([1, 20, 300, 2500]), "n": i,
                     "ratio": rng.choice([1.5, 1e30, -0.0])}
            if layer == "decision" and i % 3 == 0:
                value.update(kind="standing_decision", verb=f"v{i}", subject="s")
            if layer == "procedural" and i % 2:
                value = _expired()
            _insert(db, f"k{i}", layer=layer, value=value, created=rng.choice([i, 50]),
                    scope=rng.choice(['{"project":"alfred"}', '{"project":"alfred","fleet":"fleet"}']))
            if layer == "decision":
                # The same value again as an episode, with its keys reordered.
                _insert(db, f"echo{i}", value=dict(reversed(list(value.items()))), created=i + 1)
    return store


@pytest.mark.parametrize("k", [0, 3, 96])
@pytest.mark.parametrize("byte_budget", [0, 700, 5000, 16000, 65536])
def test_rendered_rows_and_order_match_reading_every_payload(varied, k, byte_budget):
    result = varied.retrieve_ranked(READ, "", "bot", k, byte_budget,
                                    deadline=varied._budget_clock().clock() + 60)
    assert result["status"] == "COMPLETE", result
    assert json.dumps(result["middle"]) == json.dumps(_eager_middle(varied, READ, k, byte_budget))


def test_index_columns_agree_with_the_rows(varied):
    with closing(sqlite3.connect(varied.path)) as db:
        rows = db.execute(
            "SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created,m.incarnation,"
            + memory_hybrid._value_size_sql("m") + "," + procedural_servable_sql("m") + ","
            + memory_hybrid.procedural_servable_until_sql("m") + " FROM adr001_memory m").fetchall()
    assert any(row[10] is not None for row in rows)
    for *stored, size, servable, until in rows:
        record = _row_record(tuple(stored))
        assert size == _value_size(record)
        assert size + memory_hybrid._RECORD_OVERHEAD + len(record["layer"]) <= _bytes(record)
        assert bool(servable) == (until is None or until > memory_hybrid.time.time())


def _pages(read):
    """4 KiB pages this thread asks the kernel for, whether or not cached."""
    def count():
        with open("/proc/thread-self/io") as stats:
            return int(stats.readline().split()[1])
    before = count()
    result = read()
    return result, (count() - before) // 4096


def test_rows_that_are_not_rendered_cost_no_table_page(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(300):
            _insert(db, f"k{i}", created=i, value={"text": "x" * 20_000, "n": i})
    scopes = memory_hybrid._applicable_scopes(READ)

    def fill(byte_budget, eager=False):
        with closing(sqlite3.connect(store.path)) as db:
            seen = []
            rows = store._recent_rows(db, scopes)
            db.set_trace_callback(seen.append)
            if eager:
                rows = store._complete(db, rows)
            selected, _ = store._fill_middle(db, rows, rows, [], 30, byte_budget, float("inf"))
            return len(selected), sum("adr001_memory" in sql for sql in seen)

    (rendered, reads), none = _pages(lambda: fill(10_000))
    assert (rendered, reads) == (0, 0)
    (rendered, reads), two = _pages(lambda: fill(45_000))
    assert (rendered, reads) == (2, 2)
    # Negative control: reading every candidate first costs its pages.
    (rendered, _), eager = _pages(lambda: fill(45_000, eager=True))
    assert rendered == 2
    assert none < 30 and two < none + 30 and eager > MIDDLE_CANDIDATE_LIMIT * 5, (none, two, eager)


def test_deadline_spent_during_payload_reads_is_a_typed_fallback(tmp_path, monkeypatch):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(5):
            _insert(db, f"k{i}", created=i)
    fill = store._fill_middle
    monkeypatch.setattr(store, "_fill_middle", lambda *args: fill(*args[:-1], 0))
    result = store.retrieve_ranked(READ, "", "bot", 30, 16000)
    assert result["mode"] == "fallback" and result["status"] == "PARTIAL"
    # Time is left on the real deadline, so the fallback still answers in full.
    assert all("value" in row for row in result["middle"])
