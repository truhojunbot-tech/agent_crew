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
                                      _bytes, _effective_sql, _row_record, _scope_sql, _value_facts)
from agent_crew.memory_runtime import (_PROCEDURE_ACTIVE, LAYERS, MemoryScope,
                                       procedural_row_servable, procedural_servable_sql)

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
    return {"lifecycle": {"status": _PROCEDURE_ACTIVE, "adoption_receipt": {}, "procedure": {
        "state": _PROCEDURE_ACTIVE, "expires_at": 1, "procedure_id": "x", "version": 1,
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
        assert len(walks) == 2 * len(scopes) == 6
        for sql in walks:
            plan = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql)]
            assert plan[1:] == []
            assert "INDEX idx_adr001_candidate_facts (" in plan[0]
            assert plan[0].count("<expr>=?") == 8
    bounded = _recent_steps(store.path, lambda db: store._recent_rows(db, scopes)[0])
    # Negative control: the old query visits every candidate row.
    unbounded = _recent_steps(store.path, lambda db: _legacy_recent(db, READ))
    assert bounded * 20 < unbounded, (bounded, unbounded)


def test_index_is_added_to_a_migrated_store_without_rewriting_rows(tmp_path):
    path = str(tmp_path / "memory.db")
    with sqlite3.connect(HybridMemoryStorage(path, embedder=None).path) as db:
        _insert(db, "a")
        db.execute("DROP INDEX idx_adr001_candidate_facts")
        before = db.execute("SELECT rowid,* FROM adr001_memory").fetchall()
    HybridMemoryStorage(path, embedder=None)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT rowid,* FROM adr001_memory").fetchall() == before
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='idx_adr001_candidate_facts'"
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
    # Dropping a long repeated value takes a payload read. Past the limit the
    # answer says so, and still equals the eager one if all were repeats.
    assert result["reason"] == ("PAYLOAD_PROBE_LIMIT" if (k, byte_budget) == (96, 65536) else "")
    assert json.dumps(result["middle"]) == json.dumps(_eager_middle(varied, READ, k, byte_budget))


def _assert_facts(store):
    """The index facts of every candidate equal what Python says about the row."""
    with closing(sqlite3.connect(store.path)) as db:
        rows = [(row, exact) for (exact,) in db.execute(
                    "SELECT DISTINCT json_array(" + memory_hybrid._SCOPE_COLUMNS + ") FROM adr001_memory")
                for row in db.execute(memory_hybrid._CANDIDATE_SELECT + memory_hybrid._CANDIDATE_IN_SCOPE,
                                      json.loads(exact))]
        assert rows
        for row, exact in rows:
            fact = memory_hybrid._candidate_record(row, tuple(json.loads(exact)))
            stored = _row_record(db.execute(
                "SELECT rowid,layer,key,value,scope,version,created,incarnation FROM adr001_memory "
                "WHERE rowid=?", (fact["rowid"],)).fetchone())
            assert fact["facts"] == _value_facts(stored["value"])
            assert fact["size"] == _bytes(stored)
            assert {k: fact[k] for k in ("layer", "key", "created")} == {
                k: stored[k] for k in ("layer", "key", "created")}
            if fact["short"] is not None:
                assert json.loads(fact["short"]) == stored["value"]
            until = row[2]
            servable = db.execute("SELECT " + procedural_servable_sql("m") + " FROM adr001_memory m "
                                  "WHERE rowid=?", (fact["rowid"],)).fetchone()[0]
            assert bool(servable) == (until is None or until > memory_hybrid.time.time())
    return rows


def test_index_facts_agree_with_the_rows(varied):
    assert any(row[2] is not None for row, _ in _assert_facts(varied))


def test_index_facts_agree_for_either_json_escaping(tmp_path):
    """Alfred's writer stores raw UTF-8, this repository's writes ASCII escapes."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    chars = ['"', "\\", "/", "\n", "\r", "\t", "\b", "\f", "\x00", "\x01", "\x1f", "\x7f", "~", "'",
             "\u2028", "\ud55c", "\U0001f600", "\\u0041", "\\n", " ", "0", "9", "e", "{", ":", ","]
    rng = random.Random(3)
    values = [{"text": char} for char in chars] + [
        {"".join(rng.choices(chars, k=3)): ["".join(rng.choices(chars, k=rng.choice([5, 90, 400]))),
                                            rng.random(), None, True, {}, []]} for _ in range(200)]
    with sqlite3.connect(store.path) as db:
        for i, value in enumerate(values):
            for ascii_only in (True, False):
                db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created,incarnation)"
                           " VALUES('episodic',?,?,?,1,?,?)",
                           (f"k{i}{ascii_only}", json.dumps(value, ensure_ascii=ascii_only),
                            '{"project":"alfred"}', i + .5, "a" * 32 if i % 2 else None))
    _assert_facts(store)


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
            rows, _ = store._recent_rows(db, scopes)
            db.set_trace_callback(seen.append)
            if eager:
                rows = store._complete(db, rows)
            selected, _, _ = store._fill_middle(db, rows, rows, [], 30, byte_budget, float("inf"))
            return len(selected), sum("adr001_memory" in sql for sql in seen)

    (rendered, reads), none = _pages(lambda: fill(10_000))
    assert (rendered, reads) == (0, 0)
    (rendered, reads), two = _pages(lambda: fill(45_000))
    assert (rendered, reads) == (2, 2)
    # Negative control: reading every candidate first costs its pages.
    (rendered, _), eager = _pages(lambda: fill(45_000, eager=True))
    assert rendered == 2
    assert none < 30 and two < none + 30 and eager > MIDDLE_CANDIDATE_LIMIT * 5, (none, two, eager)


@pytest.mark.parametrize("tied", [96, 383, 384, 385, 1000])
def test_large_rows_of_one_timestamp_cost_no_table_page(tmp_path, tied):
    """Ties, large values and none or one that fits, together (review of PR #1492)."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(tied):
            _insert(db, f"k{i}", created=5, value={"text": "x" * 20_000, "n": i})
    cut = tied > memory_hybrid.CANDIDATE_WALK_LIMIT
    # The whole read, on one new connection: every table row it touches is at
    # least five pages, and a describing read touched 96 of them.
    (rows, incomplete), _, pages = _cost(store, _recent(store))
    assert incomplete == ("TIED_ROWS_LIMIT" if cut else "")
    with closing(sqlite3.connect(store.path)) as db:
        assert [row["rowid"] for row in rows] == ([] if cut else _legacy_recent(db, READ))
        ids = _legacy_recent(db, READ)
    _, _, described = _cost(store, lambda db: db.execute(
        memory_hybrid._CANDIDATE_SELECT + "m.rowid IN (" + ",".join(map(str, ids)) + ")").fetchall())
    # Negative control: describing the same rows from the table, as before.
    assert pages < 60 and described > MIDDLE_CANDIDATE_LIMIT * 5, (pages, described)
    for k, byte_budget, fitting in ((30, 10_000, 0), (0, 65_536, 0), (1, 65_536, 1),
                                    (96, 25_000, 1), (96, 65_536, 3)):
        result, read = _loads(store, k, byte_budget)
        rendered = [row["rowid"] for row in result["middle"]]
        assert read == rendered == ([] if cut else ids[:fitting]), (k, byte_budget)
        assert (result["status"], result["reason"], result["middle_incomplete"]) == (
            ("PARTIAL", "TIED_ROWS_LIMIT", "TIED_ROWS_LIMIT") if cut else ("COMPLETE", "", ""))


def test_a_cut_tied_run_does_not_matter_behind_enough_newer_rows(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(1000):
            _insert(db, f"k{i}", created=5, value={"text": "x" * 5_000, "n": i})
        for i in range(MIDDLE_CANDIDATE_LIMIT):
            _insert(db, f"n{i}", created=6 + i, scope='{"fleet":"fleet"}')
    (rows, incomplete), _, _ = _cost(store, _recent(store))
    with closing(sqlite3.connect(store.path)) as db:
        assert [row["rowid"] for row in rows] == _legacy_recent(db, READ)
    assert incomplete == "" and _ranked(store)["status"] == "COMPLETE"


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


# ── bounds that do not depend on what the store holds (review of PR #1492) ──


def _ranked(store, k=30, byte_budget=16000):
    """A response with time to spare: these tests are about content."""
    return store.retrieve_ranked(READ, "", "bot", k, byte_budget,
                                 deadline=store._budget_clock().clock() + 60)


def _active(expires_at):
    """A procedure served until ``expires_at``."""
    value = _expired()
    value["lifecycle"]["procedure"]["expires_at"] = expires_at
    return value


def _cost(store, read):
    """(result, VM steps in hundreds, 4 KiB pages) of a read on a new connection."""
    steps = [0]

    def tick():
        steps[0] += 1

    with closing(sqlite3.connect(store.path)) as db:
        db.set_progress_handler(tick, 100)
        result, pages = _pages(lambda: read(db))
    return result, steps[0], pages


def _recent(store, scope=READ):
    return lambda db: store._recent_rows(db, memory_hybrid._applicable_scopes(scope))


def _cohort(tmp_path, name, count):
    """100 ordinary rows plus ``count`` rows of one adverse kind."""
    store = HybridMemoryStorage(str(tmp_path / f"{name}{count}.db"), embedder=None)
    now = memory_hybrid.time.time()
    with sqlite3.connect(store.path) as db:
        for i in range(100):
            _insert(db, f"live{i}", created=i)
        # Recent and old rows that still are served, next to the expired ones.
        for i in range(5):
            _insert(db, f"valid{i}", layer="procedural", value=_active(now + 3600 + i),
                    created=[2.5, 50, 99.5, 10**6, 10**7][i])
        for i in range(count):
            if name == "expired":
                _insert(db, f"x{i}", layer="procedural", value=_active(now - 1 - i), created=1000 + i)
            elif name == "never served":
                _insert(db, f"x{i}", layer="procedural", created=1000 + i,
                        value={"lifecycle": {"status": "proposed"}})
            elif name == "tied":
                _insert(db, f"x{i}", created=1000)
            elif name == "tied expiring":
                _insert(db, f"x{i}", layer="procedural", value=_active(now - 1), created=1000)
            elif name == "foreign":
                _insert(db, f"x{i}", scope='{"project":"other"}', created=1000 + i)
    return store


@pytest.mark.parametrize("name", ["expired", "never served", "tied", "tied expiring", "foreign"])
def test_recent_read_is_bounded_for_growing_cohorts(tmp_path, name):
    costs = []
    for count in (1_000, 8_000):
        store = _cohort(tmp_path, name, count)
        (rows, incomplete), steps, pages = _cost(store, _recent(store))
        with closing(sqlite3.connect(store.path)) as db:
            expected = _legacy_recent(db, READ)
            if name == "tied":
                # The run is over the walk limit: only the rows newer than it
                # and those of other walks are known, and the result says so.
                assert incomplete == "TIED_ROWS_LIMIT"
                assert [row["key"] for row in rows] == [
                    "valid4", "valid3", "valid2", "valid1", "valid0"]
                assert [row["rowid"] for row in rows[:2]] == expected[:2]
            else:
                assert [row["rowid"] for row in rows] == expected
                assert len(rows) == MIDDLE_CANDIDATE_LIMIT and incomplete == ""
        with closing(sqlite3.connect(store.path)) as db:
            kinds = dict(db.execute("SELECT " + memory_hybrid._CANDIDATE_CLASS +
                                    ",count(*) FROM adr001_memory GROUP BY 1"))
        # The cohort is of the eligibility class it is meant to test.
        assert kinds[{"expired": 1, "tied expiring": 1, "never served": 2}.get(name, 0)] >= count
        costs.append((steps, pages))
    (few_steps, few_pages), (steps, pages) = costs
    # Eight times the rows: the same work, up to deeper b-trees.
    assert steps <= few_steps * 1.1 + 2 and pages <= few_pages * 1.1 + 40, costs
    # Negative control: the old query grows with the cohort.
    _, unbounded, _ = _cost(store, lambda db: _legacy_recent(db, READ))
    assert name == "foreign" or unbounded > steps, (unbounded, steps)


def test_recent_read_at_the_limits_and_expiry_boundaries(tmp_path, monkeypatch):
    """Tied runs around both limits, NULL timestamps, and expiry equal to the clock."""
    now = 2_000_000_000.0
    monkeypatch.setattr(memory_hybrid.time, "time", lambda: now)
    limit, walk = MIDDLE_CANDIDATE_LIMIT, memory_hybrid.CANDIDATE_WALK_LIMIT
    for case, (newer, tied) in enumerate([
            (0, limit), (0, limit + 1), (1, limit), (limit - 1, 5), (limit, 5), (3, walk - 3),
            (3, walk - 2), (0, walk), (limit - 1, walk), (0, walk + 1), (limit - 1, walk + 5),
            (limit, walk + 5), (0, 0)]):
        store = HybridMemoryStorage(str(tmp_path / f"b{case}.db"), embedder=None)
        expected = []
        with sqlite3.connect(store.path) as db:
            def add(key, created, **more):
                expected.append((created is not None, created or 0, _insert(db, key, created=created, **more)))
            for i in range(tied):
                add(f"t{i}", 10)
            for i in range(newer):
                add(f"n{i}", 11 + i)
            for i in range(30):
                add(f"null{i}", None)
            for name, until, served in (("before", now - .5, False), ("at", now, False),
                                        ("after", now + .5, True)):
                rowid = _insert(db, name, layer="procedural", value=_active(until), created=10)
                if served:
                    expected.append((True, 10, rowid))
        (rows, incomplete), _, _ = _cost(store, _recent(store))
        cut = tied > walk and newer < limit
        if cut:
            # Neither the run nor older rows of that walk; the expiring row stays.
            expected = [row for row in expected if row[1] > 10] + expected[-1:]
        assert [row["rowid"] for row in rows] == [
            rowid for _, _, rowid in sorted(expected, reverse=True)[:limit]], (newer, tied)
        assert incomplete == ("TIED_ROWS_LIMIT" if cut else ""), (newer, tied)


def test_too_many_expiring_rows_are_reported_not_hidden(tmp_path):
    now = memory_hybrid.time.time()
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        _insert(db, "old", created=0)
        for i in range(500):
            _insert(db, f"valid{i}", layer="procedural", value=_active(now + 3600), created=1)
        for i in range(500):
            _insert(db, f"x{i}", layer="procedural", value=_expired(), created=2)
    result = _ranked(store)
    assert (result["status"], result["reason"], result["middle_incomplete"]) == (
        "PARTIAL", "EXPIRING_ROWS_LIMIT", "EXPIRING_ROWS_LIMIT")
    # Not a fallback: what is returned is proven, and says when.
    assert result["mode"] == "lexical_only" and result["as_of"]
    assert [row["key"] for row in result["middle"]] == ["old"]
    # The cut does not matter once enough newer rows are known.
    with sqlite3.connect(store.path) as db:
        for i in range(MIDDLE_CANDIDATE_LIMIT):
            _insert(db, f"new{i}", created=3 + i)
    result = _ranked(store)
    assert (result["status"], result["reason"], result["middle_incomplete"]) == ("COMPLETE", "", "")


def test_standing_read_never_visits_foreign_scopes(tmp_path):
    costs = []
    for count in (0, 1_000, 8_000):
        store = HybridMemoryStorage(str(tmp_path / f"s{count}.db"), embedder=None)
        with sqlite3.connect(store.path) as db:
            def standing(key, verb, scope):
                _insert(db, key, layer="decision", scope=scope,
                        value={"kind": "standing_decision", "verb": verb, "subject": "s"})
            for i in range(3):
                standing(f"mine{i}", f"v{i}", '{"project":"alfred"}')
                standing(f"fleet{i}", f"v{i}", '{"fleet":"fleet"}')
            for i in range(count):
                standing(f"x{i}", f"a{i}", json.dumps({"project": f"other{i % 7}"}))
        steps = [0]
        connect = sqlite3.connect

        def counting(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 100)
            return db

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(memory_hybrid.sqlite3, "connect", counting)
            head, pages = _pages(lambda: store.render_head("alfred", "fleet"))
        with closing(sqlite3.connect(store.path)) as db:
            assert [r["rowid"] for r in head["records"] + head["standing_overflow"]] == (
                _legacy_standing(db, "alfred", "fleet"))
            _, unbounded, _ = _cost(store, lambda db: _legacy_standing(db, "alfred", "fleet"))
        costs.append((steps[0], pages, unbounded))
    assert costs[2][0] <= costs[0][0] + 2 and costs[2][1] <= costs[0][1] + 25, costs
    assert costs[2][2] > 100 * (costs[2][0] + 1), costs


def _loads(store, k=30, byte_budget=16000):
    """A response and the rowids whose payload was read for it."""
    read, original = [], HybridMemoryStorage._load_rows

    def spy(db, rowids):
        read.extend(rowids)
        return original(db, rowids)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "_load_rows", spy)
        return _ranked(store, k, byte_budget), read


def _same_size(i, size=3000):
    return {"text": f"{i:04d}" + "x" * size}


def test_same_size_decisions_are_not_read(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(95):
            _insert(db, f"d{i}", layer="decision", value=_same_size(i), created=i)
        episode = _insert(db, "episode", value=_same_size(8888), created=1000)
    result, read = _loads(store, k=1)
    assert [row["rowid"] for row in result["middle"]] == read == [episode]
    for byte_budget in (0, 100, 3_500, 7_000, 16_000, 65_536):
        result, read = _loads(store, k=96, byte_budget=byte_budget)
        assert [row["rowid"] for row in result["middle"]] == read, byte_budget
        assert len(read) == min(96, byte_budget // len(json.dumps(result["middle"][0])) if read else 0)


@pytest.mark.parametrize("size", [10, 3000])
def test_an_episode_repeating_a_decision_is_dropped(tmp_path, size):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        value = {**_same_size(1, size), "n": 1}
        decision = _insert(db, "decision", layer="decision", value=value, created=1)
        episode = _insert(db, "episode", value=dict(reversed(value.items())), created=9)
        # The same facts but another value: a permutation of the same digits.
        other = _insert(db, "other", value={"text": "1000" + "x" * size, "n": 1}, created=8)
    result, read = _loads(store)
    assert result["status"] == "COMPLETE"
    assert [row["rowid"] for row in result["middle"]] == [other, decision]
    # A short value settles in the index. A long one takes one read per side.
    assert sorted(read) == sorted([other, decision] + ([episode] if size > 200 else []))


def test_a_key_the_head_shows_is_not_read_again(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        other = _insert(db, "other", layer="decision", created=1, value=_same_size(1))
        _insert(db, "standing", layer="decision", created=98, scope='{"fleet":"fleet"}',
                value=_same_size(77))
        _insert(db, "standing", layer="decision", created=99, value={
            "kind": "standing_decision", "verb": "v", "subject": "s"})
    result, read = _loads(store)
    assert [row["key"] for row in result["head"]] == ["standing"], result
    assert [row["rowid"] for row in result["middle"]] == read == [other]


def test_payload_probes_are_limited_and_the_cut_is_reported(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    with sqlite3.connect(store.path) as db:
        for i in range(30):
            _insert(db, f"d{i}", layer="decision", value=_same_size(i), created=i)
            _insert(db, f"echo{i}", value=_same_size(i), created=100 + i)
        plain = _insert(db, "plain", value={"text": "plain"}, created=50)
    result, read = _loads(store)
    rendered = [row["rowid"] for row in result["middle"]]
    assert (result["status"], result["reason"]) == ("PARTIAL", "PAYLOAD_PROBE_LIMIT")
    assert rendered[0] == plain and not any(row["key"].startswith("echo") for row in result["middle"])
    assert len(set(read)) == len(read)
    assert len(set(read) - set(rendered)) <= memory_hybrid.PAYLOAD_PROBE_LIMIT
