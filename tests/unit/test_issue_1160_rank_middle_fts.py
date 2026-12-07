"""_rank_middle scores candidates with one layer-bound MATCH, no rowid bound (#1160).

PR #1161 bounded the bm25 query to the candidate rowids
(``rowid IN (SELECT value FROM json_each(?))``). With a rowid IN or '='
constraint SQLite calls FTS5 xFilter once per rowid, and each new cursor makes
bm25 re-walk every phrase doclist for its statistics. On the live DB the query
terms sit in tens of thousands of checkpoint rows, so that one query took 3.6-6 s
and retrieve_ranked fell back. #1161's fixture missed it: its checkpoint rows
had no query terms in play for the rank step, and VM progress counts do not see
FTS5's C work. Here the checkpoint bodies contain the query terms, and cost is
wall time.
"""
import json
import random
import re
import sqlite3
import threading
import time
from contextlib import closing

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import LATENCY_BUDGET_SECONDS, RRF_K, HybridMemoryStorage
from agent_crew.memory_runtime import MemoryRecord, MemoryScope

CHECKPOINT_ROWS = 80_000
SCOPE = MemoryScope(project="alfred", fleet="fleet")
QUERY = "owner directive approval"
RANK_BOUND_SECONDS = 0.100
#: The #1161 (9b179cd) rank query, kept verbatim as the negative control.
ROWID_BOUND_SQL = ("SELECT rowid,bm25(adr001_fts,0.2,10,1) FROM adr001_fts "
                   "WHERE adr001_fts MATCH ? AND rowid IN (SELECT value FROM json_each(?)) "
                   "ORDER BY 2")
#: The pre-#1161 rank query: every hit, filtered to the candidates in Python.
LEGACY_SQL = ("SELECT rowid,bm25(adr001_fts,0.2,10,1) FROM adr001_fts "
              "WHERE adr001_fts MATCH ? ORDER BY 2")
WORDS = [f"w{i}" for i in range(2000)]


def _text(rnd, words, extra):
    return " ".join(rnd.choice(WORDS) for _ in range(words)) + " " + extra


def _seed_signal_rows(store, rnd, n=30):
    """Decision, procedural, episodic (and two more layers) rows, some matching."""
    terms = QUERY.split()
    for li, layer in enumerate(("decision", "procedural", "episodic", "authoritative",
                                "failure_pattern")):
        for i in range(n):
            hit = (" ".join(terms[: 1 + i % 3]) + " ") * (1 + i % 4) if i % 5 else ""
            store.put(MemoryRecord(layer, f"{layer}:{i}",
                                   {"text": _text(rnd, 5 + li * n + i, hit)}, SCOPE))


@pytest.fixture(scope="module")
def big_store(tmp_path_factory):
    """80k checkpoint rows whose bodies contain every query term."""
    path = str(tmp_path_factory.mktemp("m1160b") / "memory.db")
    store = HybridMemoryStorage(path)
    rnd = random.Random(1160)
    scope = json.dumps({"project": "alfred", "task_id": "t"})
    with sqlite3.connect(path) as db:
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES(?,?,?,?,?,?)",
            (("checkpoint", f"cp:{i}",
              json.dumps({"kind": "checkpoint", "text": _text(rnd, 40, (QUERY + " ") * (1 + i % 3))}),
              scope, 1, float(i)) for i in range(CHECKPOINT_ROWS)))
    _seed_signal_rows(store, rnd)
    return store


def _reader(store):
    """A read-only retrieval object, as alfred decision_rule_gate builds it."""
    reader = HybridMemoryStorage.__new__(HybridMemoryStorage)
    reader.path = store.path
    reader.embedder = None
    reader.model_id = ""
    reader.fallback_count = 0
    reader._fallback_lock = threading.Lock()
    return reader


def _candidates(store, query=QUERY):
    with closing(sqlite3.connect(store.path)) as db:
        return store._candidates(db, SCOPE, query)


def _expression(query):
    return " OR ".join('"' + term + '"' for term in re.findall(r"[\w]+", query))


def _best(fn, runs=3) -> float:
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - started)
    return min(timings)


# ── (a) F1/F2: under budget on checkpoint rows that contain the query terms ──


def test_checkpoint_bodies_contain_the_query_terms(big_store):
    """F2: the fixture must put the query terms in the large row set."""
    with closing(sqlite3.connect(big_store.path)) as db:
        hits = db.execute("SELECT count(*) FROM adr001_fts WHERE adr001_fts MATCH ?",
                          ('layer:"checkpoint" AND "owner" AND "directive" AND "approval"',)
                          ).fetchone()[0]
    assert hits == CHECKPOINT_ROWS


def test_rank_middle_is_under_100ms(big_store):
    candidates = _candidates(big_store)
    assert len(candidates) == memory_hybrid.MIDDLE_CANDIDATE_LIMIT
    best = _best(lambda: big_store._rank_middle(list(candidates), QUERY))
    assert best < RANK_BOUND_SECONDS, f"_rank_middle took {best * 1000:.0f} ms"


def test_retrieve_ranked_is_not_fallback_within_the_300ms_budget(big_store):
    reader = _reader(big_store)
    reader.retrieve_ranked(SCOPE, QUERY, "coordinator", 96, 65536)  # warm the page cache
    results = []
    for _ in range(3):
        # A marker disables the #1032 retry: one attempt at the real 300 ms.
        results.append(reader.retrieve_ranked(SCOPE, QUERY, "coordinator", 96, 65536,
                                              fallback_marker=threading.Event()))
        if results[-1]["mode"] != "fallback":
            break
    result = results[-1]
    assert result["mode"] != "fallback", [r["latency_ms"] for r in results]
    assert result["latency_ms"] < LATENCY_BUDGET_SECONDS * 1000
    assert result["middle"]


# ── (b) negative control: the 9b179cd rowid-bound query on the same rows ──


def test_negative_control_rowid_bound_bm25_exceeds_the_bound(big_store):
    ids = sorted(row["rowid"] for row in _candidates(big_store))

    def rowid_bound():
        with closing(sqlite3.connect(big_store.path)) as db:
            db.execute(ROWID_BOUND_SQL, (_expression(QUERY), json.dumps(ids))).fetchall()

    slow = _best(rowid_bound, runs=2)
    assert slow > RANK_BOUND_SECONDS, f"rowid-bound bm25 took only {slow * 1000:.0f} ms"
    fast = _best(lambda: big_store._rank_middle(_candidates(big_store), QUERY))
    assert slow > 3 * fast, (slow, fast)


# ── (c) F3: same order as the pre-#1161 ranking ──────────────────────────


def _legacy_scores(path, candidates, query):
    """Pre-#1161 bm25 scores of the candidates: every hit, filtered in Python."""
    ids = {row["rowid"] for row in candidates}
    with closing(sqlite3.connect(path)) as db:
        return {rowid: score for rowid, score in db.execute(LEGACY_SQL, (_expression(query),))
                if rowid in ids}


def _legacy_order(path, candidates, query):
    """Pre-#1161 _rank_middle with no embedder: bm25 rank, then lexical order.

    The pre-#1161 query left the order of equal scores to SQLite's sorter;
    rowid breaks those ties here, as _rank_middle now does explicitly.
    """
    scores = _legacy_scores(path, candidates, query)
    bm25 = {rowid: rank for rank, (_, rowid) in
            enumerate(sorted((score, rowid) for rowid, score in scores.items()), 1)}
    lexical = {row["rowid"]: rank for rank, row in enumerate(candidates, 1)}
    return [row["rowid"] for row in sorted(candidates, key=lambda row: (
        -(1 / (RRF_K + bm25[row["rowid"]]) if row["rowid"] in bm25 else 0),
        lexical[row["rowid"]]))]


@pytest.fixture(scope="module")
def parity_store(tmp_path_factory):
    store = HybridMemoryStorage(str(tmp_path_factory.mktemp("m1160p") / "memory.db"))
    rnd = random.Random(7)
    _seed_signal_rows(store, rnd)
    scope = json.dumps({"project": "alfred", "task_id": "t"})
    with sqlite3.connect(store.path) as db:
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES(?,?,?,?,?,?)",
            (("checkpoint", f"cp:{i}", json.dumps({"text": _text(rnd, 30, QUERY * (i % 2))}),
              scope, 1, float(i)) for i in range(300)))
    # Rows naming a layer token in their body, for the NOT-form path.
    for i in range(10):
        store.put(MemoryRecord("decision", f"layer-word:{i}",
                               {"text": _text(rnd, 200 + i, "decision episodic owner")}, SCOPE))
    return store


@pytest.mark.parametrize("query, layer_first", [
    (QUERY, True),
    ("owner w7 w11", True),
    # A term naming a layer token is not layer-first safe (#1111): NOT form.
    ("decision owner", False),
    ("episodic approval", False),
])
def test_rank_order_matches_pre_1161(parity_store, monkeypatch, query, layer_first):
    candidates = _candidates(parity_store, query)
    assert candidates
    expected = _legacy_order(parity_store.path, candidates, query)
    seen = []
    real = memory_hybrid.sqlite3.connect

    class _Proxy:
        def __init__(self, db):
            self._db = db

        def execute(self, sql, params=()):
            seen.append((sql, params))
            return self._db.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self._db, name)

    monkeypatch.setattr(memory_hybrid.sqlite3, "connect", lambda *a, **k: _Proxy(real(*a, **k)))
    ranked, _ = parity_store._rank_middle(list(candidates), query)
    monkeypatch.undo()
    assert [row["rowid"] for row in ranked] == expected
    (sql, (weight, expression)), = [(sql, params) for sql, params in seen if "bm25(" in sql]
    # Same per-row scores as the pre-#1161 query, not only the same order.
    with closing(sqlite3.connect(parity_store.path)) as db:
        ids = {row["rowid"] for row in candidates}
        scores = {rowid: score for rowid, score in db.execute(sql, (weight, expression))
                  if rowid in ids}
    legacy = _legacy_scores(parity_store.path, candidates, query)
    assert scores.keys() == legacy.keys() and len(scores) > 10
    assert scores == pytest.approx(legacy, rel=1e-12)
    if layer_first:
        assert weight == 0.0 and expression.startswith("layer:(")
    else:
        assert weight == 0.2 and expression.endswith(') NOT layer:"checkpoint"')


def test_rank_order_matches_pre_1161_on_80k_checkpoints(big_store):
    candidates = _candidates(big_store)
    ranked, _ = big_store._rank_middle(list(candidates), QUERY)
    assert [row["rowid"] for row in ranked] == _legacy_order(big_store.path, candidates, QUERY)


def test_checkpoint_candidate_keeps_its_score(parity_store):
    """A checkpoint candidate is not dropped by the layer bound (no layer filter)."""
    candidates = _candidates(parity_store)
    with closing(sqlite3.connect(parity_store.path)) as db:
        rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='cp:1'").fetchone()[0]
        payload = db.execute("SELECT rowid,layer,key,value,scope,version,created FROM "
                             "adr001_memory WHERE rowid=?", (rowid,)).fetchone()
    candidates.append(memory_hybrid._row_record(payload))
    ranked, _ = parity_store._rank_middle(list(candidates), QUERY)
    assert [row["rowid"] for row in ranked] == _legacy_order(parity_store.path, candidates, QUERY)


# ── (d) no adr001_fts query on this path pairs bm25 with a rowid bound ──


class _Embedder:
    model_id = "test-model"

    def __call__(self, text):
        return [1.0, 0.5]


ROWID_BOUND_TEXT = re.compile(r"\browid\s*(?:IN\s*\(|=\s*\?)", re.I)


def _fts_plan_lines(path, sql, params):
    with closing(sqlite3.connect(path)) as db:
        return [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)
                if "adr001_fts" in row[3]]


def _rowid_constrained(line):
    # FTS5 idxStr: 'M' is MATCH; '=', '<', '>' are rowid constraints.
    index = line.split("INDEX ", 1)[1].split(":", 1)[1] if "INDEX " in line else ""
    return any(op in index for op in "=<>")


@pytest.mark.parametrize("query", [QUERY, "decision owner"])
def test_no_bm25_query_has_a_rowid_constraint(parity_store, monkeypatch, query):
    store = HybridMemoryStorage.__new__(HybridMemoryStorage)
    store.__dict__.update(parity_store.__dict__)
    store.embedder, store.model_id = _Embedder(), _Embedder.model_id
    seen = []
    real = memory_hybrid.sqlite3.connect

    class _Proxy:
        def __init__(self, db):
            self._db = db

        def execute(self, sql, params=()):
            seen.append((sql, params))
            return self._db.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self._db, name)

    monkeypatch.setattr(memory_hybrid.sqlite3, "connect", lambda *a, **k: _Proxy(real(*a, **k)))
    result = store.retrieve_ranked(SCOPE, query, "coordinator", 20, 20000)
    monkeypatch.undo()
    assert result["mode"] != "fallback"
    scored = [(sql, params) for sql, params in seen if "bm25(adr001_fts" in sql]
    assert len(scored) == 2  # _candidates and _rank_middle
    for sql, params in scored:
        assert not ROWID_BOUND_TEXT.search(sql) and "json_each" not in sql, sql
        lines = _fts_plan_lines(parity_store.path, sql, params)
        assert lines and not any(_rowid_constrained(line) for line in lines), (sql, lines)
        # The FTS cursor is the outer loop: one xFilter, one bm25 statistics walk.
        with closing(sqlite3.connect(parity_store.path)) as db:
            first = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)][0]
        assert first.startswith("SCAN adr001_fts VIRTUAL TABLE"), (sql, first)


def test_negative_control_shape_check_flags_the_9b179cd_query(parity_store):
    params = (_expression(QUERY), json.dumps([1, 2]))
    assert ROWID_BOUND_TEXT.search(ROWID_BOUND_SQL)
    assert any(_rowid_constrained(line)
               for line in _fts_plan_lines(parity_store.path, ROWID_BOUND_SQL, params))
