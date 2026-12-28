"""render_head and the candidate path are bounded by a layer predicate (#1160).

The live memory DB holds ~80k checkpoint rows. Before #1160 the standing
decision query had no layer predicate and ran json_extract on every row in
scope (1.4-2.9 s warm against the 300 ms budget), so retrieve_ranked fell
back with "head exceeded retrieval budget" and alfred's decision_rule_gate
resolved no rule.

The cost checks count SQLite VM progress callbacks, not wall time, so they
are deterministic; the wall-time check is the 300 ms ADR-001 budget itself.
Each cost check is paired with a negative control that strips the bounding
predicate from the executed SQL and shows the same check then fails.
"""
import json
import sqlite3
import threading
import time
from contextlib import closing, contextmanager

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import CANDIDATE_LAYERS, LATENCY_BUDGET_SECONDS, HybridMemoryStorage
from agent_crew.memory_runtime import LAYERS, MemoryRecord, MemoryScope

CHECKPOINT_ROWS = 80_000
SCOPE = MemoryScope(project="alfred")
LAYER_INDEX = "USING INDEX sqlite_autoindex_adr001_memory_1 (layer=?)"
PRINCIPLE_INDEX = "USING INDEX idx_adr001_owner_principle (layer=?)"
#: #1485: standing decisions only, already in head order.
STANDING_INDEX = "USING INDEX idx_adr001_standing_scope (" + " AND ".join(["<expr>=?"] * 7) + ")"
#: #1485: one complete normalized scope, newest first; narrower than LAYER_INDEX.
CANDIDATE_SCOPE_INDEX = tuple(
    f"USING INDEX idx_adr001_candidate_{name} (" + " AND ".join(["<expr>=?"] * terms) + ")"
    for name, terms in (("facts", 8), ("order", 7)))
ROWID_LOOKUP = "USING INTEGER PRIMARY KEY (rowid=?)"
#: #716 rejoin: a family probe seeks one logical key inside one layer, which
#: is strictly narrower than LAYER_INDEX.
LAYER_KEY_RANGE = "USING INDEX sqlite_autoindex_adr001_memory_1 (layer=? AND key>? AND key<?)"
#: #716 rejoin: ``as_of.max_rowid_seen``. SQLite answers a bare max(rowid)
#: from the rightmost b-tree page (min/max optimization), so its plan names no
#: index yet reads O(log n) pages; the step bound below still covers it.
MAX_ROWID_SQL = "SELECT max(rowid) FROM adr001_memory"
#: Progress callbacks fire every PROGRESS_STEP VM instructions. Measured on
#: this fixture: the bounded head costs 0 callbacks and a bounded retrieve
#: 10-11; without the layer bounds the head costs ~2,000 and a retrieve ~10,000.
#: The counts are deterministic for a fixed fixture, unlike wall time.
PROGRESS_STEP = 1000
BOUNDED_STEPS = 50
#: #1485: replaying the old layer predicate in today's candidate SQL costs ~850,
#: because it tests cheap terms first; still far from what a bounded read may use.
UNBOUNDED_STEPS = 10 * BOUNDED_STEPS
# Cost checks must finish counting even under host load. Keep the production
# deadline handlers active, but give these reads ample time to finish; the
# separate wall-time check below still exercises the default latency budget.
STEP_COUNT_BUDGET_SECONDS = 600

STANDING = [{"kind": "standing_decision", "verb": f"verb-{i}", "subject": "deploy",
             "source_message_id": str(i), "text": f"standing rule {i}"} for i in range(6)]


def _put(store, layer, key, value, scope=SCOPE):
    store.put(MemoryRecord(layer, key, value, scope))


def _seed_signal_rows(store):
    for i, value in enumerate(STANDING):
        _put(store, "decision", f"standing:{i}", value)
    _put(store, "procedural", "owner_principle:review", {"text": "independent review signal"})
    _put(store, "procedural", "principle:by-kind", {"kind": "owner_principle", "text": "by kind"})
    _put(store, "procedural", "procedure:not-a-principle", {"text": "ordinary procedure signal"})
    _put(store, "episodic", "episode:a", {"text": "signal episode"})
    _put(store, "failure_pattern", "failure:a", {"text": "signal failure"})
    _put(store, "authoritative", "owner:a", {"text": "signal authority"})


@pytest.fixture(scope="module")
def big_store(tmp_path_factory):
    """80k checkpoint rows with large JSON values, plus a few head rows."""
    path = str(tmp_path_factory.mktemp("m1160") / "memory.db")
    store = HybridMemoryStorage(path)
    payload = "checkpoint signal rule decision " + "x" * 1000
    scope = json.dumps({"project": "alfred", "task_id": "t"})
    with sqlite3.connect(path) as db:
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES(?,?,?,?,?,?)",
            (("checkpoint", f"cp:{i}", json.dumps({"kind": "checkpoint", "n": i, "text": payload}),
              scope, 1, float(i)) for i in range(CHECKPOINT_ROWS)))
    _seed_signal_rows(store)
    return store


class _Proxy:
    """sqlite3.Connection stand-in that can rewrite SQL and records it."""

    def __init__(self, db, rewrite, seen, tick=None):
        self._db, self._rewrite, self._seen, self._tick = db, rewrite, seen, tick

    def set_progress_handler(self, handler, n):
        """#716: reads install a deadline handler on their own connection.

        SQLite keeps one handler per connection, so installing it directly
        would replace the step counter and every count below would read 0.
        Chain both at PROGRESS_STEP instead (the code asks for the same
        1000-instruction step): the count stays exact and the code's
        deadline/cancel handler still runs.
        """
        if handler is None or self._tick is None:
            return self._db.set_progress_handler(handler, n)
        tick = self._tick
        return self._db.set_progress_handler(lambda: tick() or handler(), PROGRESS_STEP)

    def execute(self, sql, params=()):
        sql, params = self._rewrite(sql, params)
        self._seen.append((sql, params))
        return self._db.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._db, name)


@contextmanager
def _instrumented(monkeypatch, rewrite=lambda sql, params: (sql, params)):
    """Count VM progress steps and record SQL across every connection opened."""
    real = sqlite3.connect
    state = {"steps": 0, "seen": []}

    def tick():
        state["steps"] += 1
        return 0

    def connect(*args, **kwargs):
        db = real(*args, **kwargs)
        db.set_progress_handler(tick, PROGRESS_STEP)
        return _Proxy(db, rewrite, state["seen"], tick)

    monkeypatch.setattr(memory_hybrid.sqlite3, "connect", connect)
    try:
        yield state
    finally:
        monkeypatch.setattr(memory_hybrid.sqlite3, "connect", real)


def _strip_standing_layer(sql, params):
    """The standing read before #1160: any layer, scope checked row by row."""
    if "'$.verb'" not in sql:
        return sql, params
    # The parameters are one complete scope per applicable scope.
    clause, params = memory_hybrid._scope_sql(
        MemoryScope(project=max(params[0::7]), fleet=max(params[1::7])))
    return ("SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created,m.incarnation "
            f"FROM adr001_memory m WHERE {clause} AND {memory_hybrid._effective_sql()} "
            "AND json_extract(m.value,'$.kind')='standing_decision' "
            "ORDER BY json_extract(m.value,'$.verb'),json_extract(m.value,'$.subject'),"
            "json_extract(m.value,'$.source_message_id')"), params


CANDIDATE_IN = "m.layer IN ('authoritative','decision','episodic','failure_pattern','procedural')"


def _pre_1160(sql, params):
    """Replay the pre-#1160 SQL for the whole head/candidate path."""
    sql, params = _strip_standing_layer(sql, params)
    sql = sql.replace("+COALESCE(", "COALESCE(").replace(CANDIDATE_IN, "m.layer!='checkpoint'")
    params = [p[1:-len(') NOT layer:"checkpoint"')]
              if isinstance(p, str) and p.endswith(') NOT layer:"checkpoint"') else p
              for p in params]
    return sql, params


def _plans(path, seen):
    """EXPLAIN QUERY PLAN of every recorded read of adr001_memory."""
    plans = []
    with sqlite3.connect(path) as db:
        for sql, params in seen:
            if sql.lstrip().upper().startswith("SELECT") and "adr001_memory" in sql:
                detail = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)]
                plans.append((sql, detail))
    return plans


def _standing_plan(path, seen):
    """The whole plan of the standing read, sorter steps included."""
    [plan] = [detail for sql, detail in _plans(path, seen) if "standing_decision" in sql]
    return plan


def _memory_access(detail):
    return [line for line in detail if line.startswith(("SEARCH m ", "SCAN m", "SEARCH adr001_memory",
                                                        "SCAN adr001_memory"))]


# ── F1: a large non-decision row set must not slow the head ────────────────


def _timed(fn):
    started = time.perf_counter()
    fn()
    return time.perf_counter() - started


def test_render_head_is_under_budget_and_layer_indexed_on_80k_checkpoints(big_store, monkeypatch):
    big_store.render_head("alfred")  # warm the page cache, as the live store is
    best = min(_timed(lambda: big_store.render_head("alfred")) for _ in range(3))
    assert best < LATENCY_BUDGET_SECONDS, f"render_head took {best * 1000:.0f} ms"
    # Wall time alone does not prove the bound on a fast host: the plan and
    # the VM step count do, and both fail without the layer predicate.
    with _instrumented(monkeypatch) as state:
        big_store.render_head("alfred", deadline=time.monotonic() + STEP_COUNT_BUDGET_SECONDS)
    plans = _plans(big_store.path, state["seen"])
    assert len(plans) == 2
    for sql, detail in plans:
        index = PRINCIPLE_INDEX if "owner_principle" in sql else STANDING_INDEX
        assert _memory_access(detail) == ["SEARCH m " + index], (sql, detail)
    # One SEARCH: no scan and no temp b-tree.
    assert _standing_plan(big_store.path, state["seen"]) == ["SEARCH m " + STANDING_INDEX]
    assert state["steps"] < BOUNDED_STEPS, state["steps"]


def test_negative_control_head_without_layer_predicate_scans_checkpoints(big_store, monkeypatch):
    """The two checks above fail once the standing query loses its layer."""
    with _instrumented(monkeypatch, _strip_standing_layer) as state:
        big_store.render_head("alfred", deadline=time.monotonic() + STEP_COUNT_BUDGET_SECONDS)
    standing = [detail for sql, detail in _plans(big_store.path, state["seen"])
                if "standing_decision" in sql]
    assert standing and "SEARCH m " + STANDING_INDEX not in _memory_access(standing[0])
    assert state["steps"] > UNBOUNDED_STEPS, state["steps"]


def test_negative_control_old_standing_plan_fails_the_plan_check(tmp_path, monkeypatch):
    """#1485: without its index the read sorts what a wider index gives it."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    _seed_signal_rows(store)
    with _instrumented(monkeypatch) as state:
        expected = store.render_head("alfred")
    assert _standing_plan(store.path, state["seen"]) == ["SEARCH m " + STANDING_INDEX]
    with sqlite3.connect(store.path) as db:
        db.execute("DROP INDEX idx_adr001_standing_scope")
    with _instrumented(monkeypatch) as state:
        assert store.render_head("alfred") == expected
    old = _standing_plan(store.path, state["seen"])
    assert old[0] != "SEARCH m " + STANDING_INDEX and old[1:] == ["USE TEMP B-TREE FOR ORDER BY"]


# ── F3: every head / candidate read of adr001_memory is bounded ────────────


class _Embedder:
    model_id = "test-model"

    def __call__(self, text):
        return [1.0, 0.5]


@pytest.mark.parametrize("query", ["signal rule", "decision pattern signal", ""])
def test_retrieve_ranked_reads_are_layer_or_rowid_bounded(big_store, monkeypatch, query):
    store = HybridMemoryStorage.__new__(HybridMemoryStorage)
    store.__dict__.update(big_store.__dict__)
    store.embedder, store.model_id = _Embedder(), _Embedder.model_id
    with _instrumented(monkeypatch) as state:
        result = store.retrieve_ranked(
            SCOPE, query, "implementer", 20, 20000,
            deadline=time.monotonic() + STEP_COUNT_BUDGET_SECONDS)
    assert result["mode"] != "fallback"
    plans = _plans(big_store.path, state["seen"])
    assert plans
    for sql, detail in plans:
        access = _memory_access(detail)
        if sql == MAX_ROWID_SQL:
            assert access == ["SEARCH adr001_memory"], (sql, detail)
            continue
        assert access and all(line.endswith((LAYER_INDEX, PRINCIPLE_INDEX, STANDING_INDEX, LAYER_KEY_RANGE, ROWID_LOOKUP,
                                                 *CANDIDATE_SCOPE_INDEX))
                              for line in access), (sql, detail)
    # FTS reads are not in the plans above; the step count bounds them too.
    # Unbounded, the FTS walk alone visits every checkpoint posting.
    assert state["steps"] < BOUNDED_STEPS, state["steps"]


def test_negative_control_pre_1160_retrieve_walks_checkpoints(big_store, monkeypatch):
    """The same step check fails on the pre-#1160 queries."""
    monkeypatch.setattr(memory_hybrid, "_layer_first_fts_safe", lambda *args: False)
    with _instrumented(monkeypatch, _pre_1160) as state:
        big_store.retrieve_ranked(
            SCOPE, "signal rule", "implementer", 20, 20000,
            deadline=time.monotonic() + STEP_COUNT_BUDGET_SECONDS)
    assert not any(CANDIDATE_IN in sql or "NOT layer:" in str(params)
                   for sql, params in state["seen"])
    assert state["steps"] > UNBOUNDED_STEPS, state["steps"]


def test_candidate_layer_literal_matches_layers(big_store, monkeypatch):
    assert set(CANDIDATE_LAYERS) == LAYERS - {"checkpoint"}
    literal = "m.layer IN (" + ",".join(f"'{layer}'" for layer in CANDIDATE_LAYERS) + ")"
    with _instrumented(monkeypatch) as state:
        with closing(memory_hybrid.sqlite3.connect(big_store.path)) as db:
            rows = big_store._candidates(db, SCOPE, "")
    assert any(literal in sql for sql, _ in state["seen"])
    assert {row["layer"] for row in rows} == set(CANDIDATE_LAYERS)


# ── F4: same head as before; F2: the layer contract ────────────────────────




def test_head_parity_with_pre_1160_queries(tmp_path, monkeypatch):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    _seed_signal_rows(store)
    fleet = MemoryScope(project="", fleet="fleet")
    _put(store, "procedural", "owner_principle:fleet", {"text": "fleet rule"}, fleet)
    _put(store, "decision", "standing:fleet", {**STANDING[0], "verb": "aaa"}, fleet)
    _put(store, "decision", "standing:other-project", STANDING[1], MemoryScope(project="other"))
    _put(store, "checkpoint", "cp:1", {"kind": "checkpoint", "text": "noise"})
    _put(store, "decision", "decision:not-standing", {"kind": "plain", "text": "x"})

    head = store.render_head("alfred", "fleet")
    with _instrumented(monkeypatch, _pre_1160):
        legacy = store.render_head("alfred", "fleet")
    assert head == legacy
    keys = [row["key"] for row in head["records"] + head["standing_overflow"]]
    assert keys == ["owner_principle:fleet", "owner_principle:review", "principle:by-kind",
                    "standing:fleet", *[f"standing:{i}" for i in range(6)]]


@pytest.mark.parametrize("layer", sorted(LAYERS - {"decision"}))
def test_standing_decision_outside_decision_layer_is_not_in_head(tmp_path, layer):
    """Contract: render_head serves standing decisions from layer='decision' only.

    alfred owner_channel.write_standing_decision, the only writer, uses that
    layer. A row written elsewhere is not a standing decision to the head.
    """
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    _put(store, "decision", "standing:served", STANDING[0])
    _put(store, layer, "standing:elsewhere", STANDING[1])
    head = store.render_head("alfred")
    keys = [row["key"] for row in head["records"] + head["standing_overflow"]]
    assert keys == ["standing:served"]


# #1485: a layer-only seek still reads every procedural payload.
def test_principle_index_on_already_migrated_store(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = HybridMemoryStorage(path, embedder=None)
    _seed_signal_rows(store)
    store.close()
    with sqlite3.connect(path) as db:
        db.execute("DROP INDEX IF EXISTS idx_adr001_owner_principle")
        db.execute("DROP INDEX IF EXISTS idx_adr001_standing_scope")
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
            "VALUES('procedural',?,'{}',?,1,?)",
            # Distinct times: a longer run of one time is a PARTIAL answer (#1485).
            ((f"other:{i}", '{"project":"alfred"}', i / 1000) for i in range(1000)))
        before = db.execute("SELECT rowid,* FROM adr001_memory ORDER BY rowid").fetchall()
    monkeypatch.setattr(memory_hybrid, "ensure_index_schema", lambda db: pytest.fail("backfill"))
    store = HybridMemoryStorage(path, embedder=None)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT rowid,* FROM adr001_memory ORDER BY rowid").fetchall() == before
    with _instrumented(monkeypatch) as state:
        head = store.render_head("alfred")
    plans = _plans(path, state["seen"])
    assert [_memory_access(detail) for _, detail in plans] == [
        ["SEARCH m " + PRINCIPLE_INDEX], ["SEARCH m " + STANDING_INDEX]]
    assert state["steps"] < 5
    assert [r["key"] for r in head["records"][:2]] == ["owner_principle:review", "principle:by-kind"]
    result = store.retrieve_ranked(SCOPE, "signal", "bot", 30, 16000)
    assert result["mode"] == "lexical_only" and result["status"] == "COMPLETE"
    assert result["head"] == head["records"] and result["middle"]


def test_principle_membership_and_effectiveness(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    kind = {"kind": "owner_principle"}
    for key, value in [
        ("by-kind", kind), ("owner_principle:prefix", {}), ("owner_principle:both", kind),
        ("plain", {}), ("ownerXprinciple:unrelated", {}), ("invalid", kind),
        ("owner_principle:retired", {}),
    ]:
        _put(store, "procedural", key, value)
    _put(store, "procedural", "foreign", kind, MemoryScope(project="other"))
    _put(store, "decision", "owner_principle:elsewhere", kind)
    expired = {"lifecycle": {"status": "active", "adoption_receipt": {},
                             "procedure": {"state": "active", "expires_at": 1, "procedure_id": "x",
                                           "version": 1, "title": "old", "rule": "expired"}}}
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                   "VALUES('procedural','owner_principle:expired',?,?,1,1)",
                   (json.dumps(expired), '{"project":"alfred"}'))
        db.execute("UPDATE adr001_memory SET invalidated_at=1 WHERE key='invalid'")
        db.execute("UPDATE adr001_memory SET superseded_by='new' WHERE key='owner_principle:retired'")
    assert [r["key"] for r in store.render_head("alfred")["records"]] == [
        "by-kind", "owner_principle:both", "owner_principle:prefix"]


@pytest.mark.parametrize("stop", ["cancel", "spent", "principles", "standing"])
def test_head_budget_stops_before_publishing_partial_rows(tmp_path, monkeypatch, stop):
    now = [0.0]
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None, clock=lambda: now[0])
    _seed_signal_rows(store)
    cancel = threading.Event()
    state = {}

    def interrupt(sql, params):
        if "owner_principle" in sql and stop == "principles":
            now[0] += .160  # More than half the budget, less than the whole.
        if "standing_decision" in sql:
            if stop == "cancel":
                cancel.set()
            if stop == "standing":
                now[0] += .160
        return sql, params

    with _instrumented(monkeypatch, interrupt) as trace:
        result = store.retrieve_ranked(SCOPE, "signal", "bot", 30, 16000, fallback_marker=cancel,
                                       deadline=0 if stop == "spent" else None, response_state=state)
    assert result["mode"] == "fallback" and result["status"] == "PARTIAL"
    assert result["head_verification"] == "unverified"
    assert result["head"] == result["middle"] == []
    assert "head_snapshot" not in state
    if stop == "spent":
        assert not trace["seen"]
    if stop == "principles":
        assert not any("standing_decision" in sql for sql, _ in trace["seen"])


def test_progress_interrupt_discards_principles(tmp_path, monkeypatch):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    _put(store, "procedural", "owner_principle:one", {})
    with sqlite3.connect(store.path) as db:
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
            "VALUES('decision',?,'{\"kind\":\"standing_decision\"}',?,1,1)",
            ((f"decision:{i}", '{"project":"alfred"}') for i in range(100)))
    cancel = threading.Event()

    def interrupt(sql, params):
        if "standing_decision" in sql:
            cancel.set()
        return sql, params

    with _instrumented(monkeypatch, interrupt) as trace:
        head = store.render_head("alfred", cancel=cancel)
    assert trace["steps"] > 0
    assert head["mode"] == "fallback" and head["reason"] == "cancelled"
    assert head["records"] == head["standing_overflow"] == []


@pytest.mark.parametrize("stop", ["cancel", "spent"])
def test_render_head_checks_even_below_progress_interval(tmp_path, stop):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    _put(store, "procedural", "owner_principle:one", {})
    cancel = threading.Event()
    if stop == "cancel":
        cancel.set()
    head = store.render_head("alfred", cancel=cancel, deadline=0 if stop == "spent" else None)
    assert head["mode"] == "fallback" and head["status"] == "PARTIAL"
    assert head["records"] == head["standing_overflow"] == []
