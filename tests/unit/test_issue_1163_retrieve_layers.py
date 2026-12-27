"""#1163 — every memory ``retrieve()`` caller passes ``layers=``.

A caller that filters ``r.layer`` in Python after an unbounded
``retrieve(scope)`` makes SQLite scan every layer in scope (json_extract per
row, json.loads per match). On the 4.4 GB A2 copy that was 164-179 s for one
procedural row. ``retrieve(layers=)`` puts ``layer IN (...)`` in the WHERE, so
the (layer,key,scope) primary-key autoindex bounds the read.

F1 lifecycle reads are layer-bound on a large DB (plan + wall time).
F2 a mechanical guard keeps unbounded ``.retrieve(`` calls out of src/.
F3 passing ``layers=`` does not change any caller's result.
F4 the layer predicate is one the index can use (EXPLAIN QUERY PLAN).
"""
import ast
import contextlib
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import pytest

from agent_crew import memory_runtime as mr
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory import MemoryRequest
from agent_crew.memory_runtime import (
    MemoryRecord, MemoryScope, RuntimeMemoryProvider, SQLiteMemoryStorage,
    capture_owner_statement, dispatch_memory_block, reconstruct_context,
)

T0 = 1_800_000_000.0
PROJECT = "proj-a"
SCOPE = MemoryScope(project=PROJECT)
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, PROJECT, authenticated=True)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]
CHECKPOINT_ROWS = 80_000
BOUND_SECONDS = 1.0
SRC = Path(__file__).resolve().parents[2] / "src" / "agent_crew"


@pytest.fixture(autouse=True)
def writers(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    path.write_text(json.dumps({f"pl-{PROJECT}": {
        "project": PROJECT, "key_prefixes": [pl.KEY_PREFIX], "layers": [pl.LAYER]}}))
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))


def create(store, event, **kw):
    return pl.create_at_decision(
        store.writer(f"pl-{PROJECT}"), project=PROJECT, source_event_id=event,
        decision_ref=f"decision:{event}", source_ref=f"task:{event}",
        title=f"Check precondition {event}", rule=f"Verify precondition {event} before retrying",
        trigger={"outcome_signature": f"failed: {event}"}, evidence=TWO,
        required_action="verify the precondition", now=T0, **kw)


def promote(store, out):
    return pl.promote_candidate(store.writer(f"pl-{PROJECT}"), project=PROJECT,
                                candidate_id=out.candidate_id, approver=COORD, now=T0 + 10)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """80k large checkpoint rows sharing the procedural rows' scope."""
    path = str(tmp_path_factory.mktemp("big1163") / "memory.db")
    store = SQLiteMemoryStorage(path)
    scope = mr._canonical_scope_json(SCOPE)
    body = "checkpoint body " * 100
    with closing_db(path) as db:
        db.executemany(
            "INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
            "VALUES('checkpoint',?,?,?,?,?)",
            ((f"task:ck-{i}:checkpoint", json.dumps({"text": body, "summary": body, "i": i}),
              scope, 1, T0 + i) for i in range(CHECKPOINT_ROWS)))
        db.commit()
    return store


@contextlib.contextmanager
def closing_db(path):
    db = sqlite3.connect(path)
    try:
        yield db
    finally:
        db.close()


@contextlib.contextmanager
def traced(monkeypatch):
    """Capture every SQL statement (parameters expanded) the storage runs."""
    statements = []
    connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    with monkeypatch.context() as m:
        m.setattr(mr.sqlite3, "connect", tracing_connect)
        yield statements


def memory_plans(path, statements):
    selects = [s for s in statements
               if s.lstrip().upper().startswith("SELECT") and "FROM ADR001_MEMORY" in s.upper()]
    with closing_db(path) as db:
        return [(s, [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + s)]) for s in selects]


def assert_layer_bound(store, monkeypatch, call):
    with traced(monkeypatch) as statements:
        started = time.monotonic()
        result = call()
        elapsed = time.monotonic() - started
    plans = memory_plans(store.path, statements)
    assert plans, "the call read nothing from adr001_memory"
    for sql, plan in plans:
        assert not any(step.startswith("SCAN adr001_memory") for step in plan), (sql, plan)
        assert any("sqlite_autoindex_adr001_memory_1 (layer=?" in step for step in plan), (sql, plan)
    assert elapsed < BOUND_SECONDS, f"{elapsed:.2f}s"
    return result


# -- F1 / F4: lifecycle reads on 80k checkpoint rows ---------------------------

def test_active_rows_is_layer_bound(big, monkeypatch):
    promote(big, create(big, "evt-active"))
    rows = assert_layer_bound(big, monkeypatch,
                              lambda: pl.active_rows(big, project=PROJECT))
    assert pl.candidate_key(pl.candidate_id_for(PROJECT, "evt-active")) in {r.key for r in rows}


def test_pending_and_due_are_layer_bound(big, monkeypatch):
    out = create(big, "evt-pending")
    pending = assert_layer_bound(big, monkeypatch, lambda: pl.pending_candidates(
        big, project=PROJECT, reviewer=COORD))
    assert out.candidate_id in {r.candidate_id for r in pending}
    assert_layer_bound(big, monkeypatch, lambda: pl.due_candidates(
        big, project=PROJECT, reviewer=COORD, now=T0))
    row = assert_layer_bound(big, monkeypatch, lambda: pl.candidate(
        big, project=PROJECT, candidate_id=out.candidate_id, reviewer=COORD))
    assert row.key == out.key


def test_promote_candidate_is_layer_bound(big, monkeypatch):
    out = create(big, "evt-promote")
    promoted = assert_layer_bound(big, monkeypatch, lambda: promote(big, out))
    assert promoted.ok and promoted.to_status == pm.ACTIVE


def test_negative_control_unbounded_retrieve_scans(big, monkeypatch):
    """The pre-#1163 call shape on the same fixture: a full table scan."""
    with traced(monkeypatch) as statements:
        records = big.retrieve(MemoryScope(project=PROJECT, fleet=""),
                               include_inactive_procedures=True)
    assert len(records) >= CHECKPOINT_ROWS
    plans = memory_plans(big.path, statements)
    assert any(step.startswith("SCAN adr001_memory") for _, plan in plans for step in plan), plans


# -- F3: parity on a mixed-layer fixture ---------------------------------------

def _owner(store, mid, text, supersedes=None):
    return capture_owner_statement(
        store, project=PROJECT, target_project=PROJECT, text=text, source_ref="test",
        proof={"status": "VERIFIED", "chat_id": "42", "user_id": "42", "message_id": mid,
               "ts": "now", "text_sha256": hashlib.sha256(text.encode()).hexdigest()},
        supersedes=supersedes or [])


@pytest.fixture
def mixed(tmp_path):
    store = SQLiteMemoryStorage(str(tmp_path / "mixed.db"))
    promote(store, create(store, "evt-1"))
    create(store, "evt-2")
    first = _owner(store, "1", "Friday")
    _owner(store, "2", "Monday", supersedes=[first.key])
    for layer, key, scope in (
            ("checkpoint", "task:t:checkpoint", SCOPE),
            ("checkpoint", "t", SCOPE),
            ("episodic", "episode:t", SCOPE),
            ("decision", "task:t:decision", SCOPE),
            ("procedural", "proc:legacy", SCOPE),
            ("failure_pattern", "fp:local", SCOPE),
            ("failure_pattern", "fp:fleet", MemoryScope(fleet="f")),
            ("failure_pattern", "fp:other", MemoryScope(project="proj-b")),
            ("authoritative", "auth:t", SCOPE)):
        store.put(MemoryRecord(layer, key, {"text": f"{key} implementer t precondition"}, scope))
    return store


def _strip_layers(monkeypatch):
    """Run callers against the pre-#1163 retrieve: ``layers=`` ignored."""
    original = SQLiteMemoryStorage.retrieve

    def unbounded(self, scope, query="", exact_key="", *, layers=None, **kwargs):
        return original(self, scope, query, exact_key, **kwargs)

    monkeypatch.setattr(SQLiteMemoryStorage, "retrieve", unbounded)


class DuckStorage:
    """A non-SQLite MemoryStorage: RuntimeMemoryProvider's retrieve() branch."""
    def __init__(self, inner):
        self.inner = inner

    def retrieve(self, scope, query="", exact_key="", *, layers=None):
        return self.inner.retrieve(scope, query=query, exact_key=exact_key, layers=layers)


def _readers(store):
    request = MemoryRequest(project=PROJECT, task_id="t", retrieval_query="precondition")
    return {
        "active_rows": lambda: pl.active_rows(store, project=PROJECT),
        "pending": lambda: pl.pending_candidates(store, project=PROJECT, reviewer=COORD),
        "due": lambda: pl.due_candidates(store, project=PROJECT, reviewer=COORD, now=T0),
        "candidate": lambda: pl.candidate(
            store, project=PROJECT, candidate_id=pl.candidate_id_for(PROJECT, "evt-2"),
            reviewer=COORD),
        "provider": lambda: RuntimeMemoryProvider(DuckStorage(store)).retrieve(request),
        "provider_typed": lambda: RuntimeMemoryProvider(DuckStorage(store)).retrieve(
            MemoryRequest(project=PROJECT, task_id="t", memory_types=("procedural",))),
        "reconstruct": lambda: reconstruct_context(store, "implementer", "t", SCOPE),
        "dispatch_block": lambda: dispatch_memory_block(store, "implementer", "t", SCOPE),
    }


def test_parity_every_call_site(mixed, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_ADR001_MEMORY_ENABLED", "1")
    bounded = {name: read() for name, read in _readers(mixed).items()}
    _strip_layers(monkeypatch)
    unbounded = {name: read() for name, read in _readers(mixed).items()}
    assert bounded == unbounded
    # The fixture exercises every branch, so equality is not vacuous.
    assert bounded["active_rows"] and bounded["pending"] and bounded["candidate"]
    assert bounded["provider"].items and bounded["reconstruct"]["records"]
    assert "fp:" in bounded["dispatch_block"][0]


def test_owner_supersede_lookup_parity(mixed, monkeypatch):
    """capture_owner_statement's exact_key lookup: same accept/refuse either way."""
    mixed.put(MemoryRecord("checkpoint", "not-owner", {"text": "x"}, SCOPE))
    def outcomes():
        prior = mr.owner_statement_key(PROJECT, "telegram", "42", "2")
        result = []
        for mid, link in (("3", prior), ("4", "not-owner")):
            try:
                result.append(_owner(mixed, mid, f"text {mid}", supersedes=[link]).key)
            except ValueError as exc:
                result.append(str(exc))
        return result
    bounded = outcomes()
    assert bounded[1] == "superseded owner message is absent or outside target bot"
    with closing_db(mixed.path) as db:
        db.execute("DELETE FROM adr001_memory WHERE key LIKE '%:3'")
        db.commit()
    _strip_layers(monkeypatch)
    assert outcomes() == bounded


def test_owner_supersede_lookup_is_layer_bound(big, monkeypatch):
    first = _owner(big, "10", "Tuesday")
    record = assert_layer_bound(big, monkeypatch,
                                lambda: _owner(big, "11", "Wednesday", supersedes=[first.key]))
    assert record.layer == "authoritative"


# -- F2: mechanical guard ------------------------------------------------------

# (file, enclosing function, receiver) -> reason. These are not
# MemoryStorage.retrieve(scope, ...): they take a request/query object and
# have no layer dimension. The list only shrinks.
ALLOWLIST = {
    ("memory_runtime.py", "_retrieve_layers", "storage"):
        "legacy MemoryStorage adapters without layers= (Alfred owner batch); "
        "SQLiteMemoryStorage takes the layer-bound branch, callers filter layer",
    ("memory.py", "shadow_retrieve", "provider"):
        "MemoryProvider.retrieve(MemoryRequest); memory_types carries the layers",
    ("context_pack.py", "plan_pack", "p"):
        "RetrievalProvider.retrieve(RetrievalQuery); not a memory storage",
    ("k4_shadow_experiment.py", "ScopeIsolatedProvider.retrieve", "self._provider"):
        "MemoryProvider.retrieve(MemoryRequest) delegation",
    ("k4_shadow_experiment.py", "SupersededHardRejectProvider.retrieve", "self._provider"):
        "MemoryProvider.retrieve(MemoryRequest) delegation",
}


def _unbounded_retrieve_calls():
    found = set()
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        stack = []

        def visit(node):
            named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            if named:
                stack.append(node.name)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "retrieve"
                    and not any(k.arg == "layers" for k in node.keywords)):
                found.add((path.relative_to(SRC).as_posix(), ".".join(stack),
                           ast.unparse(node.func.value), node.lineno))
            for child in ast.iter_child_nodes(node):
                visit(child)
            if named:
                stack.pop()

        visit(tree)
    return found


def test_guard_no_unbounded_retrieve_in_src():
    calls = _unbounded_retrieve_calls()
    unlisted = sorted(f"{f}:{line} {fn} {recv}.retrieve(...)" for f, fn, recv, line in calls
                      if (f, fn, recv) not in ALLOWLIST)
    assert not unlisted, (
        "retrieve() without layers= — pass the layer set the caller filters on (#1163), "
        f"or allowlist it with a reason: {unlisted}")
    stale = set(ALLOWLIST) - {(f, fn, recv) for f, fn, recv, _ in calls}
    assert not stale, f"remove stale #1163 allowlist entries: {sorted(stale)}"


def test_guard_catches_the_old_shape(tmp_path, monkeypatch):
    bad = tmp_path / "agent_crew"
    bad.mkdir()
    (bad / "x.py").write_text(
        "def f(storage, scope):\n"
        "    return [r for r in storage.retrieve(scope) if r.layer == 'procedural']\n")
    monkeypatch.setitem(globals(), "SRC", bad)
    assert {(f, fn, recv) for f, fn, recv, _ in _unbounded_retrieve_calls()} == {
        ("x.py", "f", "storage")}


# -- review r0 P1: legacy MemoryStorage adapters without ``layers=`` -----------

class LegacyOwnerBatch:
    """The signature of Alfred's ExistingOwnerMemoryBatch.retrieve (9c2627f1):
    no ``layers`` keyword. Backed by a real SQLite store for its records."""
    def __init__(self, inner):
        self.inner = inner
        self.written = []

    def retrieve(self, scope, query="", exact_key=""):
        return self.inner.retrieve(scope, query=query, exact_key=exact_key)

    def put(self, record):
        self.written.append(record)
        self.inner.put(record)


class StagedCapture:
    """Alfred's _StagedCapture: forwards every keyword unchanged."""
    def __init__(self, storage):
        self.storage = storage

    def retrieve(self, *args, **kwargs):
        return self.storage.retrieve(*args, **kwargs)

    def put(self, record):
        self.storage.put(record)


def test_owner_correction_through_legacy_adapter(mixed):
    prior = mr.owner_statement_key(PROJECT, "telegram", "42", "2")
    legacy = LegacyOwnerBatch(mixed)
    record = _owner(StagedCapture(legacy), "5", "Thursday", supersedes=[prior])
    assert record.layer == "authoritative" and legacy.written == [record]
    with pytest.raises(ValueError, match="superseded owner message is absent"):
        _owner(StagedCapture(legacy), "6", "Saturday", supersedes=["not-owner"])


def test_live_readers_through_legacy_adapter(mixed, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_ADR001_MEMORY_ENABLED", "1")
    legacy = StagedCapture(LegacyOwnerBatch(mixed))
    assert reconstruct_context(legacy, "implementer", "t", SCOPE) == \
        reconstruct_context(mixed, "implementer", "t", SCOPE)
    assert dispatch_memory_block(legacy, "implementer", "t", SCOPE)[0] == \
        dispatch_memory_block(mixed, "implementer", "t", SCOPE)[0]
    request = MemoryRequest(project=PROJECT, task_id="t", retrieval_query="precondition")
    assert RuntimeMemoryProvider(legacy).retrieve(request).items == \
        RuntimeMemoryProvider(DuckStorage(mixed)).retrieve(request).items
