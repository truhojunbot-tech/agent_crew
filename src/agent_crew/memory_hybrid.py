"""A2: FTS5 and local-vector ranking over the one ADR-001 SQLite store."""
from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from array import array
from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from .memory_runtime import (
    MemoryRecord, MemoryScope, MemoryStorage, SQLiteMemoryStorage,
    LAYERS, EffectiveHeadAmbiguous, _canonical_scope_json,
    _layer_first_fts_safe, _logical_revision_key, _scope_from_json,
    _retrieval_rank, procedural_row_servable, procedural_servable_sql,
    procedural_servable_until_sql,
)

from .memory_vectors import (
    OnnxMiniLMEmbedder, EndpointEmbedder, StorageRole, VectorAuthority,
    ensure_vector_schema, vector_targets_for_row, registry_for, decode,
)

logger = logging.getLogger(__name__)
# One response budget, including lexical rendering; never expand on retry.
LATENCY_BUDGET_SECONDS = 0.300
VECTOR_RENDER_RESERVE = .030
_QUERY_SLOT = threading.BoundedSemaphore(1)
_UNSET = object()
_LOCAL_EMBEDDERS = {}
_LOCAL_EMBEDDERS_LOCK = threading.Lock()
LAZY_EMBED_LIMIT = 32
LAZY_EMBED_BATCH = 2
RRF_K = 60
HEAD_PRINCIPLE_BYTES = 3600
HEAD_STANDING_BYTES = 2000
# Keep the partial index and read predicates identical (#1485). GLOB treats
# the underscore in the key prefix literally. A row matching both occurs once.
_OWNER_PRINCIPLE_SQL = ("layer='procedural' AND (key GLOB 'owner_principle:*' "
                        "OR json_extract(value,'$.kind')='owner_principle')")
_OWNER_PRINCIPLE_INDEX = ("CREATE INDEX IF NOT EXISTS idx_adr001_owner_principle "
                          "ON adr001_memory(layer,key,scope) WHERE " + _OWNER_PRINCIPLE_SQL)
# Standing decisions in head order (#1485). ``scope`` lets the reader reject
# another project's row without reading the table; ``key,scope`` is the order
# in which the old sort met ties.
_STANDING_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_adr001_standing_decision ON adr001_memory(layer,"
    "json_extract(value,'$.verb'),json_extract(value,'$.subject'),"
    "json_extract(value,'$.source_message_id'),key,scope) WHERE layer='decision' "
    "AND json_extract(value,'$.kind')='standing_decision' "
    "AND superseded_by IS NULL AND invalidated_at IS NULL")
# One entry per candidate row, keyed by its complete normalized scope (#1485).
# A reader enumerates the few scopes that apply to it and walks each newest
# first, so it never visits a row of another scope. The trailing columns decide
# servability and fit, so a row that is not rendered is never read from the
# table. They stand between ``created`` and the rowid, so SQLite sorts each run
# of equal timestamps by rowid; it still stops after the last run it needs.
_SCOPE_DIMENSIONS = ("project", "fleet", "worktree", "issue", "task_id",
                     "context_generation", "provider_session")
_CANDIDATE_LAYER_SQL = ("layer IN ('authoritative','decision','episodic','failure_pattern',"
                        "'procedural')")


def _value_size_sql(alias: str = "") -> str:
    """Least UTF-8 size of a stored value once rendered.

    Rendering decodes ``\\uXXXX``, which saves at most four bytes per escape,
    and never writes less than minified JSON. Equal values written by the
    store have equal sizes, whatever their key order.
    """
    v = f"json({alias + '.' if alias else ''}value)"
    return (f"length(CAST({v} AS BLOB))-4*((length({v})-"
            f"length(replace({v},'\\u','')))/2)")


_CANDIDATE_SCOPE_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_adr001_candidate_scope ON adr001_memory(" +
    ",".join(f"COALESCE(json_extract(scope,'$.{name}'),'')" for name in _SCOPE_DIMENSIONS) +
    ",created,layer," + procedural_servable_until_sql() + "," + _value_size_sql() +
    ") WHERE " + _CANDIDATE_LAYER_SQL +
    " AND superseded_by IS NULL AND invalidated_at IS NULL")
_SCOPE_EXACT_SQL = " AND ".join(
    f"COALESCE(json_extract(m.scope,'$.{name}'),'')=?" for name in _SCOPE_DIMENSIONS)
#: Part of the remaining budget one FTS read may take (#1485). Cold postings
#: have no index bound; the rest is kept for the recent rows and the rejoin.
FTS_BUDGET_SHARE = 1 / 3
MIDDLE_CANDIDATE_LIMIT = 96
#: Every layer but ``checkpoint`` (#1160). The SQL spells the same set as a
#: literal IN list so the (layer,key,scope) index serves the candidate reads;
#: ``m.layer!='checkpoint'`` could not, and walked every checkpoint row.
CANDIDATE_LAYERS = tuple(sorted(LAYERS - {"checkpoint"}))
_CANDIDATE_LAYER_MATCH = "layer:(" + " OR ".join(f'"{layer}"' for layer in CANDIDATE_LAYERS) + ")"


RANKED_WORKERS = max(1, int(os.getenv("AGENT_CREW_RANKED_WORKERS", "4")))
_RANKED_EXECUTOR = ThreadPoolExecutor(max_workers=RANKED_WORKERS, thread_name_prefix="memory-ranked")
_RANKED_SLOTS = threading.BoundedSemaphore(RANKED_WORKERS)
_FTS_SLOTS = threading.BoundedSemaphore(RANKED_WORKERS)
_RANKED_GAUGE_LOCK = threading.Lock()
_RANKED_GAUGES = {"ranked_abandoned_inflight": 0, "ranked_abandoned_overrun_ms": 0.0}


def ranked_health(store=None):
    with _RANKED_GAUGE_LOCK:
        return {**_RANKED_GAUGES, "workers": RANKED_WORKERS,
                "rejoin_ewma_ms": 1000 * getattr(store, "_rejoin_ewma", .0005)}


def _default_clock() -> float:
    return time.monotonic()


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)


def _default_wait_event(event: threading.Event, timeout: float) -> bool:
    return event.wait(timeout)


async def _default_wait_future(future, timeout: float):
    return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), timeout)


def _default_spawn(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True).start()


def _default_submit(fn: Callable[[], object]):
    return _RANKED_EXECUTOR.submit(fn)


@dataclass
class RetrievalBudgetClock:
    """#1388: injectable clock and wait/sleep seam for the retrieval budget path.

    Production defaults use ``time.monotonic``, ``time.sleep``,
    ``Event.wait``, and ``asyncio.wait_for``. Tests inject a deterministic
    virtual clock so deadline assertions never depend on wall-time margins.
    """
    clock: Callable[[], float] = _default_clock
    sleep: Callable[[float], None] = _default_sleep
    wait_event: Callable[[threading.Event, float], bool] = _default_wait_event
    wait_future: Callable[[object, float], object] = _default_wait_future
    spawn: Callable[[Callable[[], None]], None] = _default_spawn
    submit: Callable[[Callable[[], object]], object] = _default_submit
    make_event: Callable[[], threading.Event] = threading.Event


_DEFAULT_BUDGET_CLOCK = RetrievalBudgetClock()


def budget_clock(store=None) -> RetrievalBudgetClock:
    """Return the retrieval budget clock/wait seam for ``store`` or the default."""
    override = getattr(store, "_budget_clock_override", None) if store is not None else None
    return override if override is not None else _DEFAULT_BUDGET_CLOCK


def partial_response(reason: str, started: float, *, model_id: str = "", omitted=(),
                     clock: Optional[Callable[[], float]] = None) -> dict:
    """Pure callback: no SQLite, payload hashing, or unverified consumables."""
    now = clock or _DEFAULT_BUDGET_CLOCK.clock
    return {"contract": "v6", "status": "PARTIAL", "reason": reason,
            "head": [], "middle": [], "standing_overflow": [], "mode": "fallback",
            "as_of": None, "omitted": list(omitted), "pending_vectors": 0,
            "latency_ms": (now() - started) * 1000,
            "trimmed_bytes": 0, "standing_trimmed": 0, "model_id": model_id,
            "head_hash": "", "head_bytes": 0, "superseded_served": 0}


async def retrieve_ranked_bounded(store, scope, query, role, k, byte_budget, *, deadline=None):
    """Dedicated bounded executor; a stuck read cannot consume the default pool."""
    bc = budget_clock(store)
    now = bc.clock
    started = now()
    deadline = deadline if deadline is not None else started + LATENCY_BUDGET_SECONDS
    if not _RANKED_SLOTS.acquire(blocking=False):
        return partial_response("saturated", started, clock=now)
    cancel = bc.make_event()
    state = {"abandoned": False, "done": False}
    response_state = {}
    def work():
        try:
            return store.retrieve_ranked(scope, query, role, k, byte_budget,
                                         deadline=deadline, fallback_marker=cancel,
                                         response_state=response_state)
        finally:
            with _RANKED_GAUGE_LOCK:
                state["done"] = True
                if state["abandoned"]:
                    _RANKED_GAUGES["ranked_abandoned_inflight"] -= 1
                    _RANKED_GAUGES["ranked_abandoned_overrun_ms"] += max(
                        0, now() - deadline) * 1000
            _RANKED_SLOTS.release()
    future = bc.submit(work)
    try:
        return await bc.wait_future(future, max(0, deadline - now()))
    except asyncio.TimeoutError:
        if hasattr(store, "_record_fallback"):
            store._record_fallback(cancel)
        else:
            cancel.set()
        with _RANKED_GAUGE_LOCK:
            if not state["done"]:
                state["abandoned"] = True
                _RANKED_GAUGES["ranked_abandoned_inflight"] += 1
        result = partial_response("deadline", started, clock=now)
        snapshot = response_state.get('head_fallback')
        rows, verification, trimmed = json.loads(snapshot) if snapshot is not None else ([], 'unverified', 0)
        rendered = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
        denial = None
        if hasattr(store, '_vector_pin'):
            with store._vector_pin(now() + .001) as pin:
                denial = store._denial(pin)
        result.update(head=rows, head_verification=verification, standing_trimmed=trimmed,
                      head_hash=hashlib.sha256(rendered).hexdigest(), head_bytes=len(rendered),
                      latency_ms=300.0, vector_used=False,
                      vector_unavailable=denial or response_state.get('vector_unavailable') or 'VECTOR_BUDGET_EXCEEDED')
        return result
    except asyncio.CancelledError:
        cancel.set()
        raise
    except Exception:
        cancel.set()
        return partial_response("error", started, clock=now)


class RetrievalBudgetExceeded(TimeoutError):
    """A ranked retrieval stage exceeded its single wall-clock budget."""


def _body_sql(alias: str) -> str:
    return (f"CASE WHEN {alias}.layer='authoritative' THEN "
            f"COALESCE(json_extract({alias}.value,'$.text'),{alias}.value) || "
            f"COALESCE(' ' || json_extract({alias}.value,'$.gloss_en'),'') "
            f"ELSE {alias}.value END")


_FTS_AI_SQL = ("CREATE TRIGGER IF NOT EXISTS adr001_fts_ai AFTER INSERT ON "
               "adr001_memory BEGIN INSERT INTO adr001_fts(rowid,layer,key,body) "
               f"VALUES(new.rowid,new.layer,new.key,{_body_sql('new')}); END;")
_FTS_AU_SQL = ("CREATE TRIGGER IF NOT EXISTS adr001_fts_au AFTER UPDATE OF value "
               "ON adr001_memory BEGIN DELETE FROM adr001_fts WHERE rowid=old.rowid; "
               "INSERT INTO adr001_fts(rowid,layer,key,body) "
               f"VALUES(new.rowid,new.layer,new.key,{_body_sql('new')}); "
               "DELETE FROM adr001_vec WHERE rowid=new.rowid; END;")


def _trigger_definition_changed(db: sqlite3.Connection, name: str, expected: str) -> bool:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?",
                     (name,)).fetchone()
    normalized = lambda sql: " ".join(sql.strip().rstrip(";").replace(
        "IF NOT EXISTS ", "").split()).casefold()
    return row is None or normalized(row[0]) != normalized(expected)


def ensure_index_schema(db: sqlite3.Connection) -> None:
    """Install additive indexes and triggers, then backfill old rows idempotently."""
    SQLiteMemoryStorage._ensure_revision_columns(db)

    db.create_function("adr001_logical_key", 1, _logical_revision_key,
                       deterministic=True)
    # Only HybridMemoryStorage calls this initializer. The default store keeps
    # its six-column schema until its producers have moved to named inserts.
    columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
    if "superseded_by" not in columns:
        db.execute("ALTER TABLE adr001_memory ADD COLUMN superseded_by TEXT NULL")
    if "invalidated_at" not in columns:
        db.execute("ALTER TABLE adr001_memory ADD COLUMN invalidated_at REAL NULL")
    # Translate old JSON tombstones before forbidding new ones. A legacy
    # superseded flag has no pointer; retain its exclusion as invalidation.
    invalidated = db.execute("""UPDATE adr001_memory SET invalidated_at =
        CASE WHEN json_type(value,'$.invalidated_at') IN ('integer','real')
             THEN CAST(json_extract(value,'$.invalidated_at') AS REAL)
             WHEN json_type(value,'$.superseded_at') IN ('integer','real')
             THEN CAST(json_extract(value,'$.superseded_at') AS REAL)
             ELSE created END
        WHERE invalidated_at IS NULL AND (
          json_type(value,'$.invalidated_at') IS NOT NULL OR
          json_type(value,'$.superseded_at') IS NOT NULL OR
          json_type(value,'$.superseded')='true')""").rowcount
    legacy_links = db.execute("""UPDATE adr001_memory
        SET superseded_by=json_extract(value,'$.superseded')
        WHERE superseded_by IS NULL AND json_type(value,'$.superseded')='text'
          AND json_extract(value,'$.superseded')<>''""").rowcount
    # Materialize the sparse superseding rows once. The old correlated lookup
    # extracted JSON from every row for every candidate at each startup.
    db.execute("""CREATE TEMP TABLE adr001_supersedes_candidates AS
        SELECT layer,scope,json_extract(value,'$.supersedes') AS supersedes,
               key,created,rowid AS source_rowid FROM adr001_memory
        WHERE json_extract(value,'$.supersedes') IS NOT NULL""")
    try:
        db.execute("""CREATE INDEX adr001_supersedes_candidates_lookup
            ON adr001_supersedes_candidates
            (layer,scope,supersedes,created DESC,source_rowid DESC)""")
        linked = db.execute("""UPDATE adr001_memory AS old SET superseded_by = (
            SELECT newer.key FROM adr001_supersedes_candidates AS newer
            WHERE newer.layer=old.layer AND newer.scope=old.scope
              AND newer.supersedes=adr001_logical_key(old.key)
            ORDER BY newer.created DESC,newer.source_rowid DESC LIMIT 1)
            WHERE old.superseded_by IS NULL AND EXISTS (
              SELECT 1 FROM adr001_supersedes_candidates AS newer
              WHERE newer.layer=old.layer AND newer.scope=old.scope
                AND newer.supersedes=adr001_logical_key(old.key))""").rowcount
    finally:
        db.execute("DROP TABLE adr001_supersedes_candidates")
    logger.info("memory hybrid legacy migration invalidated=%d superseded=%d",
                invalidated, legacy_links + linked)
    fresh = db.execute("SELECT 1 FROM sqlite_master WHERE name='adr001_fts'").fetchone() is None
    triggers_changed = any(_trigger_definition_changed(db, name, ddl) for name, ddl in (
        ("adr001_fts_ai", _FTS_AI_SQL), ("adr001_fts_au", _FTS_AU_SQL)))
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS adr001_fts USING fts5(layer,key,body)")
    db.execute("CREATE TABLE IF NOT EXISTS adr001_vec "
               "(rowid INTEGER PRIMARY KEY, model_id TEXT, content_sha TEXT, vec BLOB)")
    # Execute literal DDL individually: executescript would implicitly commit.
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_no_legacy_flags_bi
        BEFORE INSERT ON adr001_memory WHEN
          json_type(new.value,'$.superseded_at') IS NOT NULL OR
          json_type(new.value,'$.superseded') IS NOT NULL OR
          json_type(new.value,'$.invalidated_at') IS NOT NULL
        BEGIN SELECT RAISE(ABORT,'legacy memory flags forbidden'); END;""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_no_legacy_flags_bu
        BEFORE UPDATE OF value ON adr001_memory WHEN
          json_type(new.value,'$.superseded_at') IS NOT NULL OR
          json_type(new.value,'$.superseded') IS NOT NULL OR
          json_type(new.value,'$.invalidated_at') IS NOT NULL
        BEGIN SELECT RAISE(ABORT,'legacy memory flags forbidden'); END;""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_fts_ad AFTER DELETE ON adr001_memory BEGIN
        DELETE FROM adr001_fts WHERE rowid=old.rowid;
        DELETE FROM adr001_vec WHERE rowid=old.rowid;
      END;""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_fts_effectiveness_au
        AFTER UPDATE OF superseded_by,invalidated_at ON adr001_memory BEGIN
        DELETE FROM adr001_vec WHERE rowid=new.rowid;
      END;""")
    count = db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]
    indexed = db.execute("SELECT count(*) FROM adr001_fts").fetchone()[0]
    if fresh or triggers_changed or count != indexed:
        db.execute("DELETE FROM adr001_fts")
        db.execute("INSERT INTO adr001_fts(rowid,layer,key,body) "
                   "SELECT m.rowid,m.layer,m.key,CASE WHEN m.layer='authoritative' THEN "
                   "COALESCE(json_extract(m.value,'$.text'),m.value) || COALESCE(' ' || "
                   "json_extract(m.value,'$.gloss_en'),'') ELSE m.value END FROM adr001_memory m")
    if triggers_changed:
        # Keep the old triggers until the rebuild starts, then swap them
        # in that same transaction. A
        # rollback leaves both the old body and old trigger definition, so
        # the next initializer retries the rebuild.
        db.execute("DROP TRIGGER IF EXISTS adr001_fts_ai")
        db.execute("DROP TRIGGER IF EXISTS adr001_fts_au")
        db.execute('CREATE TRIGGER IF NOT EXISTS adr001_fts_ai AFTER INSERT ON adr001_memory BEGIN INSERT '
                   'INTO adr001_fts(rowid,layer,key,body) VALUES(new.rowid,new.layer,new.key,CASE WHEN '
                   "new.layer='authoritative' THEN COALESCE(json_extract(new.value,'$.text'),new.value) || "
                   "COALESCE(' ' || json_extract(new.value,'$.gloss_en'),'') ELSE new.value END); END;")
        db.execute('CREATE TRIGGER IF NOT EXISTS adr001_fts_au AFTER UPDATE OF value ON adr001_memory BEGIN '
                   'DELETE FROM adr001_fts WHERE rowid=old.rowid; INSERT INTO '
                   'adr001_fts(rowid,layer,key,body) VALUES(new.rowid,new.layer,new.key,CASE WHEN '
                   "new.layer='authoritative' THEN COALESCE(json_extract(new.value,'$.text'),new.value) || "
                   "COALESCE(' ' || json_extract(new.value,'$.gloss_en'),'') ELSE new.value END); DELETE "
                   'FROM adr001_vec WHERE rowid=new.rowid; END;')


def _effective_sql(alias: str = "m") -> str:
    # Every hybrid reader (head, candidates, render-time rejoin) goes through
    # this clause as a coarse prefilter, then `_servable` decides (#716).
    return (f"{alias}.superseded_by IS NULL "
            f"AND {alias}.invalidated_at IS NULL "
            f"AND {procedural_servable_sql(alias)}")


def _scope_sql(scope: MemoryScope) -> tuple[str, list]:
    """A fleet ancestor and a project's fleet-less rows both apply (R27).

    The unary ``+`` keeps the shadow writer's project expression indexes out
    of these plans (#1160). Their two-branch OR scan reads every row of the
    project, checkpoints included; hybrid readers are bounded by a layer
    predicate or a rowid list instead.
    """
    project = ("(+COALESCE(json_extract(m.scope,'$.project'),'')=? OR "
               "(+COALESCE(json_extract(m.scope,'$.project'),'')='' AND "
               "COALESCE(json_extract(m.scope,'$.fleet'),'')<>''))")
    clauses = [project,
               "(COALESCE(json_extract(m.scope,'$.fleet'),'')='' OR "
               "json_extract(m.scope,'$.fleet')=?)"]
    params = [scope.project, scope.fleet]
    for name in ("worktree", "issue", "task_id", "context_generation", "provider_session"):
        value = getattr(scope, name)
        clauses.append(f"(json_extract(m.scope,'$.{name}') IS NULL OR "
                       f"json_extract(m.scope,'$.{name}')='' OR "
                       f"json_extract(m.scope,'$.{name}')=?)")
        params.append(value)
    return " AND ".join(clauses), params


def _applicable_scopes(scope: MemoryScope) -> list[tuple]:
    """Every normalized scope ``_scope_sql`` admits, in index column order.

    A narrow dimension the query leaves unset admits only unset rows, so the
    usual project + fleet read has three scopes.
    """
    owners = [(scope.project, ""), (scope.project, scope.fleet), ("", scope.fleet)]
    if not scope.fleet:
        owners = owners[:1]
    narrow = [("",) if getattr(scope, name) in ("", None) else ("", getattr(scope, name))
              for name in _SCOPE_DIMENSIONS[2:]]
    return list(dict.fromkeys(owner + rest for owner in owners
                              for rest in itertools.product(*narrow)))


def _row_record(row) -> dict:
    rowid, layer, key, value, scope, version, created = row[:7]
    incarnation = row[7] if len(row) > 7 else None
    body = json.loads(value)
    return {"rowid": rowid, "layer": layer, "key": _logical_revision_key(key), "value": body,
            "scope": asdict(_scope_from_json(scope)), "version": version,
            "created": created, "incarnation": incarnation}


def _servable(rows: list[dict]) -> list[dict]:
    """Python authority over the coarse SQL lifecycle prefilter (#716)."""
    return [row for row in rows
            if procedural_row_servable(row["layer"], row["value"], key=row["key"])]


def _value_size(record: dict) -> int:
    """:func:`_value_size_sql` for a loaded record."""
    text = json.dumps(record["value"], separators=(",", ":"))
    return len(text) - 4 * text.count("\\u")


def _value_digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record["value"], sort_keys=True).encode()).hexdigest()


def _bytes(record: dict) -> int:
    return len(json.dumps(record, sort_keys=True, ensure_ascii=False).encode())


#: Rendered bytes of a record around its value and layer name, at the least.
_RECORD_OVERHEAD = _bytes({
    "rowid": 1, "layer": "", "key": "", "value": 0, "scope": asdict(MemoryScope()),
    "version": 1, "created": 0, "incarnation": ""}) - 1


def configured_embedder():
    endpoint = os.getenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "").strip()
    if endpoint:
        return EndpointEmbedder(endpoint, os.getenv("AGENT_CREW_MEMORY_MODEL_ID", ""))
    model = os.getenv("AGENT_CREW_MEMORY_ONNX_PATH", "").strip()
    tokenizer = os.getenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", "").strip()
    if not model or not tokenizer:
        return None
    model_id = os.getenv("AGENT_CREW_MEMORY_MODEL_ID", "all-MiniLM-L6-v2")
    key = (model, tokenizer, model_id)
    with _LOCAL_EMBEDDERS_LOCK:
        if key not in _LOCAL_EMBEDDERS:
            try:
                _LOCAL_EMBEDDERS[key] = OnnxMiniLMEmbedder(model, tokenizer, model_id)
            except Exception as exc:
                logger.warning("memory local embedder unavailable: %s", exc)
                return None
        return _LOCAL_EMBEDDERS[key]



class HybridMemoryStorage(VectorAuthority, SQLiteMemoryStorage, MemoryStorage):
    """Scope in SQLite first; rank only those rowids with FTS5 and cosine."""

    def __init__(self, path: str, *, embedder=_UNSET,
                 role: StorageRole = StorageRole.WORKER,
                 clock: Optional[Callable[[], float]] = None,
                 sleep: Optional[Callable[[float], None]] = None,
                 budget_clock: Optional[RetrievalBudgetClock] = None):
        super().__init__(path, busy_timeout_seconds=30.0)
        if budget_clock is not None:
            self._budget_clock_override = budget_clock
        elif clock is not None or sleep is not None:
            self._budget_clock_override = RetrievalBudgetClock(
                clock=clock or _default_clock,
                sleep=sleep or _default_sleep,
            )
        else:
            self._budget_clock_override = None
        self.backfill(startup=True)
        self.embedder = configured_embedder() if embedder is _UNSET else embedder
        self.model_id = str(getattr(self.embedder, "model_id", "")) if self.embedder else ""
        self._init_vectors(role)
        self.fallback_count = 0
        self.budget_retry_count = 0
        self._fallback_lock = threading.Lock()
        self.last_retrieval_mode = "lexical_only"

    def _budget_clock(self) -> RetrievalBudgetClock:
        return budget_clock(self)

    def _record_fallback(self, marker: Optional[threading.Event] = None) -> None:
        lock = getattr(self, "_fallback_lock", _RANKED_GAUGE_LOCK)
        with lock:
            if marker is not None and marker.is_set():
                return
            if marker is not None:
                marker.set()
            self.fallback_count = getattr(self, "fallback_count", 0) + 1

    def backfill(self, *, startup: bool = False) -> None:
        with closing(sqlite3.connect(self.path, timeout=30.0)) as db:
            if startup:
                # Bump this marker when a future schema/backfill change needs
                # to run on already provisioned databases.
                self._run_migration_once(db, "hybrid_index_v1", ensure_index_schema)
            else:
                # Explicit maintenance may still repair/rebuild the indexes.
                db.execute("BEGIN IMMEDIATE")
                ensure_index_schema(db)
            db.commit()
            # Also provision stores already marked hybrid_index_v1, without
            # replaying the legacy migration or rebuilding FTS.
            db.execute(_OWNER_PRINCIPLE_INDEX)
            db.execute(_STANDING_INDEX)
            db.execute(_CANDIDATE_SCOPE_INDEX)
            vector_schema_started = time.perf_counter()
            self._run_migration_once(db, "hybrid_vec_contract_v1", ensure_vector_schema)
            db.commit()
            self._run_migration_once(db, "hybrid_vec_staging_v1", ensure_vector_schema)
            db.commit()
            self._run_migration_once(db, "hybrid_vec_changes_v1", ensure_vector_schema)
            db.commit()
            self.vector_schema_ms = (time.perf_counter() - vector_schema_started)*1000
        self._revision_columns = True

    def effective_rows(self, rows: list[dict], scope: MemoryScope, *, deadline=None) -> list[dict]:
        """Rejoin selected rowids immediately before rendering a response."""
        if not rows:
            return []
        now = self._budget_clock().clock
        clause, params = _scope_sql(scope)
        ids = [row["rowid"] for row in rows]
        remaining = .05 if deadline is None else max(0, deadline - now())
        with closing(sqlite3.connect(self.path, timeout=min(.05, remaining))) as db:
            if deadline is not None:
                db.set_progress_handler(lambda: int(now() >= deadline), 100)
            effective = {row[0] for row in db.execute(
                "SELECT m.rowid FROM adr001_memory m WHERE m.rowid IN (" +
                ",".join("?" for _ in ids) + ") AND " + clause +
                " AND " + _effective_sql(), [*ids, *params])}
        return _servable([row for row in rows if row["rowid"] in effective])

    def _fts_rows(self, db: sqlite3.Connection, sql: str, params) -> Optional[list]:
        """All rows of one FTS read, or None once it has used its budget share.

        A cold MATCH reads postings inside a single VM instruction, where a
        progress handler never fires (#1485). A ranked request therefore waits
        for the read on another thread and abandons it at the share. Slots
        bound the abandoned reads. Direct callers have no deadline and read
        inline.
        """
        deadline = getattr(getattr(self, "_local", None), "deadline", None)
        if deadline is None:
            return db.execute(sql, params).fetchall()
        bc = self._budget_clock()
        now = bc.clock
        until = now() + max(0, deadline - now()) * FTS_BUDGET_SHARE
        if now() >= until or not _FTS_SLOTS.acquire(blocking=False):
            return None
        finished, output = bc.make_event(), []

        def read():
            try:
                uri = Path(self.path).resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=max(0, until - now()))) as own:
                    own.set_progress_handler(lambda: now() >= until, 1000)
                    output.append(own.execute(sql, params).fetchall())
            except Exception as exc:
                output.append(exc)
            finally:
                _FTS_SLOTS.release()
                finished.set()

        bc.spawn(read)
        if not bc.wait_event(finished, max(0, until - now())):
            return None
        if isinstance(output[0], Exception):
            if isinstance(output[0], sqlite3.OperationalError) and now() >= until:
                return None
            raise output[0]
        return output[0]

    @staticmethod
    def _recent_rows(db: sqlite3.Connection, scopes: list[tuple]) -> list[dict]:
        """The newest effective candidates, by created DESC then rowid DESC.

        Each scope is an index-only walk, merged lazily: this reads no table
        row at all (#1485). The rows carry no payload, only what
        ``_load_rows`` callers need to decide whether to read it.
        """
        walk = ("SELECT m.created,m.rowid,m.layer," + procedural_servable_until_sql("m") + "," +
                _value_size_sql("m") + " FROM adr001_memory m WHERE m." + _CANDIDATE_LAYER_SQL +
                " AND m.superseded_by IS NULL AND m.invalidated_at IS NULL AND " +
                _SCOPE_EXACT_SQL + " ORDER BY m.created DESC,m.rowid DESC")
        # SQL order: a NULL created sorts last when descending.
        newest = heapq.merge(*(db.execute(walk, exact) for exact in scopes), reverse=True,
                             key=lambda row: (row[0] is not None, row[0] or 0, row[1]))
        clock = time.time()
        return [{"rowid": rowid, "layer": layer, "size": size}
                for _, rowid, layer, _, size in itertools.islice(
                    (row for row in newest if row[3] is None or row[3] > clock),
                    MIDDLE_CANDIDATE_LIMIT)]

    @staticmethod
    def _load_rows(db: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
        """Servable records by rowid."""
        if not ids:
            return {}
        return {row["rowid"]: row for row in _servable([_row_record(row) for row in db.execute(
            "SELECT rowid,layer,key,value,scope,version,created,incarnation FROM adr001_memory "
            "WHERE rowid IN (" + ",".join("?" for _ in ids) + ")", ids)])}

    def _complete(self, db: sqlite3.Connection, rows: list[dict]) -> list[dict]:
        """``rows`` in order with every payload, minus episodes repeating a decision."""
        loaded = self._load_rows(db, [row["rowid"] for row in rows if "value" not in row])
        rows = [loaded.get(row["rowid"], row) for row in rows]
        rows = [row for row in rows if "value" in row]
        decisions = {_value_digest(row) for row in rows if row["layer"] == "decision"}
        return [row for row in rows if row["layer"] != "episodic" or
                _value_digest(row) not in decisions]

    @contextmanager
    def _payload_db(self, deadline: float, cancel: Optional[threading.Event]):
        now = self._budget_clock().clock
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=max(0, deadline - now()))) as db:
            db.set_progress_handler(lambda: now() >= deadline
                                    or (cancel is not None and cancel.is_set()), 1000)
            yield db

    def _fill_middle(self, db, middle, candidates, head_records, k, byte_budget, deadline):
        """Select rows for rendering, reading a payload only if it can still fit.

        ``trimmed`` counts an unread row at its least rendered size.
        """
        decisions = {}

        def repeats_decision(row, size):
            # Equal values have equal sizes, so other decisions stay unread.
            if size not in decisions:
                same = [r for r in candidates if r["layer"] == "decision" and
                        ("value" in r or r["size"] == size)]
                loaded = self._load_rows(db, [r["rowid"] for r in same if "value" not in r])
                decisions[size] = {_value_digest(r) for r in (
                    r if "value" in r else loaded.get(r["rowid"]) for r in same) if r}
            return _value_digest(row) in decisions[size]

        selected, used, trimmed = [], 0, 0
        emitted = {(r["layer"], r["key"]) for r in head_records}
        for row in middle:
            if len(selected) >= max(0, k):
                break
            if "value" not in row:
                least = row["size"] + _RECORD_OVERHEAD + len(row["layer"])
                if used + least > max(0, byte_budget):
                    trimmed += least
                    continue
                # A one-row read is too short for the progress handler to stop.
                if self._budget_clock().clock() >= deadline:
                    raise RetrievalBudgetExceeded("payload reads exceeded retrieval budget")
                size = row["size"]
                row = self._load_rows(db, [row["rowid"]]).get(row["rowid"])
                if row is None:
                    continue
            else:
                size = _value_size(row)
            if row["layer"] == "episodic" and repeats_decision(row, size):
                continue
            if (row["layer"], row["key"]) in emitted:
                continue
            size = _bytes(row)
            if used + size <= max(0, byte_budget):
                selected.append(row)
                used += size
                emitted.add((row["layer"], row["key"]))
            else:
                trimmed += size
        return selected, trimmed

    def _candidates(self, db: sqlite3.Connection, scope: MemoryScope,
                    query: str = "") -> list[dict]:
        prefix = "SELECT m.rowid FROM adr001_memory m "
        # #1160: must equal CANDIDATE_LAYERS (pinned by a test); a literal so
        # the partial index can serve it.
        clause = "m." + _CANDIDATE_LAYER_SQL + " AND " + _effective_sql()
        scopes = _applicable_scopes(scope)
        terms = re.findall(r"[\w]+", query)[:12]
        rows = []
        if terms:
            expression = " OR ".join('"' + term + '"' for term in terms)
            fts = db.execute("SELECT sql FROM sqlite_master WHERE name=?", ("adr001_fts",)).fetchone()
            # Keep checkpoint postings out of the FTS walk (#1160). Intersecting
            # with the candidate layers first is the cheap form; it zeroes the
            # layer column, so it runs only where that provably keeps the bm25
            # order (#1111). Otherwise NOT drops checkpoint rows from the walk
            # without scoring them: a NOT'ed phrase never hits a returned row.
            layer_first = all(_layer_first_fts_safe(fts[0] if fts else None, layer, query, terms)
                              for layer in CANDIDATE_LAYERS)
            if layer_first:
                expression = _CANDIDATE_LAYER_MATCH + " AND (" + expression + ")"
            else:
                expression = "(" + expression + ') NOT layer:"checkpoint"'
            # Scope comes from the index, so a match outside it costs no table
            # row. The unary + keeps the MATCH, not the rowid list, driving.
            in_scope = " UNION ALL ".join(
                prefix + "WHERE m." + _CANDIDATE_LAYER_SQL + " AND m.superseded_by IS NULL "
                "AND m.invalidated_at IS NULL AND " + _SCOPE_EXACT_SQL for _ in scopes)
            rows = self._fts_rows(
                db, prefix + "JOIN adr001_fts ON adr001_fts.rowid=m.rowid WHERE " +
                clause + " AND (+adr001_fts.rowid) IN (" + in_scope + ") AND adr001_fts MATCH ? "
                "ORDER BY " +
                ("bm25(adr001_fts,0.0,1.0,1.0)" if layer_first else "bm25(adr001_fts)") +
                " LIMIT ?", [*itertools.chain(*scopes), expression, MIDDLE_CANDIDATE_LIMIT])
            if rows is None:
                # Recent rows still answer; _assemble_ranked reports the miss.
                self._local.lexical_unavailable = "FTS_BUDGET_EXCEEDED"
                rows = []
        # The MATCH already read these rows to check them, so their payloads
        # cost no further seek. IN does not preserve rank order.
        loaded = self._load_rows(db, [row[0] for row in rows])
        result = [loaded[row[0]] for row in rows if row[0] in loaded]
        if len(rows) < MIDDLE_CANDIDATE_LIMIT:
            seen = {row[0] for row in rows}
            result.extend([row for row in self._recent_rows(db, scopes) if row["rowid"] not in seen]
                          [:MIDDLE_CANDIDATE_LIMIT - len(rows)])
        # A ranked request without vectors reads the other payloads while it
        # fills the response (_fill_middle). Vector ranking reads every
        # candidate row anyway, and direct callers expect complete records.
        if hasattr(getattr(self, "_local", None), "deadline") and self.embedder is None:
            return result
        return self._complete(db, result)

    def render_head(self, project: str, fleet: str = "", *, deadline=None, cancel=None) -> dict:
        """Deterministic SQL view used by both dispatch and the HTTP hook."""
        now = self._budget_clock().clock
        started = now()
        deadline = deadline if deadline is not None else started + LATENCY_BUDGET_SECONDS
        # Neither read may consume the other one's half of the remaining
        # budget. Check small reads too: they may never fire the VM handler.
        share = (deadline - started) / 2
        query_deadline = started + share

        def stopped():
            return now() >= query_deadline or (cancel is not None and cancel.is_set())

        def fallback():
            return {"records": [], "standing_overflow": [], "standing_trimmed": 0,
                    "head_hash": "", "mode": "fallback", "status": "PARTIAL",
                    "reason": "cancelled" if cancel is not None and cancel.is_set() else "deadline"}

        if stopped():
            return fallback()
        clause, params = _scope_sql(MemoryScope(project=project, fleet=fleet))
        prefix = ("SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created,m.incarnation "
                  "FROM adr001_memory m WHERE " + clause + " AND " + _effective_sql())
        try:
            uri = Path(self.path).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=share)) as db:
                db.set_progress_handler(stopped, 1000)
                principles = _servable([_row_record(row) for row in db.execute(
                    prefix + " AND " + _OWNER_PRINCIPLE_SQL + " ORDER BY m.key", params)])
                if stopped():
                    return fallback()
                query_deadline = min(deadline, now() + share)
                # Standing decisions live in layer='decision' only: its one writer
                # (alfred owner_channel.write_standing_decision) puts them there.
                # Without the layer the kind test ran json_extract on every row in
                # scope, checkpoints included (#1160).
                standing = [_row_record(row) for row in db.execute(
                    prefix + " AND m.layer='decision' AND "
                    "json_extract(m.value,'$.kind')='standing_decision' "
                    "ORDER BY json_extract(m.value,'$.verb'),json_extract(m.value,'$.subject'),"
                    "json_extract(m.value,'$.source_message_id')", params)]
        except sqlite3.OperationalError:
            if not stopped():
                raise
            return fallback()
        if stopped():
            return fallback()
        query_deadline = deadline
        head, overflow, seen = [], [], set()
        for group, cap, force_overflow in ((principles, HEAD_PRINCIPLE_BYTES, False),
                                           (standing, HEAD_STANDING_BYTES, True)):
            used = 0
            for record in group:
                if record["rowid"] in seen:
                    continue
                seen.add(record["rowid"])
                size = _bytes(record)
                if used + size <= cap:
                    head.append(record); used += size
                elif force_overflow:
                    overflow.append(record)
        rendered = json.dumps(head, sort_keys=True, ensure_ascii=False).encode()
        if stopped():
            return fallback()
        return {"records": head, "standing_overflow": overflow,
                "standing_trimmed": len([r for r in overflow if r in standing]),
                "head_hash": hashlib.sha256(rendered).hexdigest()}

    @staticmethod
    def _rank_expression(db: sqlite3.Connection, candidates: list[dict], query: str,
                         terms: list[str], expression: str) -> tuple[str, float]:
        """Layer-bound MATCH for ranking candidates, and the bm25 layer weight.

        Same bound as ``_candidates``: intersect the candidates' layers first
        (layer weight 0.0) where #1111's check proves that keeps the 0.2
        weighted order, else NOT out checkpoints. A NOT'ed or 0-weighted
        phrase adds nothing to a returned row's bm25, so scores are unchanged.
        """
        layers = sorted({row["layer"] for row in candidates})
        fts = db.execute("SELECT sql FROM sqlite_master WHERE name=?", ("adr001_fts",)).fetchone()
        if set(layers) <= set(CANDIDATE_LAYERS) and all(
                _layer_first_fts_safe(fts[0] if fts else None, layer, query, terms)
                for layer in layers):
            return ("layer:(" + " OR ".join(f'"{layer}"' for layer in layers) +
                    ") AND (" + expression + ")"), 0.0
        if "checkpoint" not in layers:
            return "(" + expression + ') NOT layer:"checkpoint"', 0.2
        return expression, 0.2

    def _lexical_middle(self, candidates, query):
        ids = {r["rowid"] for r in candidates}
        terms = re.findall(r"[\w]+", query)
        bm25 = {}
        # A MATCH that already overran its share would only overrun again.
        skip = getattr(getattr(self, '_local', None), 'lexical_unavailable', '')
        if ids and terms and not skip:
            with closing(sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True, timeout=.05)) as db:
                expression = " OR ".join('"' + term + '"' for term in terms)
                expression, weight = self._rank_expression(db, candidates, query, terms, expression)
                found = self._fts_rows(
                    db, "SELECT rowid,bm25(adr001_fts,?,10,1) FROM adr001_fts WHERE adr001_fts MATCH ?",
                    (weight, expression))
                if found is None:
                    self._local.lexical_unavailable = "FTS_BUDGET_EXCEEDED"
                scored = [(score, rowid) for rowid, score in found or () if rowid in ids]
                bm25 = {rowid: rank for rank, (_, rowid) in enumerate(sorted(scored), 1)}
        order = {r['rowid']: i for i, r in enumerate(candidates)}
        lexical = sorted(candidates, key=lambda r: (bm25.get(r['rowid'], float('inf')), order[r['rowid']]))
        return lexical, bm25, order

    def _rank_middle(self, candidates: list[dict], query: str) -> tuple[list[dict], bool]:
        # Read-only lexical adapters do not initialize serving authority.
        if not hasattr(self, '_local'):
            return self._lexical_middle(candidates, query)[0], False
        bc = self._budget_clock()
        now = bc.clock
        # Direct callers receive exactly the same owner check as full retrieval.
        deadline = getattr(self._local, 'deadline', now() + .270)
        with self._vector_pin(deadline) as pin:
            lexical, bm25, order = self._lexical_middle(candidates, query)
            self._local.lexical = lexical
            self._local.reason = self._denial(pin)
            self._local.snapshot = None
            if self._local.reason or not candidates:
                self._local.reason = self._local.reason or 'NO_USABLE_VECTORS'
                return lexical, False
            model = self.serving_model()
            snapshot = self._snapshot(model)
            values = []
            try:
                with closing(self._vector_db(deadline)) as db:
                    for row in self._universe(db, [r['rowid'] for r in candidates]):
                        for table, text, digest in vector_targets_for_row(row['layer'], row['value'], row['body'], model):
                            vector = self._admitted(db, row, table, digest, model, snapshot[3])
                            if vector is not None:
                                values.append((row['rowid'], vector))
            except sqlite3.Error:
                self._local.reason = 'VECTOR_DB_BUSY'
                return lexical, False
            if not values:
                self._local.reason = 'NO_USABLE_VECTORS'
                return lexical, False
            # A single bounded slot prevents hung native inference from growing a queue.
            if not _QUERY_SLOT.acquire(blocking=False):
                self._local.reason = 'VECTOR_BUDGET_EXCEEDED'
                return lexical, False
            completed, output = bc.make_event(), []
            embedder = self.embedder
            def query_work():
                try:
                    value = embedder.embed_kind(query, 'query')
                    registry_for(embedder).observe(value)
                    output.append(value)
                except Exception as exc:
                    output.append(exc)
                finally:
                    _QUERY_SLOT.release()
                    completed.set()
            bc.spawn(query_work)
            if not bc.wait_event(completed, max(0, deadline - now())):
                self._local.reason = self._denial(pin, snapshot) or 'VECTOR_BUDGET_EXCEEDED'
                return lexical, False
            denial = self._denial(pin, snapshot)
            q = None if isinstance(output[0], Exception) else decode(output[0])
            if denial or q is None or len(q) != model.dimension:
                self._local.reason = denial or 'NO_USABLE_VECTORS'
                return lexical, False
            qnorm = math.sqrt(sum(v*v for v in q))
            semantic = {}
            for rowid, vector in values:
                cosine = sum(a*b for a,b in zip(q,vector)) / (qnorm*math.sqrt(sum(v*v for v in vector)))
                semantic[rowid] = max(semantic.get(rowid, -float('inf')), cosine)
            ranks = {rowid: rank for rank,(rowid,_) in enumerate(
                sorted(semantic.items(), key=lambda item: (-item[1],item[0])),1)}
            ranked = sorted(candidates, key=lambda row: (
                -(1/(RRF_K+bm25[row['rowid']]) if row['rowid'] in bm25 else 0)
                -(1/(RRF_K+ranks[row['rowid']]) if row['rowid'] in ranks else 0), order[row['rowid']]))
            denial = self._denial(pin, snapshot)
            if now() >= deadline:
                denial = denial or 'VECTOR_BUDGET_EXCEEDED'
            self._local.reason = denial
            if denial:
                return lexical, False
            with self._publication_guard(pin, snapshot) as denial:
                if not denial:
                    self._local.snapshot = snapshot
                    return ranked, True
                self._local.reason = denial
                return lexical, False

    def _timeout_head(self, scope, state, deadline):
        """Rejoin an immutable head within the original response deadline.

        Use a bounded slot because even opening SQLite can block. Only this
        caller publishes the completed bytes; late validation is discarded.
        """
        bc = self._budget_clock()
        now = bc.clock
        snapshot = state.get('head_snapshot')
        if snapshot is None or now() >= deadline:
            return [], 'unverified', 0
        finished, output = bc.make_event(), []
        if not self._retrieve_slot.acquire(blocking=False):
            return [], 'unverified', 0
        def validate():
            try:
                head = json.loads(snapshot)
                rows = self.effective_rows(head['records'], scope, deadline=deadline)
                # The rowid rejoin only drops genuinely superseded rows. What
                # survives reads as verified only after A01's identity and
                # family-uniqueness proof, under the same deadline.
                if rows:
                    self._rejoin_authority(rows, scope, deadline, threading.Event())
                rendered = json.dumps((rows, 'verified', head['standing_trimmed']),
                                      sort_keys=True, ensure_ascii=False).encode()
                if now() < deadline:
                    output.append(rendered)
            except Exception:
                logger.debug('timeout head could not be verified', exc_info=True)
            finally:
                self._retrieve_slot.release()
                finished.set()
        bc.spawn(validate)
        if (bc.wait_event(finished, max(0, deadline - now())) and output
                and now() < deadline):
            state['head_fallback'] = output[0]
            return json.loads(output[0])
        return [], 'unverified', 0

    def _rejoin_authority(self, rows, scope, deadline, cancel):
        """One read snapshot checks complete identities and full family uniqueness."""
        now = self._budget_clock().clock
        started = now()
        if deadline - started < max(.001, 2 * getattr(self, "_rejoin_ewma", .0005)):
            raise RetrievalBudgetExceeded("rejoin reserve")
        def check():
            if now() >= deadline or cancel.is_set():
                raise RetrievalBudgetExceeded("rejoin deadline")
        receipts = []
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        stat = Path(self.path).stat()
        with closing(sqlite3.connect(uri, uri=True, timeout=max(0, deadline-started))) as db:
            db.set_progress_handler(lambda: now() >= deadline or cancel.is_set(), 1000)
            db.execute("BEGIN")
            snapshot_wall = time.time()
            version = db.execute("PRAGMA user_version").fetchone()[0]
            for captured in rows:
                check()
                heads = self._family_rows(db, captured["key"], layer=captured["layer"])
                matches = [r for r in heads if _canonical_scope_json(_scope_from_json(r[4]))
                           == _canonical_scope_json(MemoryScope(**captured["scope"]))]
                if len(matches) != 1:
                    raise ValueError("NOT_EFFECTIVE")
                row = matches[0]
                expected = json.dumps(captured["value"], sort_keys=True, ensure_ascii=False).encode()
                current = json.dumps(json.loads(row[2]), sort_keys=True, ensure_ascii=False).encode()
                if (row[0] != captured["rowid"] or row[3] != captured["version"]
                        or row[7] != captured.get("incarnation")
                        or len(current) != len(expected)
                        or hashlib.sha256(current).digest() != hashlib.sha256(expected).digest()):
                    raise ValueError("STALE_IDENTITY")
                clause, params = _scope_sql(scope)
                if not db.execute("SELECT 1 FROM adr001_memory m WHERE m.rowid=? AND " + clause,
                                  [row[0], *params]).fetchone():
                    raise ValueError("OUT_OF_SCOPE")
                receipts.append({
                    "db_identity": [stat.st_dev, stat.st_ino, version],
                    "layer": row[8], "logical_key": captured["key"],
                    "canonical_scope_json": row[4], "incarnation": row[7],
                    "revision": row[3], "value_sha256": hashlib.sha256(current).hexdigest(),
                })
            maximum = db.execute("SELECT max(rowid) FROM adr001_memory").fetchone()[0]
            check()
        elapsed = now() - started
        self._rejoin_ewma = .8 * getattr(self, "_rejoin_ewma", elapsed) + .2 * elapsed
        return {"snapshot_txn_started_at": {"monotonic": started, "wall": snapshot_wall},
                "max_rowid_seen": maximum, "identities": receipts}

    def retrieve_ranked(self, scope: MemoryScope, query: str, role: str,
                        k: int, byte_budget: int, *, fallback_marker=None, response_state=None, deadline=None):
        # Isolate all blocking SQLite/native work; late results never mutate the response.
        if not hasattr(self, '_local'):
            self._init_vectors(StorageRole.WORKER)
        bc = self._budget_clock()
        now = bc.clock
        started = now()
        marker = fallback_marker or bc.make_event()
        completed = bc.make_event()
        output = []
        state = response_state if response_state is not None else {}
        deadline = min(started + .295, deadline) if deadline is not None else started + .295
        k, byte_budget = min(96, max(0, k)), min(65536, max(0, byte_budget))
        entered = started < deadline and not marker.is_set() and self._retrieve_slot.acquire(blocking=False)
        if entered:
            def work():
                try:
                    output.append(self._retrieve_ranked_once(scope, query, role, k, byte_budget,
                        max(0, deadline - now()), retry_allowed=False, fallback_marker=marker,
                        response_state=state))
                except Exception:
                    logger.exception('ranked response assembly failed')
                finally:
                    self._retrieve_slot.release()
                    completed.set()
            bc.spawn(work)
        if entered and bc.wait_event(completed, max(0, min(started + .270, deadline - .025) - now())) and output:
            timed_out = False
            result = output[0]
            # Preserve an already rejoined normal head if the outer HTTP task
            # loses its scheduling race after this wrapper has completed.
            # Carry the status of the actual head rejoin; completion alone
            # never verifies the head.
            state['head_fallback'] = json.dumps(
                (result['head'], result['head_verification'], result['standing_trimmed']),
                sort_keys=True, ensure_ascii=False).encode()
        else:
            timed_out = True
            self._record_fallback(marker)
            with self._vector_pin(now() + .001) as pin:
                reason = self._denial(pin) or state.get('vector_unavailable') or 'VECTOR_BUDGET_EXCEEDED'
            rows, verification, standing_trimmed = self._timeout_head(scope, state, deadline)
            rendered = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
            result = dict(head=rows,middle=[],mode='fallback',vector_used=False,
                          head_verification=verification,
                          vector_unavailable=reason,pending_vectors=state.get('pending',0),
                          trimmed_bytes=0,standing_trimmed=standing_trimmed,model_id=self.model_id,
                          head_hash=hashlib.sha256(rendered).hexdigest(),head_bytes=len(rendered),superseded_served=0)
        result.setdefault('contract', 'v6')
        result.setdefault('status', 'PARTIAL' if result['mode'] == 'fallback' else 'COMPLETE')
        result.setdefault('reason', 'deadline' if timed_out else '')
        result.setdefault('as_of', None)
        result.setdefault('omitted', [])
        result.setdefault('standing_overflow', [])
        result['attempt_latency_ms'] = (now() - started) * 1000
        # Timeout receipts retain the dispatcher budget; actual elapsed time is separate.
        result['latency_ms'] = (LATENCY_BUDGET_SECONDS * 1000 if timed_out
                                else result['attempt_latency_ms'])
        if response_state is not None:
            response_state.update(vector_unavailable=result['vector_unavailable'])
        self.last_retrieval_mode = result['mode']
        return result

    def _retrieve_ranked_once(self, scope, query, role, k, byte_budget, budget_seconds, *,
                              retry_allowed=False, fallback_marker=None, response_state=None):
        now = self._budget_clock().clock
        deadline = now() + min(budget_seconds, LATENCY_BUDGET_SECONDS)
        self._local.deadline = deadline - VECTOR_RENDER_RESERVE
        with self._vector_pin(deadline) as pin:
            self._local.response_pin = pin
            self._local.reason = self._denial(pin)
            self._local.snapshot = None
            self._local.lexical = []
            self._local.lexical_unavailable = ''
            try:
                return self._assemble_ranked(scope, query, role, k, byte_budget,
                    min(budget_seconds, LATENCY_BUDGET_SECONDS), retry_allowed=False,
                    fallback_marker=fallback_marker, response_state=response_state)
            finally:
                self._local.response_pin = None
                self._local.lexical_unavailable = ''
                del self._local.deadline

    def _select_middle(self, middle, head, scope, k, byte_budget):
        # Used for both initial vector selection and lexical reselection at the fence.
        overflow_ids = {r['rowid'] for r in head['standing_overflow']}
        middle = head['standing_overflow'] + [r for r in middle if r['rowid'] not in overflow_ids]
        middle = self.effective_rows(middle, scope)
        selected, used, trimmed = [], 0, 0
        emitted = {(r['layer'], r['key']) for r in head['records']}
        for row in middle:
            if len(selected) >= max(0,k):
                break
            if (row['layer'], row['key']) in emitted:
                continue
            size = _bytes(row)
            if used + size <= max(0,byte_budget):
                selected.append(row)
                used += size
                emitted.add((row['layer'], row['key']))
            else:
                trimmed += size
        return selected, trimmed

    def _assemble_ranked(self, scope: MemoryScope, query: str, role: str,
                              k: int, byte_budget: int, budget_seconds: float, *,
                              retry_allowed: bool,
                              fallback_marker: Optional[threading.Event],
                              response_state: Optional[dict]) -> dict:
        now = self._budget_clock().clock
        started = now()
        deadline = started + budget_seconds
        budget_ms = budget_seconds * 1000
        head = self.render_head(scope.project, scope.fleet, deadline=deadline, cancel=fallback_marker)
        if head.get("mode") == "fallback":
            self._record_fallback(fallback_marker)
            result = partial_response(head["reason"], started, model_id=self.model_id, clock=now)
            result.update(head_verification="unverified", vector_used=False,
                          vector_unavailable=self._local.reason or "VECTOR_BUDGET_EXCEEDED")
            return result
        if response_state is not None:
            # Immutable handoff: render-time filtering below must never mutate it.
            response_state['head_snapshot'] = json.dumps(head, sort_keys=True,
                                                         ensure_ascii=False).encode()
        captured_head = list(head["records"])
        captured_middle = []
        candidates = []
        pending = 0
        try:
            if now() >= deadline:
                raise RetrievalBudgetExceeded("head exceeded retrieval budget")
            with closing(sqlite3.connect(self.path, timeout=max(0, deadline - now()))) as db:
                db.set_progress_handler(lambda: now() >= deadline
                                        or (fallback_marker is not None and fallback_marker.is_set()), 1000)
                candidates = self._candidates(db, scope, query)
            if now() >= deadline:
                raise RetrievalBudgetExceeded("candidate lookup exceeded retrieval budget")
            head_ids = {r["rowid"] for r in head["records"]}
            middle = [r for r in candidates if r["rowid"] not in head_ids]
            pending = self._lazy_embed(middle, deadline)
            if response_state is not None:
                response_state["pending"] = pending
            if now() >= deadline:
                raise RetrievalBudgetExceeded("embedding exceeded retrieval budget")
            middle, vector_used = self._rank_middle(middle, query)
            overflow_ids = {r["rowid"] for r in head["standing_overflow"]}
            middle = head["standing_overflow"] + [r for r in middle
                                                    if r["rowid"] not in overflow_ids]
            with self._payload_db(deadline, fallback_marker) as db:
                selected, trimmed = self._fill_middle(
                    db, middle, candidates, head["records"], k, byte_budget, deadline)
            captured_middle = list(selected)
            # Refresh effectiveness at the point of rendering, after ranking.
            selected = self.effective_rows(selected, scope)
            elapsed = (now() - started) * 1000
            if elapsed > budget_ms:
                raise RetrievalBudgetExceeded(f"retrieval exceeded {budget_ms:.0f} ms")
            mode = "hybrid" if vector_used else "lexical_only"
        except Exception as exc:
            if retry_allowed and isinstance(exc, RetrievalBudgetExceeded):
                raise
            logger.warning("memory retrieval fallback: %s: %s", type(exc).__name__, exc)
            self._record_fallback(fallback_marker)
            terms = set(query.lower().replace("-", " ").split())
            try:
                if now() < deadline:
                    with self._payload_db(deadline, fallback_marker) as db:
                        candidates = self._complete(db, candidates)
                candidates = [r for r in candidates if "value" in r]
            except sqlite3.Error:
                # Out of time: answer with the payloads already read.
                candidates = [r for r in candidates if "value" in r]
            selected = [r for r in candidates
                        if r["rowid"] not in {h["rowid"] for h in head["records"]}]
            selected.sort(key=lambda r: _retrieval_rank(
                MemoryRecord(r["layer"], r["key"], r["value"], MemoryScope(**r["scope"])), terms))
            bounded, used = [], 0
            for row in selected:
                if len(bounded) >= max(0, k):
                    break
                size = _bytes(row)
                if used + size <= max(0, byte_budget):
                    bounded.append(row)
                    used += size
            selected = bounded
            trimmed = 0
            mode = "fallback"
            elapsed = (now() - started) * 1000
        # Rejoin every rendered row after ranking, including head rows. A
        # second writer may have superseded one while this call was ranking.
        # Only a successful head rejoin verifies the head; a failed one is
        # typed unverified so no consumer can mistake it for a verified empty.
        head_verification = "verified"
        try:
            head["records"] = self.effective_rows(head["records"], scope)
        except sqlite3.Error as exc:
            logger.warning("memory render-time head effectiveness check failed: %s", exc)
            self._record_fallback(fallback_marker)
            head["records"] = []
            head_verification = "unverified"
            selected = []
            mode = "fallback"
        try:
            selected = self.effective_rows(selected, scope)
        except sqlite3.Error as exc:
            # A middle failure leaves the separately verified head intact.
            logger.warning("memory render-time middle effectiveness check failed: %s", exc)
            self._record_fallback(fallback_marker)
            selected = []
            mode = "fallback"
        denial = self._denial(self._local.response_pin, self._local.snapshot)
        if mode == 'hybrid' and denial:
            selected, trimmed = self._select_middle(self._local.lexical, head, scope, k, byte_budget)
            mode = 'lexical_only'
        self._local.reason = denial or self._local.reason
        if response_state is not None:
            response_state['vector_unavailable'] = self._local.reason
        rendered_head = json.dumps(head["records"], sort_keys=True, ensure_ascii=False).encode()
        head["head_hash"] = hashlib.sha256(rendered_head).hexdigest()
        elapsed = (now() - started) * 1000
        if elapsed > budget_ms and mode != "fallback":
            if retry_allowed:
                raise RetrievalBudgetExceeded(f"render exceeded {budget_ms:.0f} ms")
            self._record_fallback(fallback_marker)
            mode = "fallback"
            selected = []
        result = {"head": head["records"], "middle": selected, "mode": mode,
                "head_verification": head_verification,
                "vector_unavailable": self._local.reason, "vector_used": mode == "hybrid",
                "lexical_unavailable": self._local.lexical_unavailable,
                "pending_vectors": pending, "latency_ms": elapsed,
                "trimmed_bytes": trimmed, "standing_trimmed": head["standing_trimmed"],
                "model_id": self.model_id, "head_hash": head["head_hash"],
                "head_bytes": len(rendered_head), "superseded_served": 0}
        def rejoin(result):
            # SQLite and filesystem work; never called under the publication fence.
            rows = {r['rowid']: r for r in result['middle']}
            rows.update({r['rowid']: r for r in captured_middle})
            captured = captured_head + list(rows.values())
            # A fallback has already set the marker itself, so it no longer
            # signals abandonment; the single deadline still bounds the proof.
            cancel = (fallback_marker if fallback_marker is not None and result['mode'] != 'fallback'
                      else threading.Event())
            try:
                return captured, self._rejoin_authority(captured, scope, deadline, cancel), None
            except Exception as exc:
                return captured, None, exc

        def finalize(result, captured, receipt, exc):
            if exc is not None:
                self._record_fallback(fallback_marker)
                result.update(contract='v6', status='PARTIAL', reason=(
                    'deadline' if isinstance(exc, TimeoutError) else
                    'EFFECTIVE_HEAD_AMBIGUOUS' if isinstance(exc, EffectiveHeadAmbiguous)
                    else str(exc) if str(exc) in {'NOT_EFFECTIVE', 'STALE_IDENTITY', 'OUT_OF_SCOPE'}
                    else 'REJOIN_FAILED'), as_of=None, omitted=[], standing_overflow=[],
                    middle=[], mode='fallback', vector_used=False)
                # An incomplete rejoin, deadline included, proves no head row.
                if result['head']:
                    result.update(head=[], head_verification='unverified')
                if not result['head']:
                    result.update(head_bytes=0, head_hash='')
                return result
            emitted_ids = {r['rowid'] for r in result['head'] + result['middle']}
            receipt['identities'] = [identity for row, identity in zip(captured, receipt['identities'])
                                     if row['rowid'] in emitted_ids]
            result.update(contract='v6', status='PARTIAL' if mode == 'fallback' else 'COMPLETE',
                          reason='REJOIN_FAILED' if mode == 'fallback' else '',
                          as_of=receipt if mode != 'fallback' else None, omitted=[], standing_overflow=[])
            return result

        if mode == 'hybrid':
            # Final rejoin first; the fence then only rechecks epoch, binding
            # and admission in memory before publishing (v6 §4/6).
            joined = rejoin(result)
            if joined[2] is not None:
                return finalize(result, *joined)
            with self._publication_guard(self._local.response_pin, self._local.snapshot) as denial:
                if not denial:
                    return finalize(result, *joined)
            selected, trimmed = self._select_middle(self._local.lexical, head, scope, k, byte_budget)
            result.update(middle=selected, trimmed_bytes=trimmed, mode='lexical_only',
                          vector_used=False, vector_unavailable=denial)
        return finalize(result, *rejoin(result))

def memory_storage_from_env(path: str, *, embedder=_UNSET) -> MemoryStorage:
    if os.getenv("AGENT_CREW_MEMORY_BACKEND", "").strip().lower() == "hybrid":
        return HybridMemoryStorage(path, embedder=embedder)
    return SQLiteMemoryStorage(path)


def backup_daily(path: str, *, keep: int = 7) -> Optional[str]:
    """One SQLite online backup per UTC day; retain the newest seven."""
    source = Path(path)
    if not source.is_file():
        return None
    directory = Path(os.getenv("AGENT_CREW_MEMORY_BACKUP_DIR", str(source.parent / "backups")))
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (source.name + "." + time.strftime("%Y%m%d", time.gmtime()) + ".backup")
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with closing(sqlite3.connect(path)) as original, closing(sqlite3.connect(temporary)) as copy:
            original.backup(copy)
        os.replace(temporary, destination)
    for old in sorted(directory.glob(source.name + ".*.backup"), reverse=True)[keep:]:
        old.unlink()
    return str(destination)


def vector_universe_where_sql():
    return ("m.layer IN ('authoritative','decision','episodic','failure_pattern','procedural') AND "
            + _effective_sql())
