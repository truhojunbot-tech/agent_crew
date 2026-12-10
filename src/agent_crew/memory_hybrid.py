"""A2: FTS5 and local-vector ranking over the one ADR-001 SQLite store."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from array import array
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

from .memory_runtime import (
    MemoryRecord, MemoryScope, MemoryStorage, SQLiteMemoryStorage,
    LAYERS, _layer_first_fts_safe, _logical_revision_key, _scope_from_json,
    _retrieval_rank, procedural_row_servable, procedural_servable_sql,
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
MIDDLE_CANDIDATE_LIMIT = 96
#: Every layer but ``checkpoint`` (#1160). The SQL spells the same set as a
#: literal IN list so the (layer,key,scope) index serves the candidate reads;
#: ``m.layer!='checkpoint'`` could not, and walked every checkpoint row.
CANDIDATE_LAYERS = tuple(sorted(LAYERS - {"checkpoint"}))
_CANDIDATE_LAYER_MATCH = "layer:(" + " OR ".join(f'"{layer}"' for layer in CANDIDATE_LAYERS) + ")"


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


def _row_record(row) -> dict:
    rowid, layer, key, value, scope, version, created = row
    body = json.loads(value)
    return {"rowid": rowid, "layer": layer, "key": _logical_revision_key(key), "value": body,
            "scope": asdict(_scope_from_json(scope)), "version": version,
            "created": created}


def _servable(rows: list[dict]) -> list[dict]:
    """Python authority over the coarse SQL lifecycle prefilter (#716)."""
    return [row for row in rows
            if procedural_row_servable(row["layer"], row["value"], key=row["key"])]


def _bytes(record: dict) -> int:
    return len(json.dumps(record, sort_keys=True, ensure_ascii=False).encode())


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
                 role: StorageRole = StorageRole.WORKER):
        super().__init__(path, busy_timeout_seconds=30.0)
        self.backfill(startup=True)
        self.embedder = configured_embedder() if embedder is _UNSET else embedder
        self.model_id = str(getattr(self.embedder, "model_id", "")) if self.embedder else ""
        self._init_vectors(role)
        self.fallback_count = 0
        self.budget_retry_count = 0
        self._fallback_lock = threading.Lock()
        self.last_retrieval_mode = "lexical_only"

    def _record_fallback(self, marker: Optional[threading.Event] = None) -> None:
        with self._fallback_lock:
            if marker is not None and marker.is_set():
                return
            if marker is not None:
                marker.set()
            self.fallback_count += 1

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
            vector_schema_started = time.perf_counter()
            self._run_migration_once(db, "hybrid_vec_contract_v1", ensure_vector_schema)
            db.commit()
            self._run_migration_once(db, "hybrid_vec_staging_v1", ensure_vector_schema)
            db.commit()
            self.vector_schema_ms = (time.perf_counter() - vector_schema_started)*1000
        self._revision_columns = True

    def effective_rows(self, rows: list[dict], scope: MemoryScope, *, deadline=None) -> list[dict]:
        """Rejoin selected rowids immediately before rendering a response."""
        if not rows:
            return []
        clause, params = _scope_sql(scope)
        ids = [row["rowid"] for row in rows]
        remaining = .05 if deadline is None else max(0, deadline - time.perf_counter())
        with closing(sqlite3.connect(self.path, timeout=min(.05, remaining))) as db:
            if deadline is not None:
                db.set_progress_handler(lambda: int(time.perf_counter() >= deadline), 100)
            effective = {row[0] for row in db.execute(
                "SELECT m.rowid FROM adr001_memory m WHERE m.rowid IN (" +
                ",".join("?" for _ in ids) + ") AND " + clause +
                " AND " + _effective_sql(), [*ids, *params])}
        return _servable([row for row in rows if row["rowid"] in effective])

    def _candidates(self, db: sqlite3.Connection, scope: MemoryScope,
                    query: str = "") -> list[dict]:
        clause, params = _scope_sql(scope)
        prefix = "SELECT m.rowid FROM adr001_memory m "
        # #1160: must equal CANDIDATE_LAYERS (pinned by a test); a literal so
        # the layer index can serve it.
        clause = ("m.layer IN ('authoritative','decision','episodic','failure_pattern',"
                  "'procedural') AND " + clause)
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
            rows = db.execute(
                prefix + "JOIN adr001_fts ON adr001_fts.rowid=m.rowid WHERE " +
                clause + " AND " + _effective_sql() + " AND adr001_fts MATCH ? ORDER BY " +
                ("bm25(adr001_fts,0.0,1.0,1.0)" if layer_first else "bm25(adr001_fts)") +
                " LIMIT ?", [*params, expression, MIDDLE_CANDIDATE_LIMIT],
            ).fetchall()
        if len(rows) < MIDDLE_CANDIDATE_LIMIT:
            seen = {row[0] for row in rows}
            recent = db.execute(prefix + "WHERE " + clause + " AND " + _effective_sql() +
                                " ORDER BY m.created DESC,m.rowid DESC LIMIT ?",
                                [*params, MIDDLE_CANDIDATE_LIMIT]).fetchall()
            rows.extend(row for row in recent if row[0] not in seen)
            rows = rows[:MIDDLE_CANDIDATE_LIMIT]
        # Rank only rowids, then load bounded payloads. IN does not preserve
        # rank order, so reconstruct it explicitly from the first-pass rows.
        ids = [row[0] for row in rows]
        payloads = {row[0]: row for row in db.execute(
            "SELECT rowid,layer,key,value,scope,version,created FROM adr001_memory "
            "WHERE rowid IN (" + ",".join("?" for _ in ids) + ")", ids,
        )} if ids else {}
        result = _servable([_row_record(payloads[rowid]) for rowid in ids
                            if rowid in payloads])
        decisions = {hashlib.sha256(json.dumps(row["value"], sort_keys=True).encode()).hexdigest()
                     for row in result if row["layer"] == "decision"}
        return [row for row in result if row["layer"] != "episodic" or
                hashlib.sha256(json.dumps(row["value"], sort_keys=True).encode()).hexdigest()
                not in decisions]

    def render_head(self, project: str, fleet: str = "") -> dict:
        """Deterministic SQL view used by both dispatch and the HTTP hook."""
        clause, params = _scope_sql(MemoryScope(project=project, fleet=fleet))
        prefix = ("SELECT m.rowid,m.layer,m.key,m.value,m.scope,m.version,m.created "
                  "FROM adr001_memory m WHERE " + clause + " AND " + _effective_sql())
        with closing(sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True, timeout=.05)) as db:
            principles = _servable([_row_record(row) for row in db.execute(
                prefix + " AND m.layer='procedural' AND "
                "(m.key LIKE 'owner_principle:%' OR json_extract(m.value,'$.kind')='owner_principle') "
                "ORDER BY m.key", params)])
            # Standing decisions live in layer='decision' only: its one writer
            # (alfred owner_channel.write_standing_decision) puts them there.
            # Without the layer the kind test ran json_extract on every row in
            # scope, checkpoints included (#1160).
            standing = [_row_record(row) for row in db.execute(
                prefix + " AND m.layer='decision' AND "
                "json_extract(m.value,'$.kind')='standing_decision' "
                "ORDER BY json_extract(m.value,'$.verb'),json_extract(m.value,'$.subject'),"
                "json_extract(m.value,'$.source_message_id')", params)]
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
        if ids and terms:
            with closing(sqlite3.connect(self.path, timeout=.05)) as db:
                expression = " OR ".join('"' + term + '"' for term in terms)
                expression, weight = self._rank_expression(db, candidates, query, terms, expression)
                scored = [(score, rowid) for rowid, score in db.execute(
                    "SELECT rowid,bm25(adr001_fts,?,10,1) FROM adr001_fts WHERE adr001_fts MATCH ?",
                    (weight, expression)) if rowid in ids]
                bm25 = {rowid: rank for rank, (_, rowid) in enumerate(sorted(scored), 1)}
        order = {r['rowid']: i for i, r in enumerate(candidates)}
        lexical = sorted(candidates, key=lambda r: (bm25.get(r['rowid'], float('inf')), order[r['rowid']]))
        return lexical, bm25, order

    def _rank_middle(self, candidates: list[dict], query: str) -> tuple[list[dict], bool]:
        # Direct callers receive exactly the same owner check as full retrieval.
        deadline = getattr(self._local, 'deadline', time.perf_counter() + .270)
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
            completed, output = threading.Event(), []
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
            threading.Thread(target=query_work, daemon=True).start()
            if not completed.wait(max(0, deadline - time.perf_counter())):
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
            if time.perf_counter() >= deadline:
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
        snapshot = state.get('head_snapshot')
        if snapshot is None or time.perf_counter() >= deadline:
            return [], 'unverified', 0
        finished, output = threading.Event(), []
        if not self._retrieve_slot.acquire(blocking=False):
            return [], 'unverified', 0
        def validate():
            try:
                head = json.loads(snapshot)
                rows = self.effective_rows(head['records'], scope, deadline=deadline)
                rendered = json.dumps((rows, 'verified', head['standing_trimmed']),
                                      sort_keys=True, ensure_ascii=False).encode()
                if time.perf_counter() < deadline:
                    output.append(rendered)
            except Exception:
                logger.debug('timeout head could not be verified', exc_info=True)
            finally:
                self._retrieve_slot.release()
                finished.set()
        threading.Thread(target=validate, daemon=True).start()
        if (finished.wait(max(0, deadline-time.perf_counter())) and output
                and time.perf_counter() < deadline):
            state['head_fallback'] = output[0]
            return json.loads(output[0])
        return [], 'unverified', 0

    def retrieve_ranked(self, scope: MemoryScope, query: str, role: str,
                        k: int, byte_budget: int, *, fallback_marker=None, response_state=None):
        # Isolate all blocking SQLite/native work; late results never mutate the response.
        if not hasattr(self, '_local'):
            self._init_vectors(StorageRole.WORKER)
        started = time.perf_counter()
        marker = fallback_marker or threading.Event()
        completed = threading.Event()
        output = []
        state = response_state if response_state is not None else {}
        deadline = started + .295
        entered = self._retrieve_slot.acquire(blocking=False)
        if entered:
            def work():
                try:
                    output.append(self._retrieve_ranked_once(scope, query, role, k, byte_budget,
                        max(0, deadline-time.perf_counter()), retry_allowed=False, fallback_marker=marker,
                        response_state=state))
                except Exception:
                    logger.exception('ranked response assembly failed')
                finally:
                    self._retrieve_slot.release()
                    completed.set()
            threading.Thread(target=work, daemon=True).start()
        if entered and completed.wait(max(0, .270 - (time.perf_counter()-started))) and output:
            result = output[0]
            # Preserve an already rejoined normal head if the outer HTTP task
            # loses its scheduling race after this wrapper has completed.
            # Carry the status of the actual head rejoin; completion alone
            # never verifies the head.
            state['head_fallback'] = json.dumps(
                (result['head'], result['head_verification'], result['standing_trimmed']),
                sort_keys=True, ensure_ascii=False).encode()
        else:
            self._record_fallback(marker)
            with self._vector_pin(time.perf_counter()+.001) as pin:
                reason = self._denial(pin) or state.get('vector_unavailable') or 'VECTOR_BUDGET_EXCEEDED'
            rows, verification, standing_trimmed = self._timeout_head(scope, state, deadline)
            rendered = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
            result = dict(head=rows,middle=[],mode='fallback',vector_used=False,
                          head_verification=verification,
                          vector_unavailable=reason,pending_vectors=state.get('pending',0),
                          trimmed_bytes=0,standing_trimmed=standing_trimmed,model_id=self.model_id,
                          head_hash=hashlib.sha256(rendered).hexdigest(),head_bytes=len(rendered),superseded_served=0)
        result['latency_ms'] = (time.perf_counter()-started)*1000
        result['attempt_latency_ms'] = result['latency_ms']
        if response_state is not None:
            response_state.update(vector_unavailable=result['vector_unavailable'])
        self.last_retrieval_mode = result['mode']
        return result

    def _retrieve_ranked_once(self, scope, query, role, k, byte_budget, budget_seconds, *,
                              retry_allowed=False, fallback_marker=None, response_state=None):
        deadline = time.perf_counter() + min(budget_seconds, LATENCY_BUDGET_SECONDS)
        self._local.deadline = deadline - VECTOR_RENDER_RESERVE
        with self._vector_pin(deadline) as pin:
            self._local.response_pin = pin
            self._local.reason = self._denial(pin)
            self._local.snapshot = None
            self._local.lexical = []
            try:
                return self._assemble_ranked(scope, query, role, k, byte_budget,
                    min(budget_seconds, LATENCY_BUDGET_SECONDS), retry_allowed=False,
                    fallback_marker=fallback_marker, response_state=response_state)
            finally:
                self._local.response_pin = None
                del self._local.deadline

    def _select_middle(self, middle, head, scope, k, byte_budget):
        # Used for both initial vector selection and lexical reselection at the fence.
        overflow_ids = {r['rowid'] for r in head['standing_overflow']}
        middle = head['standing_overflow'] + [r for r in middle if r['rowid'] not in overflow_ids]
        middle = self.effective_rows(middle, scope)
        selected, used, trimmed = [], 0, 0
        emitted = {r['key'] for r in head['records']}
        for row in middle:
            if len(selected) >= max(0,k):
                break
            if row['key'] in emitted:
                continue
            size = _bytes(row)
            if used + size <= max(0,byte_budget):
                selected.append(row)
                used += size
                emitted.add(row['key'])
            else:
                trimmed += size
        return selected, trimmed

    def _assemble_ranked(self, scope: MemoryScope, query: str, role: str,
                              k: int, byte_budget: int, budget_seconds: float, *,
                              retry_allowed: bool,
                              fallback_marker: Optional[threading.Event],
                              response_state: Optional[dict]) -> dict:
        started = time.perf_counter()
        deadline = started + budget_seconds
        budget_ms = budget_seconds * 1000
        head = self.render_head(scope.project, scope.fleet)
        if response_state is not None:
            # Immutable handoff: render-time filtering below must never mutate it.
            response_state['head_snapshot'] = json.dumps(head, sort_keys=True,
                                                         ensure_ascii=False).encode()
        candidates = []
        pending = 0
        try:
            if time.perf_counter() >= deadline:
                raise RetrievalBudgetExceeded("head exceeded retrieval budget")
            with closing(sqlite3.connect(self.path, timeout=.05)) as db:
                candidates = self._candidates(db, scope, query)
            if time.perf_counter() >= deadline:
                raise RetrievalBudgetExceeded("candidate lookup exceeded retrieval budget")
            head_ids = {r["rowid"] for r in head["records"]}
            middle = [r for r in candidates if r["rowid"] not in head_ids]
            pending = self._lazy_embed(middle, deadline)
            if response_state is not None:
                response_state["pending"] = pending
            if time.perf_counter() >= deadline:
                raise RetrievalBudgetExceeded("embedding exceeded retrieval budget")
            middle, vector_used = self._rank_middle(middle, query)
            overflow_ids = {r["rowid"] for r in head["standing_overflow"]}
            middle = head["standing_overflow"] + [r for r in middle
                                                    if r["rowid"] not in overflow_ids]
            selected, used, trimmed = [], 0, 0
            emitted_keys = {r["key"] for r in head["records"]}
            for row in middle:
                if len(selected) >= max(0, k): break
                if row["key"] in emitted_keys:
                    continue
                size = _bytes(row)
                if used + size <= max(0, byte_budget):
                    selected.append(row); used += size; emitted_keys.add(row["key"])
                else:
                    trimmed += size
            # Refresh effectiveness at the point of rendering, after ranking.
            with closing(sqlite3.connect(self.path, timeout=.05)) as db:
                clause, params = _scope_sql(scope)
                ids = [r["rowid"] for r in selected]
                fresh = {row[0] for row in db.execute(
                    "SELECT m.rowid FROM adr001_memory m WHERE m.rowid IN (" +
                    ",".join("?" for _ in ids) + ") AND " + clause +
                    " AND " + _effective_sql(), [*ids, *params],
                )} if ids else set()
            selected = _servable([r for r in selected if r["rowid"] in fresh])
            elapsed = (time.perf_counter() - started) * 1000
            if elapsed > budget_ms:
                raise RetrievalBudgetExceeded(f"retrieval exceeded {budget_ms:.0f} ms")
            mode = "hybrid" if vector_used else "lexical_only"
        except Exception as exc:
            if retry_allowed and isinstance(exc, RetrievalBudgetExceeded):
                raise
            logger.warning("memory retrieval fallback: %s: %s", type(exc).__name__, exc)
            self._record_fallback(fallback_marker)
            terms = set(query.lower().replace("-", " ").split())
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
            elapsed = (time.perf_counter() - started) * 1000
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
        elapsed = (time.perf_counter() - started) * 1000
        if elapsed > budget_ms and mode != "fallback":
            if retry_allowed:
                raise RetrievalBudgetExceeded(f"render exceeded {budget_ms:.0f} ms")
            self._record_fallback(fallback_marker)
            mode = "fallback"
            selected = []
        result = {"head": head["records"], "middle": selected, "mode": mode,
                "head_verification": head_verification,
                "vector_unavailable": self._local.reason, "vector_used": mode == "hybrid",
                "pending_vectors": pending, "latency_ms": elapsed,
                "trimmed_bytes": trimmed, "standing_trimmed": head["standing_trimmed"],
                "model_id": self.model_id, "head_hash": head["head_hash"],
                "head_bytes": len(rendered_head), "superseded_served": 0}
        if mode == 'hybrid':
            with self._publication_guard(self._local.response_pin, self._local.snapshot) as denial:
                if not denial:
                    return result
            selected, trimmed = self._select_middle(self._local.lexical, head, scope, k, byte_budget)
            result.update(middle=selected, trimmed_bytes=trimmed, mode='lexical_only',
                          vector_used=False, vector_unavailable=denial)
        return result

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
