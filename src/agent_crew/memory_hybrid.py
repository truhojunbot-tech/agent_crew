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

logger = logging.getLogger(__name__)
# ADR-001 §9 fixes the retrieval budget at 300 ms; it stays the first-attempt
# budget. #1032: a first attempt that failed *only* by exceeding that budget is
# retried once with a larger budget, so CPU contention alone does not turn a
# correct lookup into a counted fallback. Any other error still fails closed.
LATENCY_BUDGET_SECONDS = 0.300
LATENCY_RETRY_BUDGET_MULTIPLIER = 2.0
LATENCY_RETRY_ATTEMPTS = 1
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
    """A ranked retrieval stage exceeded its wall-clock budget (the only retryable cause)."""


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


class OnnxMiniLMEmbedder:
    """Optional CPU embedder configured by model and tokenizer paths."""

    def __init__(self, model_path: str, tokenizer_path: str, model_id: str):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_id = model_id
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

    def __call__(self, text: str):
        import numpy as np

        encoded = self.tokenizer.encode(text)
        ids = np.asarray([encoded.ids[:256]], dtype=np.int64)
        mask = np.ones_like(ids)
        segments = np.zeros_like(ids)
        feeds = {}
        for input_meta in self.session.get_inputs():
            feeds[input_meta.name] = (mask if "mask" in input_meta.name else
                                      segments if "token_type" in input_meta.name else ids)
        tokens = self.session.run(None, feeds)[0][0]
        return tokens.mean(axis=0).astype(np.float32)


def configured_embedder():
    model = os.getenv("AGENT_CREW_MEMORY_ONNX_PATH", "").strip()
    tokenizer = os.getenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", "").strip()
    if not model or not tokenizer:
        return None
    try:
        return OnnxMiniLMEmbedder(
            model, tokenizer, os.getenv("AGENT_CREW_MEMORY_MODEL_ID", "all-MiniLM-L6-v2"))
    except Exception as exc:
        logger.warning("memory local embedder unavailable: %s: %s", type(exc).__name__, exc)
        return None


class HybridMemoryStorage(SQLiteMemoryStorage, MemoryStorage):
    """Scope in SQLite first; rank only those rowids with FTS5 and cosine."""

    def __init__(self, path: str, *, embedder: Optional[Callable] = None):
        super().__init__(path, busy_timeout_seconds=30.0)
        self.backfill(startup=True)
        self.embedder = embedder if embedder is not None else configured_embedder()
        self.model_id = str(getattr(self.embedder, "model_id", "")) if self.embedder else ""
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
        self._revision_columns = True

    def missing_vector_count(self) -> int:
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT count(*) FROM adr001_memory m LEFT JOIN adr001_vec v "
                              "ON v.rowid=m.rowid WHERE v.rowid IS NULL OR v.vec IS NULL").fetchone()[0]

    def effective_rows(self, rows: list[dict], scope: MemoryScope) -> list[dict]:
        """Rejoin selected rowids immediately before rendering a response."""
        if not rows:
            return []
        clause, params = _scope_sql(scope)
        ids = [row["rowid"] for row in rows]
        with closing(sqlite3.connect(self.path, timeout=.05)) as db:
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
        with closing(sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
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

    def _lazy_embed(self, candidates: list[dict], deadline: float) -> int:
        if self.embedder is None:
            return len(candidates)

        by_id = {r["rowid"]: r for r in candidates}
        with closing(sqlite3.connect(self.path, timeout=.1)) as db:
            rows = db.execute("SELECT m.rowid,f.body,v.model_id,v.content_sha FROM adr001_memory m "
                              "JOIN adr001_fts f ON f.rowid=m.rowid LEFT JOIN adr001_vec v "
                              "ON v.rowid=m.rowid WHERE m.rowid IN (" +
                              ",".join("?" for _ in by_id) + ") ORDER BY m.created DESC,m.rowid DESC",
                              list(by_id)).fetchall() if by_id else []
            missing = [(rowid, body, hashlib.sha256(body.encode()).hexdigest())
                       for rowid, body, model, digest in rows
                       if model != self.model_id or digest != hashlib.sha256(body.encode()).hexdigest()]
        # Compute outside a write transaction; other producers share this DB.
        attempted = 0
        for rowid, body, digest in missing[:min(LAZY_EMBED_LIMIT, LAZY_EMBED_BATCH)]:
            if time.perf_counter() >= deadline:
                break
            attempted += 1
            try:
                vector = array("f", self.embedder(body))
                if not vector or not all(math.isfinite(v) for v in vector):
                    continue
                with closing(sqlite3.connect(self.path, timeout=.1)) as db:
                    db.execute("INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) "
                               "VALUES(?,?,?,?) ON CONFLICT(rowid) DO UPDATE SET "
                               "model_id=excluded.model_id,content_sha=excluded.content_sha,vec=excluded.vec",
                               (rowid, self.model_id, digest, vector.tobytes()))
                    db.commit()
            except Exception as exc:
                logger.warning("memory embed failed rowid=%s: %s", rowid, exc)
        return max(0, len(missing) - attempted)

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

    def _rank_middle(self, candidates: list[dict], query: str) -> tuple[list[dict], bool]:
        import re

        ids = {r["rowid"] for r in candidates}
        if not ids:
            return [], False
        terms = re.findall(r"[\w]+", query)
        bm25 = {}
        with closing(sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if terms:
                expression = " OR ".join('"' + term.replace('"', '') + '"' for term in terms)
                expression, layer_weight = self._rank_expression(db, candidates, query, terms,
                                                                 expression)
                # One MATCH cursor, no rowid bound (#1160). With a rowid IN or
                # '=' constraint FTS5 runs xFilter once per rowid and bm25
                # re-walks every phrase doclist per cursor: seconds on the
                # live checkpoint postings. bm25 is per row over table-wide
                # statistics, so filtering to the candidates here keeps their
                # relative order.
                scored = [(score, rowid) for rowid, score in db.execute(
                    "SELECT rowid,bm25(adr001_fts,?,10,1) FROM adr001_fts WHERE adr001_fts MATCH ?",
                    (layer_weight, expression)) if rowid in ids]
                for _, rowid in sorted(scored):
                    bm25[rowid] = len(bm25) + 1
            vectors = db.execute("SELECT rowid,model_id,content_sha,vec FROM adr001_vec WHERE "
                                 "rowid IN (" + ",".join("?" for _ in ids) + ")", list(ids)).fetchall()
            bodies = {rowid: body for rowid, body in db.execute(
                "SELECT rowid,body FROM adr001_fts WHERE rowid IN (" +
                ",".join("?" for _ in ids) + ")", list(ids))}
        semantic = []
        if self.embedder and vectors:
            q = array("f", self.embedder(query))
            qnorm = math.sqrt(sum(v * v for v in q))
            for rowid, model, digest, blob in vectors:
                body = bodies.get(rowid, "")
                if model != self.model_id or digest != hashlib.sha256(body.encode()).hexdigest():
                    continue
                vector = array("f")
                vector.frombytes(blob)
                if len(vector) != len(q):
                    continue
                denom = qnorm * math.sqrt(sum(v * v for v in vector))
                if denom:
                    semantic.append((rowid, sum(a * b for a, b in zip(q, vector)) / denom))
        semantic.sort(key=lambda item: (-item[1], item[0]))
        vector_rank = {rowid: rank for rank, (rowid, _) in enumerate(semantic, 1)}
        lexical = {r["rowid"]: rank for rank, r in enumerate(candidates, 1)}
        candidates.sort(key=lambda row: (
            -(1 / (RRF_K + bm25[row["rowid"]]) if row["rowid"] in bm25 else 0)
            - (1 / (RRF_K + vector_rank[row["rowid"]]) if row["rowid"] in vector_rank else 0),
            lexical[row["rowid"]]))
        return candidates, bool(vector_rank)

    def retrieve_ranked(self, scope: MemoryScope, query: str, role: str,
                        k: int, byte_budget: int, *,
                        fallback_marker: Optional[threading.Event] = None,
                        response_state: Optional[dict] = None) -> dict:
        """Ranked retrieval with one timeout-only retry (#1032).

        The first attempt runs under the ADR-001 300 ms budget. If it exceeded
        the budget and nothing else went wrong, it is retried once with
        ``LATENCY_RETRY_BUDGET_MULTIPLIER`` times the budget. A non-timeout
        error falls back at once, and a retry that is still too slow falls
        back and is counted, as before.

        Only an in-process caller (no ``fallback_marker``, e.g. the deploy
        gate in alfred/tools/decision_rule_gate.py) gets the retry. A caller
        that passes a marker serves its own fallback on its own deadline (the
        server's 300 ms ``wait_for``); every budget check here fires at or
        after that deadline, so a retried result could never be read and the
        second pass would only burn CPU under the load that caused the
        timeout. Sampling the marker is not enough: the caller sets it from
        its event loop, which may run after this worker reaches the retry
        boundary (review of PR #1074).

        ``latency_ms`` is end to end across attempts, so a slow first attempt
        plus a fast retry is not reported as a sub-budget retrieval for the
        R7 p95; ``attempt_latency_ms`` is the returned attempt's own time.
        """
        started = time.perf_counter()
        budget = LATENCY_BUDGET_SECONDS
        attempts = LATENCY_RETRY_ATTEMPTS if fallback_marker is None else 0
        for attempt in range(attempts + 1):
            try:
                result = self._retrieve_ranked_once(
                    scope, query, role, k, byte_budget, budget,
                    retry_allowed=attempt < attempts, fallback_marker=fallback_marker,
                    response_state=response_state)
            except RetrievalBudgetExceeded as exc:
                # Only raised when retry_allowed; the gate's hand-built store
                # (alfred/tools/decision_rule_gate.py) skips __init__, so the
                # counter may not exist yet.
                self.budget_retry_count = getattr(self, "budget_retry_count", 0) + 1
                next_budget = budget * LATENCY_RETRY_BUDGET_MULTIPLIER
                logger.warning("memory retrieval budget retry %d/%d: %s (budget %.0f ms -> %.0f ms)",
                               attempt + 1, attempts, exc,
                               budget * 1000, next_budget * 1000)
                budget = next_budget
                continue
            result["attempt_latency_ms"] = result["latency_ms"]
            result["latency_ms"] = (time.perf_counter() - started) * 1000
            return result
        raise AssertionError("unreachable: final attempt never raises RetrievalBudgetExceeded")

    def _retrieve_ranked_once(self, scope: MemoryScope, query: str, role: str,
                              k: int, byte_budget: int, budget_seconds: float, *,
                              retry_allowed: bool,
                              fallback_marker: Optional[threading.Event],
                              response_state: Optional[dict]) -> dict:
        started = time.perf_counter()
        deadline = started + budget_seconds
        budget_ms = budget_seconds * 1000
        head = self.render_head(scope.project, scope.fleet)
        if response_state is not None:
            response_state["head"] = head
        candidates = []
        pending = 0
        try:
            if time.perf_counter() >= deadline:
                raise RetrievalBudgetExceeded("head exceeded retrieval budget")
            with closing(sqlite3.connect(self.path)) as db:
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
            with closing(sqlite3.connect(self.path)) as db:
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
        try:
            head["records"] = self.effective_rows(head["records"], scope)
            selected = self.effective_rows(selected, scope)
        except sqlite3.Error as exc:
            logger.warning("memory render-time effectiveness check failed: %s", exc)
            self._record_fallback(fallback_marker)
            head["records"] = []
            selected = []
            mode = "fallback"
        rendered_head = json.dumps(head["records"], sort_keys=True, ensure_ascii=False).encode()
        head["head_hash"] = hashlib.sha256(rendered_head).hexdigest()
        elapsed = (time.perf_counter() - started) * 1000
        if elapsed > budget_ms and mode != "fallback":
            if retry_allowed:
                raise RetrievalBudgetExceeded(f"render exceeded {budget_ms:.0f} ms")
            self._record_fallback(fallback_marker)
            mode = "fallback"
            selected = []
        self.last_retrieval_mode = mode
        return {"head": head["records"], "middle": selected, "mode": mode,
                "pending_vectors": pending, "latency_ms": elapsed,
                "trimmed_bytes": trimmed, "standing_trimmed": head["standing_trimmed"],
                "model_id": self.model_id, "head_hash": head["head_hash"],
                "head_bytes": len(rendered_head), "superseded_served": 0}

def memory_storage_from_env(path: str, *, embedder=None) -> MemoryStorage:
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
