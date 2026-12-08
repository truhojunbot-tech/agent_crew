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
import urllib.request
from array import array
from contextlib import closing
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from .memory_runtime import (
    MemoryRecord, MemoryScope, MemoryStorage, SQLiteMemoryStorage,
    LAYERS, _layer_first_fts_safe, _logical_revision_key,
    _scope_from_json, _retrieval_rank, procedural_row_servable, procedural_servable_sql,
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
#: Every vector write (lazy embed on the retrieve path, backfill) goes through
#: one conditional write that skips a held lock within this timeout (#741).
VECTOR_WRITE_BUSY_TIMEOUT_SECONDS = 0.05
LAZY_EMBED_BUSY_TIMEOUT_SECONDS = VECTOR_WRITE_BUSY_TIMEOUT_SECONDS
#: Backfill re-scans from the newest row until one coverage snapshot shows
#: nothing missing; this bounds the number of scans per run.
BACKFILL_MAX_PASSES = 3
RRF_K = 60
HEAD_PRINCIPLE_BYTES = 3600
HEAD_STANDING_BYTES = 2000
MIDDLE_CANDIDATE_LIMIT = 96
#: Every layer but ``checkpoint`` (#1160). The SQL spells the same set as a
#: literal IN list so the (layer,key,scope) index serves the candidate reads;
#: ``m.layer!='checkpoint'`` could not, and walked every checkpoint row.
CANDIDATE_LAYERS = tuple(sorted(LAYERS - {"checkpoint"}))
#: Vector reads and writes cover the candidate layers only: checkpoints are
#: never vector-ranked, and they are two thirds of the live store (#741).
_VECTOR_LAYER_SQL = ("m.layer IN (" + ",".join(f"'{layer}'" for layer in CANDIDATE_LAYERS) +
                     ")")
_CANDIDATE_LAYER_MATCH = "layer:(" + " OR ".join(f'"{layer}"' for layer in CANDIDATE_LAYERS) + ")"


class RetrievalBudgetExceeded(TimeoutError):
    """A ranked retrieval stage exceeded its wall-clock budget (the only retryable cause)."""


def _body_sql(alias: str) -> str:
    return (f"CASE WHEN {alias}.layer='authoritative' THEN "
            f"COALESCE(json_extract({alias}.value,'$.text'),{alias}.value) || "
            f"COALESCE(' ' || json_extract({alias}.value,'$.gloss_en'),'') "
            f"ELSE {alias}.value END")


def _vector_text(layer: str, raw_value: str, fts_body: str) -> tuple[str, str | None]:
    """Keep the legacy body for ordinary rows; split out a declared gloss."""
    value = json.loads(raw_value)
    gloss = value.get("gloss_en") if isinstance(value, dict) else None
    gloss = gloss.strip() if isinstance(gloss, str) else None
    if not gloss:
        return fts_body, None
    primary = value.get("text") if isinstance(value.get("text"), str) else fts_body
    return primary, gloss


def _embed_kind(embedder: Callable, text: str, kind: str):
    method = getattr(embedder, "embed_kind", None)
    return method(text, kind) if method is not None else embedder(text)


def _content_sha_with_prefix(text: str, prefix: str) -> str:
    return hashlib.sha256((prefix + text).encode()).hexdigest()


def _content_sha(text: str, embedder: Callable | None, kind: str) -> str:
    prefix = str(getattr(embedder, f"{kind}_prefix", ""))
    return _content_sha_with_prefix(text, prefix)


class DimensionState(str, Enum):
    """Typed authority state for retrieval vector dimension (#741)."""
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


class CoverageStatus(str, Enum):
    """Typed status for vector coverage snapshots (#741)."""
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


@dataclass(frozen=True)
class DimensionAuthority:
    """Resolved retrieval-dimension authority for a local embedder (#741)."""
    state: DimensionState
    dimension: Optional[int] = None
    source: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ServingModel:
    """Identity and expected vector shape of the active retrieval model (#741)."""
    model_id: str
    dimension: Optional[int]
    passage_prefix: str = ""
    dimension_state: Optional[DimensionState] = None

    def __post_init__(self) -> None:
        valid_dim = (isinstance(self.dimension, int) and not isinstance(self.dimension, bool)
                     and self.dimension > 0)
        if self.dimension_state is None:
            inferred = (DimensionState.KNOWN if (bool(self.model_id) and valid_dim)
                        else DimensionState.UNKNOWN)
            object.__setattr__(self, "dimension_state", inferred)
        elif self.dimension_state is DimensionState.KNOWN:
            if not (bool(self.model_id) and valid_dim):
                object.__setattr__(self, "dimension_state", DimensionState.UNKNOWN)
        elif self.dimension_state in (DimensionState.UNKNOWN, DimensionState.CONFLICT):
            if self.dimension is not None:
                object.__setattr__(self, "dimension", None)

    @property
    def is_known(self) -> bool:
        return (self.dimension_state == DimensionState.KNOWN and bool(self.model_id) and
                isinstance(self.dimension, int) and not isinstance(self.dimension, bool) and
                self.dimension > 0)

    @property
    def is_conflict(self) -> bool:
        return self.dimension_state == DimensionState.CONFLICT


_MATH_SUMPROD = getattr(math, "sumprod", None)


def _dot(left: array, right: array) -> float:
    if _MATH_SUMPROD is not None:
        return _MATH_SUMPROD(left, right)
    return sum(a * b for a, b in zip(left, right))


def _decode_vector(vec) -> Optional[array]:
    """Decode a stored BLOB or float sequence to float32 array, or None if invalid."""
    if vec is None:
        return None
    if isinstance(vec, array):
        if vec.typecode == "f":
            return vec
        try:
            return array("f", vec)
        except (TypeError, ValueError, OverflowError):
            return None
    if isinstance(vec, (bytes, bytearray, memoryview)):
        raw = bytes(vec)
        if not raw or len(raw) % 4 != 0:
            return None
        decoded = array("f")
        decoded.frombytes(raw)
        return decoded
    if isinstance(vec, (str, dict)):
        return None
    try:
        return array("f", vec)
    except (TypeError, ValueError, OverflowError):
        return None


def _vector_norm(vec: array) -> Optional[float]:
    """Finite positive L2 norm of a float32 array, or None if zero/NaN/inf."""
    if not vec:
        return None
    total = _dot(vec, vec)
    if not math.isfinite(total) or total <= 0.0:
        return None
    norm = math.sqrt(total)
    return norm if math.isfinite(norm) and norm > 0.0 else None


def _parse_usable_vector(row, serving_model: Optional[ServingModel],
                         *, expected_sha: Optional[str] = None) -> Optional[tuple[array, float]]:
    """Core predicate: return ``(array('f'), l2_norm)`` iff row is usable for serving_model."""
    if serving_model is None or not serving_model.is_known:
        return None
    if isinstance(row, dict):
        model_id = row.get("model_id")
        content_sha = row.get("content_sha")
        vec = row.get("vec")
        if expected_sha is None:
            expected_sha = row.get("expected_sha")
    elif isinstance(row, tuple) and len(row) == 3:
        model_id, content_sha, vec = row
    elif isinstance(row, tuple) and len(row) == 4:
        model_id, content_sha, vec, row_expected_sha = row
        if expected_sha is None:
            expected_sha = row_expected_sha
    else:
        return None
    if model_id != serving_model.model_id:
        return None
    if expected_sha is not None and content_sha != expected_sha:
        return None
    decoded = _decode_vector(vec)
    if decoded is None or len(decoded) != serving_model.dimension:
        return None
    norm = _vector_norm(decoded)
    if norm is None:
        return None
    return decoded, norm


def usable_vector(row, serving_model: Optional[ServingModel],
                  *, expected_sha: Optional[str] = None) -> bool:
    """Single contract for every adr001_vec / adr001_vec_gloss writer, coverage and ranking (#741).

    True iff:
    - serving_model has a known non-empty retrieval model_id and positive int dimension,
    - row model_id == serving_model.model_id,
    - row content_sha == expected_sha (when expected_sha is provided),
    - row vec is NOT NULL and decodes cleanly to float32 of length == serving_model.dimension,
    - all components are finite (no NaN / +/-inf),
    - L2 norm is finite and strictly > 0.
    """
    return _parse_usable_vector(row, serving_model, expected_sha=expected_sha) is not None


def _onnx_output_dimension(session) -> Optional[int]:
    """Read static output embedding dimension from an ONNX session without inference."""
    get_outputs = getattr(session, "get_outputs", None)
    if get_outputs is None:
        return None
    outputs = get_outputs() or []
    if not outputs:
        return None
    shape = getattr(outputs[0], "shape", None)
    if not shape or isinstance(shape, (str, bytes, dict)):
        return None
    try:
        last = shape[-1]
    except (TypeError, IndexError):
        return None
    if isinstance(last, int) and not isinstance(last, bool) and last > 0:
        return last
    return None


def resolve_local_dimension_metadata(embedder) -> DimensionAuthority:
    """Single TRUSTED_LOCAL_METADATA authority for a local retrieval embedder (#741).

    ``EndpointEmbedder`` is never trusted as retrieval metadata: its dimension
    comes from ``AGENT_CREW_MEMORY_EMBED_DIM`` (endpoint writer config only).
    Conflicting declared dimensions (across attributes or against static ONNX
    session output metadata) return typed ``DimensionState.CONFLICT`` — never
    collapsed into ``DimensionState.UNKNOWN``.
    """
    if embedder is None or isinstance(embedder, EndpointEmbedder):
        return DimensionAuthority(DimensionState.UNKNOWN, None, "", "NO_SERVING_MODEL")
    dims: set[int] = set()
    invalid_declared = False
    for attr in ("dimension", "embedding_dim", "dim"):
        val = getattr(embedder, attr, None)
        if val is None:
            continue
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            dims.add(val)
        else:
            invalid_declared = True
    session = getattr(embedder, "session", None)
    if session is not None:
        onnx_dim = _onnx_output_dimension(session)
        if onnx_dim is not None:
            dims.add(onnx_dim)
    if len(dims) > 1 or (invalid_declared and dims):
        return DimensionAuthority(DimensionState.CONFLICT, None, "", "CONFLICTING_DIMENSION")
    if invalid_declared or not dims:
        return DimensionAuthority(DimensionState.UNKNOWN, None, "", "UNKNOWN_DIMENSION")
    return DimensionAuthority(
        DimensionState.KNOWN, next(iter(dims)), "TRUSTED_LOCAL_METADATA", ""
    )


def validate_local_output_dimension(embedder, raw_vec) -> DimensionAuthority:
    """Single VALIDATED_LOCAL_OUTPUT authority from a live local embedder output (#741).

    - Rejects stored BLOB types (``bytes``/``bytearray``/``memoryview``) so a
      stored BLOB can never become a dimension authority.
    - Preserves ``DimensionState.CONFLICT`` (never heals a metadata conflict).
    - Rejects ``EndpointEmbedder`` and non-finite / zero-norm / empty outputs.
    - Returns ``DimensionState.CONFLICT`` if trusted local metadata disagrees
      with the actual live output dimension.
    """
    if isinstance(raw_vec, (bytes, bytearray, memoryview)):
        return DimensionAuthority(DimensionState.UNKNOWN, None, "", "STORED_BLOB_FORBIDDEN")
    metadata = resolve_local_dimension_metadata(embedder)
    if embedder is None or isinstance(embedder, EndpointEmbedder):
        return DimensionAuthority(DimensionState.UNKNOWN, None, "", "NO_SERVING_MODEL")
    if metadata.state == DimensionState.CONFLICT:
        return metadata
    decoded = _decode_vector(raw_vec)
    if decoded is None or not decoded or _vector_norm(decoded) is None:
        return DimensionAuthority(DimensionState.UNKNOWN, None, "", "UNKNOWN_DIMENSION")
    actual_dim = len(decoded)
    if metadata.state == DimensionState.KNOWN:
        if actual_dim != metadata.dimension:
            return DimensionAuthority(DimensionState.CONFLICT, None, "", "CONFLICTING_DIMENSION")
        return metadata
    return DimensionAuthority(DimensionState.KNOWN, actual_dim, "VALIDATED_LOCAL_OUTPUT", "")


def probe_local_serving_model(
    embedder,
    model_id: str,
    probe_text: str = "probe",
    *,
    storage: Optional["HybridMemoryStorage"] = None,
) -> tuple[ServingModel, Optional[tuple[array, float]], str]:
    """Resolve and probe a local embedder through the single dimension authority (#741).

    Returns ``(serving_model, parsed_probe_query, reason)``:
    - Preserves ``CONFLICT`` vs ``UNKNOWN`` as distinct typed states.
    - Runs one live local query probe (without mutating ``embedder.timings_ms``)
      to verify actual ranking usability and establish dimension when local
      metadata is symbolic/undeclared.
    - Never reads or infers dimension from any stored BLOB.
    """
    if embedder is None or isinstance(embedder, EndpointEmbedder) or not model_id:
        return (
            ServingModel(model_id="", dimension=None, dimension_state=DimensionState.UNKNOWN),
            None,
            "NO_SERVING_MODEL",
        )
    prefix = str(getattr(embedder, "passage_prefix", "") or "")
    metadata = resolve_local_dimension_metadata(embedder)
    if metadata.state == DimensionState.CONFLICT:
        return (
            ServingModel(
                model_id=model_id,
                dimension=None,
                passage_prefix=prefix,
                dimension_state=DimensionState.CONFLICT,
            ),
            None,
            metadata.reason or "CONFLICTING_DIMENSION",
        )
    timings = getattr(embedder, "timings_ms", None)
    prior_timings_len = len(timings) if isinstance(timings, list) else None
    try:
        probe_vec = _embed_kind(embedder, probe_text, "query")
    except Exception:
        return (
            ServingModel(
                model_id=model_id,
                dimension=None,
                passage_prefix=prefix,
                dimension_state=DimensionState.UNKNOWN,
            ),
            None,
            "PROBE_FAILED",
        )
    finally:
        if isinstance(timings, list) and prior_timings_len is not None:
            del timings[prior_timings_len:]

    probe_auth = validate_local_output_dimension(embedder, probe_vec)
    if probe_auth.state == DimensionState.CONFLICT:
        return (
            ServingModel(
                model_id=model_id,
                dimension=None,
                passage_prefix=prefix,
                dimension_state=DimensionState.CONFLICT,
            ),
            None,
            probe_auth.reason or "CONFLICTING_DIMENSION",
        )
    if probe_auth.state != DimensionState.KNOWN or probe_auth.dimension is None:
        return (
            ServingModel(
                model_id=model_id,
                dimension=None,
                passage_prefix=prefix,
                dimension_state=DimensionState.UNKNOWN,
            ),
            None,
            probe_auth.reason or "UNKNOWN_DIMENSION",
        )
    serving = ServingModel(
        model_id=model_id,
        dimension=probe_auth.dimension,
        passage_prefix=prefix,
        dimension_state=DimensionState.KNOWN,
    )
    q_parsed = _parse_usable_vector((model_id, None, probe_vec), serving)
    if q_parsed is None:
        return (
            ServingModel(
                model_id=model_id,
                dimension=None,
                passage_prefix=prefix,
                dimension_state=DimensionState.UNKNOWN,
            ),
            None,
            "UNUSABLE_PROBE",
        )
    if storage is not None:
        storage._observe_dimension_if_needed(embedder, probe_vec)
    return serving, q_parsed, ""


def configured_embed_dimension() -> Optional[int]:
    """Optional positive integer dimension from AGENT_CREW_MEMORY_EMBED_DIM.

    Describes the endpoint writer (``EndpointEmbedder``) ONLY and must never
    set or infer the retrieval (``serving_model``) dimension (#741).
    """
    raw = os.getenv("AGENT_CREW_MEMORY_EMBED_DIM", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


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
    ensure_gloss_schema(db)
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
        db.execute(_FTS_AI_SQL)
        db.execute(_FTS_AU_SQL)


def ensure_gloss_schema(db: sqlite3.Connection) -> None:
    """Gloss vector table and its own triggers (#741); DDL only, no scan.

    Separate from ensure_index_schema so a store already migrated by
    hybrid_index_v1 gains it without that migration's full-table passes, and
    separate triggers so the FTS trigger definitions stay unchanged: a changed
    one rebuilds the whole FTS index (> 9.5 min on the 4.4 GB live store).
    """
    db.execute("CREATE TABLE IF NOT EXISTS adr001_vec_gloss "
               "(rowid INTEGER PRIMARY KEY, model_id TEXT, content_sha TEXT, vec BLOB)")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_vec_gloss_ad
        AFTER DELETE ON adr001_memory BEGIN
        DELETE FROM adr001_vec_gloss WHERE rowid=old.rowid;
      END;""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_vec_gloss_au
        AFTER UPDATE OF value ON adr001_memory BEGIN
        DELETE FROM adr001_vec_gloss WHERE rowid=new.rowid;
      END;""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS adr001_vec_gloss_effectiveness_au
        AFTER UPDATE OF superseded_by,invalidated_at ON adr001_memory BEGIN
        DELETE FROM adr001_vec_gloss WHERE rowid=new.rowid;
      END;""")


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


def onnx_threads() -> int:
    """ORT pool size per process; every crew process loads its own session."""
    try:
        return max(1, int(os.getenv("AGENT_CREW_MEMORY_ONNX_THREADS", "1")))
    except ValueError:
        return 1


def pin_native_thread_pools() -> None:
    """Size BLAS/OpenMP pools before numpy's first import in this process.

    numpy's OpenBLAS starts one thread per core on import, so the ORT pin alone
    still left an embedder process at 16 OS threads on a 16-core host (#741).
    Has no effect once numpy is loaded; an explicit operator setting wins.
    """
    threads = str(onnx_threads())
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, threads)


def onnx_session_options(ort):
    # ORT defaults to one intra-op thread per core. With 13+ crew processes on
    # 16 cores that is a 16-thread pool each; pin it (#741).
    options = ort.SessionOptions()
    options.intra_op_num_threads = onnx_threads()
    options.inter_op_num_threads = onnx_threads()
    return options


class OnnxMiniLMEmbedder:
    """Optional CPU embedder configured by model and tokenizer paths."""

    def __init__(self, model_path: str, tokenizer_path: str, model_id: str,
                 *, query_prefix: str = "", passage_prefix: str = ""):
        pin_native_thread_pools()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_id = model_id
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.session = ort.InferenceSession(model_path, sess_options=onnx_session_options(ort),
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        # Trusted local ONNX static output shape only; never fall back to
        # AGENT_CREW_MEMORY_EMBED_DIM (which describes the endpoint writer only).
        self.dimension = _onnx_output_dimension(self.session)

    def __call__(self, text: str):
        return self.embed_kind(text, "passage")

    def embed_kind(self, text: str, kind: str):
        import numpy as np

        encoded = self.tokenizer.encode(getattr(self, f"{kind}_prefix") + text)
        ids = np.asarray([encoded.ids[:256]], dtype=np.int64)
        mask = np.asarray([getattr(encoded, "attention_mask", [1] * len(encoded.ids))[:256]],
                          dtype=np.int64)
        segments = np.zeros_like(ids)
        feeds = {}
        for input_meta in self.session.get_inputs():
            feeds[input_meta.name] = (mask if "mask" in input_meta.name else
                                      segments if "token_type" in input_meta.name else ids)
        tokens = self.session.run(None, feeds)[0][0]
        pooled = (tokens * mask[0, :, None]).sum(axis=0) / max(1, int(mask.sum()))
        norm = np.linalg.norm(pooled)
        return (pooled / norm if norm else pooled).astype(np.float32)


#: Last configured_embedder() failure, surfaced on /health: a configured but
#: broken embedder otherwise serves lexical_only with only a log warning.
EMBEDDER_INIT_ERROR = ""
VECTOR_STATUS_TTL_SECONDS = 60.0


#: One local session per process and configuration. Result capture opens a
#: store per result; loading the model each time would cost seconds and a fresh
#: thread pool per capture (#741). A failed load is cached too, so a broken
#: model is tried once, not on every write.
_LOCAL_EMBEDDERS: dict[tuple, object] = {}
_LOCAL_EMBEDDERS_LOCK = threading.Lock()


def configured_embedder():
    model = os.getenv("AGENT_CREW_MEMORY_ONNX_PATH", "").strip()
    tokenizer = os.getenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", "").strip()
    if not model or not tokenizer:
        return None
    model_id = os.getenv("AGENT_CREW_MEMORY_MODEL_ID", "").strip() or "all-MiniLM-L6-v2"
    query_prefix = os.getenv("AGENT_CREW_MEMORY_QUERY_PREFIX", "")
    passage_prefix = os.getenv("AGENT_CREW_MEMORY_PASSAGE_PREFIX", "")
    key = (id(OnnxMiniLMEmbedder), model, tokenizer, model_id, query_prefix, passage_prefix)
    with _LOCAL_EMBEDDERS_LOCK:
        if key in _LOCAL_EMBEDDERS:
            return _LOCAL_EMBEDDERS[key]
        try:
            embedder = OnnxMiniLMEmbedder(model, tokenizer, model_id,
                                          query_prefix=query_prefix,
                                          passage_prefix=passage_prefix)
        except Exception as exc:
            global EMBEDDER_INIT_ERROR
            EMBEDDER_INIT_ERROR = f"{type(exc).__name__}: {exc}"
            logger.warning("memory local embedder unavailable: %s", EMBEDDER_INIT_ERROR)
            embedder = None
        _LOCAL_EMBEDDERS[key] = embedder
        return embedder


class EndpointEmbedder:
    """Embed through an explicitly configured serving endpoint."""

    def __init__(self, endpoint: str, model_id: str, timeout_seconds: float = 30.0,
                 *, query_prefix: str = "", passage_prefix: str = "",
                 dimension: Optional[int] = None):
        self.endpoint = endpoint
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.dimension = (dimension if isinstance(dimension, int) and not isinstance(dimension, bool)
                          and dimension > 0 else None)

    def __call__(self, text: str):
        return self.embed_kind(text, "passage")

    def embed_kind(self, text: str, kind: str):
        payload = json.dumps({"model": self.model_id,
                              "input": getattr(self, f"{kind}_prefix") + text}).encode()
        request = urllib.request.Request(self.endpoint, data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            result = json.load(response)
        vectors = result.get("embeddings")
        return vectors[0] if vectors else result["embedding"]


def configured_write_embedder():
    """The backfill's embedder: a dedicated endpoint when configured, else the
    process's local session (an ONNX-only rollout has no endpoint). No write
    API calls it; only backfill_vectors does (#741).
    """
    endpoint = os.getenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "").strip()
    model_id = os.getenv("AGENT_CREW_MEMORY_MODEL_ID", "").strip()
    if not endpoint:
        return configured_embedder()
    if not model_id:
        return None
    if not endpoint.startswith(("http://", "https://")):
        logger.warning("memory embed endpoint must be an HTTP URL")
        return None
    return EndpointEmbedder(endpoint, model_id,
                            query_prefix=os.getenv("AGENT_CREW_MEMORY_QUERY_PREFIX", ""),
                            passage_prefix=os.getenv("AGENT_CREW_MEMORY_PASSAGE_PREFIX", ""),
                            dimension=configured_embed_dimension())


_UNSET = object()


class HybridMemoryStorage(SQLiteMemoryStorage, MemoryStorage):
    """Scope in SQLite first; rank only those rowids with FTS5 and cosine."""

    def __init__(self, path: str, *, embedder: Any = _UNSET,
                 write_embedder: Any = _UNSET):
        super().__init__(path, busy_timeout_seconds=30.0)
        self.backfill(startup=True)
        if write_embedder is _UNSET:
            self.write_embedder = (embedder if embedder not in (_UNSET, None)
                                   else configured_write_embedder())
            # The endpoint can wait 30 seconds; only local embedders may run in
            # the 300 ms retrieval path. Explicit test embedders serve both paths.
            self.embedder = (embedder if embedder not in (_UNSET, None)
                             else configured_embedder())
        else:
            self.write_embedder = write_embedder
            self.embedder = configured_embedder() if embedder is _UNSET else embedder
        self.model_id = str(getattr(self.write_embedder or self.embedder,
                                    "model_id", ""))
        self._retrieval_model_id_override: Optional[str] = None
        self._observed_embedder: object = None
        self._observed_model_id: str = ""
        self._observed_dimension: Optional[int] = None
        self.last_backfill_stats = {"failed": 0, "remaining": None}
        self.fallback_count = 0
        self.budget_retry_count = 0
        self.lazy_embed_skipped_locked = 0
        self.lazy_embed_stats = {"embedded": 0, "skipped_stale": 0, "skipped_locked": 0,
                                 "skipped_unusable": 0}
        self._fallback_lock = threading.Lock()
        self.last_retrieval_mode = "lexical_only"

    @property
    def retrieval_model_id(self) -> str:
        override = getattr(self, "_retrieval_model_id_override", None)
        if override is not None:
            return override
        if isinstance(self.embedder, EndpointEmbedder):
            return ""
        return str(getattr(self.embedder, "model_id", "") or "")

    @retrieval_model_id.setter
    def retrieval_model_id(self, value: str) -> None:
        self._retrieval_model_id_override = str(value or "")

    def serving_model(self) -> ServingModel:
        """The active retrieval model's identity and expected vector dimension (#741).

        Retrieval identity (model_id and dimension) comes ONLY from trusted local
        metadata or a validated actual local output of ``self.embedder``.
        ``AGENT_CREW_MEMORY_EMBED_DIM`` and ``EndpointEmbedder`` never set it.
        Conflict and unknown remain distinct typed ``DimensionState`` values.
        """
        embedder = self.embedder
        if embedder is None or isinstance(embedder, EndpointEmbedder):
            return ServingModel(model_id="", dimension=None, passage_prefix="",
                                dimension_state=DimensionState.UNKNOWN)
        model_id = self.retrieval_model_id
        if not model_id:
            return ServingModel(model_id="", dimension=None, passage_prefix="",
                                dimension_state=DimensionState.UNKNOWN)
        prefix = str(getattr(embedder, "passage_prefix", "") or "")
        auth = resolve_local_dimension_metadata(embedder)
        if auth.state == DimensionState.CONFLICT:
            return ServingModel(model_id=model_id, dimension=None, passage_prefix=prefix,
                                dimension_state=DimensionState.CONFLICT)
        if auth.state == DimensionState.KNOWN:
            return ServingModel(model_id=model_id, dimension=auth.dimension,
                                passage_prefix=prefix, dimension_state=DimensionState.KNOWN)
        if (getattr(self, "_observed_embedder", None) is embedder and
                getattr(self, "_observed_model_id", None) == model_id):
            observed_dim = getattr(self, "_observed_dimension", None)
            if isinstance(observed_dim, int) and not isinstance(observed_dim, bool) and observed_dim > 0:
                return ServingModel(model_id=model_id, dimension=observed_dim,
                                    passage_prefix=prefix, dimension_state=DimensionState.KNOWN)
        return ServingModel(model_id=model_id, dimension=None, passage_prefix=prefix,
                            dimension_state=DimensionState.UNKNOWN)

    def _observe_dimension_if_needed(self, embedder: Callable | None, raw_vec) -> ServingModel:
        """Record dimension from self.embedder's first valid local output when undeclared."""
        serving = self.serving_model()
        if (serving.dimension_state != DimensionState.UNKNOWN or
                embedder is not self.embedder or
                embedder is None or isinstance(embedder, EndpointEmbedder) or
                not serving.model_id):
            return serving
        auth = validate_local_output_dimension(embedder, raw_vec)
        if auth.state != DimensionState.KNOWN or auth.dimension is None:
            return serving
        self._observed_embedder = embedder
        self._observed_model_id = serving.model_id
        self._observed_dimension = auth.dimension
        return self.serving_model()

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
                if db.in_transaction:
                    db.commit()
                self._run_migration_once(db, "hybrid_vec_gloss_v1", ensure_gloss_schema)
            else:
                # Explicit maintenance may still repair/rebuild the indexes.
                db.execute("BEGIN IMMEDIATE")
                ensure_index_schema(db)
            db.commit()
        self._revision_columns = True

    # No write API is overridden: put, put_many, put_many_shadow (and its
    # _append_revision) and compare_and_set are SQLiteMemoryStorage's, so a
    # write costs exactly what it costs on main. Vectors come from the bounded
    # retrieval-time lazy embed and from the incremental backfill_vectors run
    # (scripts/backfill_memory_vectors.py), never from a writer's thread (#741).

    def vector_status(self) -> dict:
        """Embedder identity and vector coverage for /health (#741).

        ``vec_rows`` is the covered count of ``vector_coverage()`` (vectors of
        the current model whose content hash matches the row), not a raw
        adr001_vec row count. Cached for ``VECTOR_STATUS_TTL_SECONDS``: the
        snapshot reads every effective candidate row.
        """
        now = time.monotonic()
        cached = getattr(self, "_vector_status_cache", None)
        if cached is None or now - cached[0] >= VECTOR_STATUS_TTL_SECONDS:
            try:
                coverage = self.vector_coverage(read_only=True)
            except sqlite3.Error as exc:
                logger.warning("memory vector coverage failed: %s", exc)
                coverage = None
            cached = (now, coverage)
            self._vector_status_cache = cached
        coverage = cached[1]
        known = bool(coverage) and coverage.get("status") == CoverageStatus.KNOWN
        return {"model_id": self.retrieval_model_id,
                "write_model_id": str(getattr(self, "model_id", "") or ""),
                "vec_rows": coverage["covered"] if known else None,
                "coverage": coverage, "embedder_error": EMBEDDER_INIT_ERROR,
                "lazy_embed_skipped_locked": getattr(self, "lazy_embed_skipped_locked", 0)}

    def vector_coverage(self, *, read_only: bool = False, timeout: float = .1) -> dict:
        """One read-transaction SELECT over the vector-ranked rows (#741).

        Denominator: a primary vector per effective row in CANDIDATE_LAYERS,
        plus a gloss vector per such row that declares one. Covered: those
        passing ``usable_vector`` for the active retrieval ``serving_model()``
        (same predicate as ``_rank_middle``). Returns typed ``CONFLICT`` when
        local dimension metadata conflicts and typed ``UNKNOWN`` if the
        expected retrieval model or dimension cannot be determined.
        """
        serving = self.serving_model()
        as_of = time.time()
        if serving.is_conflict:
            return {"status": CoverageStatus.CONFLICT, "reason": "CONFLICTING_DIMENSION",
                    "model_id": serving.model_id, "dimension": None,
                    "as_of": as_of, "effective_rows": None, "targets": None,
                    "covered": None, "missing": None}
        if not serving.is_known:
            reason = "NO_SERVING_MODEL" if not serving.model_id else "UNKNOWN_DIMENSION"
            return {"status": CoverageStatus.UNKNOWN, "reason": reason,
                    "model_id": serving.model_id, "dimension": None,
                    "as_of": as_of, "effective_rows": None, "targets": None,
                    "covered": None, "missing": None}

        def digest(layer, value, body, kind):
            texts = _vector_text(layer, value, body)
            text = texts[0] if kind == "primary" else texts[1]
            return None if text is None else _content_sha_with_prefix(text, serving.passage_prefix)

        def is_usable(model_id, content_sha, vec, expected_sha):
            if expected_sha is None:
                return 0
            return int(usable_vector((model_id, content_sha, vec), serving,
                                     expected_sha=expected_sha))

        target = (Path(self.path).resolve().as_uri() + "?mode=ro", True) if read_only \
            else (self.path, False)
        with closing(sqlite3.connect(target[0], uri=target[1], timeout=timeout)) as db:
            db.create_function("adr001_vec_digest", 4, digest, deterministic=True)
            db.create_function("adr001_usable_vec", 4, is_usable, deterministic=True)
            db.execute("BEGIN")
            rows, glossed, primary, gloss = db.execute(
                "SELECT count(*),count(t.gsha),"
                "total(adr001_usable_vec(v.model_id,v.content_sha,v.vec,t.psha)),"
                "total(adr001_usable_vec(g.model_id,g.content_sha,g.vec,t.gsha)) FROM ("
                "SELECT m.rowid AS rowid,"
                "adr001_vec_digest(m.layer,m.value,f.body,'primary') AS psha,"
                "adr001_vec_digest(m.layer,m.value,f.body,'gloss') AS gsha "
                "FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid WHERE " +
                _VECTOR_LAYER_SQL + " AND " + _effective_sql() + ") t "
                "LEFT JOIN adr001_vec v ON v.rowid=t.rowid "
                "LEFT JOIN adr001_vec_gloss g ON g.rowid=t.rowid").fetchone()
            db.rollback()
        targets = rows + glossed
        covered = int(primary + gloss)
        return {"status": CoverageStatus.KNOWN, "reason": "",
                "model_id": serving.model_id, "dimension": serving.dimension,
                "as_of": as_of, "effective_rows": rows,
                "targets": targets, "covered": covered, "missing": targets - covered}

    def _stale_targets(self, layer: str, raw_value: str, fts_body: str,
                       vec: tuple, gloss_vec: tuple,
                       serving: Optional[ServingModel] = None) -> tuple[str, str | None, list]:
        """(primary, gloss, [(table, text)]) whose stored vector fails usable_vector."""
        body, gloss = _vector_text(layer, raw_value, fts_body)
        target_model = serving if serving is not None else self.serving_model()
        stale = []
        for table, text, row in (("adr001_vec", body, vec),
                                 ("adr001_vec_gloss", gloss, gloss_vec)):
            if text is None:
                continue
            expected_sha = _content_sha_with_prefix(text, target_model.passage_prefix)
            if not usable_vector(row, target_model, expected_sha=expected_sha):
                stale.append((table, text))
        return body, gloss, stale

    def backfill_vectors(self, *, limit: Optional[int] = None, batch_size: int = 32,
                         max_seconds: Optional[float] = None,
                         busy_timeout_seconds: float = 1.0,
                         max_passes: int = BACKFILL_MAX_PASSES) -> int:
        """Incrementally embed effective candidate rows with a missing/unusable vector.

        Each pass scans newest rows first, so revisions appended by
        _append_revision (a new ``<key>@v<n>-<uuid>`` row) are reached before
        the historical backlog. Inference runs outside any transaction; each
        batch then goes through ``_write_vectors_if_current``. After a pass the
        run takes one ``vector_coverage()`` snapshot: it is finished only when
        that snapshot is KNOWN and shows 0 missing. Otherwise it starts another
        pass (rows appended during inference sit above the descending cursor),
        up to ``max_passes`` and while ``max_seconds`` and ``limit`` allow and
        the last pass wrote or stale-skipped something. A held lock ends the run.

        ``last_backfill_stats``: ``stale_scanned`` counts stale vectors seen
        across passes (not a completion claim); ``remaining`` and ``coverage``
        come from the final snapshot (None if it could not be read or UNKNOWN).
        Returns the number of rows embedded.
        """
        stats: dict = {"embedded": 0, "skipped_locked": 0, "skipped_stale": 0,
                       "skipped_unusable": 0, "failed": 0, "stale_scanned": 0,
                       "passes": 0, "finished": False, "remaining": None, "coverage": None}
        self.last_backfill_stats = stats
        if self.write_embedder is None:
            return 0
        if batch_size < 1 or (limit is not None and limit < 0) or max_passes < 1:
            raise ValueError("batch_size and max_passes must be positive, limit nonnegative")
        busy = max(0.0, min(1.0, busy_timeout_seconds))
        serving = self.serving_model()
        if serving.is_conflict or (
            not serving.is_known and (
                not serving.model_id or self.write_embedder is not self.embedder
            )
        ):
            stats["coverage"] = self.vector_coverage(timeout=busy)
            return 0
        deadline = None if max_seconds is None else time.monotonic() + max_seconds
        state = {"embedding": True, "locked": False, "failures": 0}
        for _ in range(max_passes):
            before = (stats["embedded"], stats["skipped_stale"])
            stats["passes"] += 1
            self._backfill_pass(stats, state, limit, batch_size, deadline, busy)
            try:
                coverage = self.vector_coverage(timeout=busy)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) and "busy" not in str(exc):
                    raise
                coverage = None
            stats["coverage"] = coverage
            known = bool(coverage) and coverage.get("status") == CoverageStatus.KNOWN
            stats["remaining"] = coverage["missing"] if known else None
            stats["finished"] = known and coverage["missing"] == 0
            if (stats["finished"] or not known or state["locked"] or
                    not state["embedding"] or
                    (stats["embedded"], stats["skipped_stale"]) == before or
                    (deadline is not None and time.monotonic() >= deadline)):
                break
        return stats["embedded"]

    def _backfill_pass(self, stats: dict, state: dict, limit: Optional[int],
                       batch_size: int, deadline: Optional[float], busy: float) -> None:
        """One newest-first scan; embeds unusable/missing targets until a bound is hit."""
        cursor = 2 ** 63 - 1
        pending: list = []

        def flush() -> None:
            if pending and not self._write_vectors_if_current(
                    pending, model_attr="model_id", embedder=self.write_embedder, stats=stats):
                state["locked"] = True
                state["embedding"] = False
            pending.clear()

        while state["embedding"]:
            try:
                with closing(sqlite3.connect(self.path, timeout=busy)) as db:
                    rows = db.execute(
                        "SELECT m.rowid,m.layer,m.value,f.body,"
                        "v.model_id,v.content_sha,v.vec,"
                        "g.model_id,g.content_sha,g.vec "
                        "FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid "
                        "LEFT JOIN adr001_vec v ON v.rowid=m.rowid "
                        "LEFT JOIN adr001_vec_gloss g ON g.rowid=m.rowid "
                        "WHERE m.rowid<? AND " + _VECTOR_LAYER_SQL + " AND " +
                        _effective_sql() + " ORDER BY m.rowid DESC LIMIT 512",
                        (cursor,)).fetchall()
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) and "busy" not in str(exc):
                    raise
                stats["skipped_locked"] += len(pending)
                pending.clear()
                state["locked"] = True
                state["embedding"] = False
                return
            if not rows:
                break
            for rowid, layer, raw_value, fts_body, *vecs in rows:
                cursor = rowid
                serving = self.serving_model()
                _, _, stale = self._stale_targets(layer, raw_value, fts_body,
                                                  tuple(vecs[:3]), tuple(vecs[3:]),
                                                  serving=serving)
                if not stale:
                    continue
                stats["stale_scanned"] += len(stale)
                if ((limit is not None and stats["embedded"] + len(pending) >= limit) or
                        (deadline is not None and time.monotonic() >= deadline)):
                    flush()
                    state["embedding"] = False
                if not state["embedding"]:
                    break
                model_id = str(getattr(self.write_embedder, "model_id", ""))
                try:
                    computed = []
                    for table, text in stale:
                        raw_vec = _embed_kind(self.write_embedder, text, "passage")
                        serving = self._observe_dimension_if_needed(self.write_embedder, raw_vec)
                        digest = _content_sha(text, self.write_embedder, "passage")
                        expected_sha = _content_sha_with_prefix(text, serving.passage_prefix)
                        parsed = _parse_usable_vector((model_id, digest, raw_vec), serving,
                                                      expected_sha=expected_sha)
                        if parsed is None:
                            stats["skipped_unusable"] += 1
                            raise ValueError("unusable embedding")
                        vector, _ = parsed
                        computed.append((table, digest, vector))
                except Exception as exc:
                    logger.warning("memory embed failed rowid=%s: %s", rowid, exc)
                    stats["failed"] += 1
                    state["failures"] += 1
                    if state["failures"] >= 3:
                        flush()
                        state["embedding"] = False
                        break
                    continue
                state["failures"] = 0
                pending.append((rowid, model_id, computed))
                if len(pending) >= batch_size:
                    flush()
                    if not state["embedding"]:
                        break
        flush()

    def _write_vectors_if_current(self, pending: list, *, model_attr: str,
                                  embedder: Callable | None, stats: dict) -> bool:
        """The one adr001_vec/adr001_vec_gloss writer (#741). False if locked.

        ``pending`` is ``[(rowid, model_id, [(table, content_sha, vector)])]``,
        each hash taken of the text the vector was computed from. In one short
        BEGIN IMMEDIATE (busy timeout VECTOR_WRITE_BUSY_TIMEOUT_SECONDS), a
        vector is written only if its row is still effective in a vector-ranked
        layer, the hash of the row's current text equals that hash, the model
        id equals the store's current ``model_attr``, AND the vector passes
        ``usable_vector`` for ``serving_model()``. Stale rows are counted in
        ``skipped_stale``; unusable vectors are refused and counted in
        ``skipped_unusable``.
        """
        try:
            with closing(sqlite3.connect(self.path,
                                         timeout=VECTOR_WRITE_BUSY_TIMEOUT_SECONDS)) as db:
                db.execute("BEGIN IMMEDIATE")
                written = skipped_stale = skipped_unusable = 0
                current_model = str(getattr(self, model_attr, "") or "")
                serving = self.serving_model()
                for rowid, model_id, computed in pending:
                    current = db.execute(
                        "SELECT m.layer,m.value,f.body FROM adr001_memory m "
                        "JOIN adr001_fts f ON f.rowid=m.rowid WHERE m.rowid=? AND " +
                        _VECTOR_LAYER_SQL + " AND " + _effective_sql(), (rowid,)).fetchone()
                    texts = _vector_text(*current) if current else (None, None)
                    wrote = False
                    for table, digest, vector in computed:
                        text = texts[0] if table == "adr001_vec" else texts[1]
                        if (text is None or model_id != current_model or
                                _content_sha(text, embedder, "passage") != digest):
                            skipped_stale += 1
                            continue
                        expected_sha = _content_sha_with_prefix(text, serving.passage_prefix)
                        parsed = _parse_usable_vector((model_id, digest, vector), serving,
                                                      expected_sha=expected_sha)
                        if parsed is None:
                            skipped_unusable += 1
                            continue
                        usable_vec, _ = parsed
                        db.execute(f"INSERT INTO {table}(rowid,model_id,content_sha,vec) "
                                   "VALUES(?,?,?,?) ON CONFLICT(rowid) DO UPDATE SET "
                                   "model_id=excluded.model_id,"
                                   "content_sha=excluded.content_sha,vec=excluded.vec",
                                   (rowid, model_id, digest, usable_vec.tobytes()))
                        wrote = True
                    written += wrote
                db.commit()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) and "busy" not in str(exc):
                raise
            logger.warning("memory vector write skipped %d rows: write lock held", len(pending))
            stats["skipped_locked"] += len(pending)
            return False
        stats["embedded"] += written
        stats["skipped_stale"] += skipped_stale
        stats["skipped_unusable"] = stats.get("skipped_unusable", 0) + skipped_unusable
        return True

    def remaining_vector_count(self) -> Optional[int]:
        """Missing or unusable primary and gloss vectors, or None if coverage is UNKNOWN."""
        return self.vector_coverage(timeout=30.0)["missing"]

    def missing_vector_count(self) -> int:
        """Count effective candidate-layer rows without a usable primary vector (#741)."""
        serving = self.serving_model()

        def is_usable(model_id, content_sha, vec, layer, value, body):
            if not serving.is_known:
                return 0
            primary, _ = _vector_text(layer, value, body)
            expected_sha = _content_sha_with_prefix(primary, serving.passage_prefix)
            return int(usable_vector((model_id, content_sha, vec), serving,
                                     expected_sha=expected_sha))

        with closing(sqlite3.connect(self.path)) as db:
            db.create_function("adr001_usable_primary", 6, is_usable, deterministic=True)
            return db.execute(
                "SELECT count(*) FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid "
                "LEFT JOIN adr001_vec v ON v.rowid=m.rowid WHERE " + _VECTOR_LAYER_SQL +
                " AND " + _effective_sql() +
                " AND NOT adr001_usable_primary(v.model_id,v.content_sha,v.vec,m.layer,m.value,f.body)"
            ).fetchone()[0]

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
        if self.embedder is None or isinstance(self.embedder, EndpointEmbedder):
            return len(candidates)

        by_id = {r["rowid"]: r for r in candidates}
        serving = self.serving_model()
        if serving.is_conflict or not serving.model_id:
            return len(candidates)
        with closing(sqlite3.connect(self.path, timeout=.1)) as db:
            rows = db.execute("SELECT m.rowid,m.layer,m.value,f.body,v.model_id,v.content_sha,v.vec "
                              "FROM adr001_memory m "
                              "JOIN adr001_fts f ON f.rowid=m.rowid LEFT JOIN adr001_vec v "
                              "ON v.rowid=m.rowid WHERE m.rowid IN (" +
                              ",".join("?" for _ in by_id) + ") ORDER BY m.created DESC,m.rowid DESC",
                              list(by_id)).fetchall() if by_id else []
            missing = []
            for rowid, layer, value, body, model, digest, blob in rows:
                primary, gloss = _vector_text(layer, value, body)
                expected_sha = _content_sha_with_prefix(primary, serving.passage_prefix)
                if not usable_vector((model, digest, blob), serving, expected_sha=expected_sha):
                    missing.append((rowid, primary, gloss))
        # Compute outside a write transaction; other producers share this DB.
        resolved = 0
        for rowid, body, gloss in missing[:min(LAZY_EMBED_LIMIT, LAZY_EMBED_BATCH)]:
            if time.perf_counter() >= deadline:
                break
            try:
                model_id = self.retrieval_model_id
                raw_vec = _embed_kind(self.embedder, body, "passage")
                serving = self._observe_dimension_if_needed(self.embedder, raw_vec)
                digest = _content_sha_with_prefix(body, serving.passage_prefix)
                parsed = _parse_usable_vector((model_id, digest, raw_vec), serving,
                                              expected_sha=digest)
                if parsed is None:
                    self.lazy_embed_stats["skipped_unusable"] = (
                        self.lazy_embed_stats.get("skipped_unusable", 0) + 1
                    )
                    continue
                vector, _ = parsed
            except Exception as exc:
                logger.warning("memory embed failed rowid=%s: %s", rowid, exc)
                continue
            # The shared conditional write: skips a retired row or changed text,
            # refuses unusable vectors, and skips a held lock within 50 ms (#741).
            before_unusable = self.lazy_embed_stats.get("skipped_unusable", 0)
            try:
                written = self._write_vectors_if_current(
                    [(rowid, model_id, [("adr001_vec", digest, vector)])],
                    model_attr="retrieval_model_id", embedder=self.embedder,
                    stats=self.lazy_embed_stats)
            except sqlite3.Error as exc:
                logger.warning("memory embed failed rowid=%s: %s", rowid, exc)
                continue
            if not written:
                with self._fallback_lock:
                    self.lazy_embed_skipped_locked += 1
                break
            if self.lazy_embed_stats.get("skipped_unusable", 0) == before_unusable:
                resolved += 1
        return max(0, len(missing) - resolved)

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
            gloss_vectors = db.execute("SELECT rowid,model_id,content_sha,vec "
                                       "FROM adr001_vec_gloss WHERE rowid IN (" +
                                       ",".join("?" for _ in ids) + ")", list(ids)).fetchall()
            bodies = {rowid: _vector_text(layer, value, body) for rowid, layer, value, body
                      in db.execute("SELECT m.rowid,m.layer,m.value,f.body FROM adr001_memory m "
                                    "JOIN adr001_fts f ON f.rowid=m.rowid WHERE m.rowid IN (" +
                                    ",".join("?" for _ in ids) + ")", list(ids))}
        semantic = []
        if self.embedder and not isinstance(self.embedder, EndpointEmbedder) and (vectors or gloss_vectors):
            serving = self.serving_model()
            if not serving.is_conflict and serving.model_id:
                q_raw = _embed_kind(self.embedder, query, "query")
                serving = self._observe_dimension_if_needed(self.embedder, q_raw)
                q_parsed = _parse_usable_vector((serving.model_id, None, q_raw), serving)
            else:
                q_parsed = None
            if q_parsed is not None:
                q, qnorm = q_parsed
                scores = {}
                for kind, rows in (("primary", vectors), ("gloss", gloss_vectors)):
                    for rowid, model, digest, blob in rows:
                        texts = bodies.get(rowid)
                        if texts is None:
                            continue
                        body = texts[0] if kind == "primary" else texts[1]
                        if body is None:
                            continue
                        expected_sha = _content_sha_with_prefix(body, serving.passage_prefix)
                        parsed = _parse_usable_vector((model, digest, blob), serving,
                                                      expected_sha=expected_sha)
                        if parsed is None:
                            continue
                        vector, vnorm = parsed
                        score = _dot(q, vector) / (qnorm * vnorm)
                        if math.isfinite(score):
                            scores[rowid] = max(score, scores.get(rowid, -math.inf))
                semantic = list(scores.items())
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
                "model_id": self.retrieval_model_id, "head_hash": head["head_hash"],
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
