"""#741: one usable_vector contract for every adr001_vec writer, coverage and ranking.

Closes the P1 from c7518187976: coverage previously certified vectors that
_rank_middle could not use (zero norm, wrong dimension, NaN/inf, NULL vec,
write-model vs retrieval-model mismatch). Every reader and writer now shares
the single usable_vector(row, serving_model) predicate, and coverage returns
typed UNKNOWN whenever the expected retrieval model or dimension is unknown.
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
import sqlite3
import sys
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import (
    CoverageStatus,
    EndpointEmbedder,
    HybridMemoryStorage,
    OnnxMiniLMEmbedder,
    ServingModel,
    _content_sha_with_prefix,
    usable_vector,
)
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage

SCOPE = MemoryScope(project="test")
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigurableEmbedder:
    """Test embedder whose returned vector can be switched between bad and good."""

    def __init__(self, model_id="e5-test", *, dimension=2, vector=None,
                 query_prefix="", passage_prefix=""):
        self.model_id = model_id
        self.dimension = dimension
        self.vector = [1.0, 0.5] if vector is None else vector
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.calls = []

    def embed_kind(self, text, kind):
        self.calls.append((kind, text))
        return list(self.vector) if isinstance(self.vector, list) else self.vector

    def __call__(self, text):
        return self.embed_kind(text, "passage")


def _put(path: str, key: str, text: str, *, layer: str = "episodic", gloss: str | None = None):
    payload = {"text": text}
    if gloss is not None:
        payload["gloss_en"] = gloss
    SQLiteMemoryStorage.existing(path).put(MemoryRecord(layer, key, payload, SCOPE))


def _row_meta(path: str, key: str) -> tuple[int, str, str | None]:
    with sqlite3.connect(path) as db:
        rowid, layer, raw_value, fts_body = db.execute(
            "SELECT m.rowid, m.layer, m.value, f.body "
            "FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid WHERE m.key=?",
            (key,),
        ).fetchone()
    primary, gloss = memory_hybrid._vector_text(layer, raw_value, fts_body)
    return rowid, primary, gloss


def _pack(values: list[float]) -> bytes:
    return array("f", values).tobytes()


def _vec_row(path: str, table: str, rowid: int):
    with sqlite3.connect(path) as db:
        return db.execute(
            f"SELECT model_id, content_sha, vec FROM {table} WHERE rowid=?", (rowid,)
        ).fetchone()


# ── 1. Direct usable_vector predicate tests ─────────────────────────────


def test_usable_vector_accepts_valid_and_rejects_every_unusable_shape():
    serving = ServingModel(model_id="e5-small", dimension=2, passage_prefix="passage: ")
    sha = _content_sha_with_prefix("hello", "passage: ")
    good_blob = _pack([0.6, 0.8])

    # Valid forms (bytes, array, list, dict row)
    assert usable_vector(("e5-small", sha, good_blob), serving, expected_sha=sha) is True
    assert usable_vector(("e5-small", sha, array("f", [0.6, 0.8])), serving, expected_sha=sha) is True
    assert usable_vector({"model_id": "e5-small", "content_sha": sha, "vec": [0.6, 0.8]},
                         serving, expected_sha=sha) is True

    # Unusable vectors
    assert usable_vector(("e5-small", sha, None), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, b""), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, b"\x01\x02\x03"), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([0.0, 0.0])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([0.0, -0.0])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([1.0])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([1.0, 0.5, 0.25])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([float("nan"), 1.0])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([float("inf"), 0.0])), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, _pack([float("-inf"), 1.0])), serving, expected_sha=sha) is False

    # Model / digest mismatches
    assert usable_vector(("other-model", sha, good_blob), serving, expected_sha=sha) is False
    assert usable_vector((None, sha, good_blob), serving, expected_sha=sha) is False
    assert usable_vector(("e5-small", "wrong-sha", good_blob), serving, expected_sha=sha) is False

    # Unknown serving_model never certifies a vector
    assert usable_vector(("e5-small", sha, good_blob), None, expected_sha=sha) is False
    assert usable_vector(("", sha, good_blob), ServingModel("", 2), expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, good_blob), ServingModel("e5-small", None), expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, good_blob), ServingModel("e5-small", 0), expected_sha=sha) is False
    assert usable_vector(("e5-small", sha, good_blob), ServingModel("e5-small", False), expected_sha=sha) is False


# ── 2. Bad embedder outputs (zero, wrong dim, NaN, +/-inf) ──────────────


@pytest.mark.parametrize("bad_vec", [
    [0.0, 0.0],
    [1.0, 0.5, 0.25],
    [1.0],
    [float("nan"), 1.0],
    [float("inf"), 0.0],
    [float("-inf"), 1.0],
    [],
])
def test_bad_embedder_output_not_written_and_reselected_next_pass(tmp_path, bad_vec):
    path = str(tmp_path / "m.db")
    embedder = ConfigurableEmbedder(dimension=2, vector=bad_vec)
    store = HybridMemoryStorage(path, embedder=embedder)
    _put(path, "task:bad", "signal body")
    rowid, primary, _ = _row_meta(path, "task:bad")

    # Backfill refuses the bad vector: not written, coverage not increased, not finished.
    assert store.backfill_vectors() == 0
    stats = store.last_backfill_stats
    assert stats["finished"] is False
    assert stats["skipped_unusable"] >= 1
    assert stats["failed"] >= 1
    assert stats["remaining"] == 1
    assert stats["coverage"]["status"] == CoverageStatus.KNOWN
    assert stats["coverage"]["covered"] == 0
    assert stats["coverage"]["missing"] == 1
    assert _vec_row(path, "adr001_vec", rowid) is None

    # _lazy_embed also refuses the bad vector and leaves the row unwritten.
    pending = store._lazy_embed([{"rowid": rowid}], time.perf_counter() + 5)
    assert pending == 1
    assert store.lazy_embed_stats["skipped_unusable"] >= 1
    assert _vec_row(path, "adr001_vec", rowid) is None

    # Direct call to _write_vectors_if_current also refuses and counts it.
    direct_stats = {"embedded": 0, "skipped_locked": 0, "skipped_stale": 0, "skipped_unusable": 0}
    digest = _content_sha_with_prefix(primary, "")
    ok = store._write_vectors_if_current(
        [(rowid, embedder.model_id, [("adr001_vec", digest, bad_vec)])],
        model_attr="model_id", embedder=embedder, stats=direct_stats,
    )
    assert ok is True
    assert direct_stats["embedded"] == 0
    assert direct_stats["skipped_unusable"] == 1
    assert _vec_row(path, "adr001_vec", rowid) is None

    # Once the embedder produces a usable vector, the next bounded pass re-selects and writes it.
    embedder.vector = [0.6, 0.8]
    assert store.backfill_vectors() == 1
    assert store.last_backfill_stats["finished"] is True
    assert store.last_backfill_stats["remaining"] == 0
    assert store.vector_coverage()["covered"] == 1
    assert store.vector_coverage()["missing"] == 0


# ── 3. NULL vec row and pre-existing unusable blobs (primary & gloss) ───


@pytest.mark.parametrize("bad_blob", [
    None,
    b"",
    b"\x01\x02\x03",
    _pack([0.0, 0.0]),
    _pack([1.0, 0.5, 0.25]),
    _pack([float("nan"), 1.0]),
    _pack([float("inf"), 0.0]),
    _pack([float("-inf"), 1.0]),
])
def test_preexisting_unusable_blob_and_null_repaired_on_next_bounded_pass(tmp_path, bad_blob):
    path = str(tmp_path / "m.db")
    embedder = ConfigurableEmbedder(model_id="e5-test", dimension=2, vector=[0.6, 0.8])
    store = HybridMemoryStorage(path, embedder=embedder)
    _put(path, "auth:1", "alpha signal", layer="authoritative", gloss="gloss signal")
    rowid, primary, gloss = _row_meta(path, "auth:1")
    psha = _content_sha_with_prefix(primary, "")
    gsha = _content_sha_with_prefix(gloss, "")

    # Pre-populate both adr001_vec and adr001_vec_gloss with matching model_id/sha but unusable blob/NULL.
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
                   (rowid, "e5-test", psha, bad_blob))
        db.execute("INSERT INTO adr001_vec_gloss(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
                   (rowid, "e5-test", gsha, bad_blob))
        db.commit()

    # Coverage must NOT certify either unusable row.
    cov = store.vector_coverage()
    assert cov["status"] == CoverageStatus.KNOWN
    assert (cov["targets"], cov["covered"], cov["missing"]) == (2, 0, 2)
    assert store.missing_vector_count() == 1

    # _rank_middle must skip unusable blobs cleanly (no crash, no fallback, lexical_only).
    candidates = [{"rowid": rowid, "layer": "authoritative", "key": "auth:1",
                   "value": {"text": "alpha signal", "gloss_en": "gloss signal"}}]
    _, vector_used = store._rank_middle(list(candidates), "alpha")
    assert vector_used is False

    # _stale_targets must re-select both primary and gloss.
    with sqlite3.connect(path) as db:
        layer, raw_value, fts_body = db.execute(
            "SELECT m.layer, m.value, f.body FROM adr001_memory m "
            "JOIN adr001_fts f ON f.rowid=m.rowid WHERE m.rowid=?", (rowid,)
        ).fetchone()
    _, _, stale = store._stale_targets(
        layer, raw_value, fts_body,
        ("e5-test", psha, bad_blob),
        ("e5-test", gsha, bad_blob),
    )
    assert [table for table, _ in stale] == ["adr001_vec", "adr001_vec_gloss"]

    # Next bounded pass repairs both primary and gloss blobs.
    assert store.backfill_vectors(max_passes=1) == 1
    assert store.last_backfill_stats["finished"] is True
    assert store.last_backfill_stats["remaining"] == 0
    cov_after = store.vector_coverage()
    assert (cov_after["targets"], cov_after["covered"], cov_after["missing"]) == (2, 2, 0)
    assert store.missing_vector_count() == 0

    # Ranking now uses the repaired vectors.
    _, vector_used_after = store._rank_middle(list(candidates), "alpha")
    assert vector_used_after is True


def test_lazy_embed_repairs_null_and_zero_vec_rows(tmp_path):
    path = str(tmp_path / "m.db")
    embedder = ConfigurableEmbedder(model_id="e5-test", dimension=2, vector=[0.6, 0.8])
    store = HybridMemoryStorage(path, embedder=embedder)
    _put(path, "e:null", "null vec row")
    _put(path, "e:zero", "zero vec row")
    r_null, p_null, _ = _row_meta(path, "e:null")
    r_zero, p_zero, _ = _row_meta(path, "e:zero")
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,NULL)",
                   (r_null, "e5-test", _content_sha_with_prefix(p_null, "")))
        db.execute("INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
                   (r_zero, "e5-test", _content_sha_with_prefix(p_zero, ""), _pack([0.0, 0.0])))
        db.commit()

    assert store.vector_coverage()["covered"] == 0
    pending = store._lazy_embed([{"rowid": r_null}, {"rowid": r_zero}], time.perf_counter() + 5)
    assert pending == 0
    assert store.vector_coverage()["covered"] == 2
    assert store.vector_coverage()["missing"] == 0


# ── 4. Mixed rollout: write model != retrieval model ────────────────────


def test_mixed_rollout_write_model_ne_retrieval_model_not_covered(tmp_path):
    path = str(tmp_path / "m.db")
    writer_embedder = ConfigurableEmbedder(model_id="write-v2", dimension=2, vector=[0.6, 0.8])
    retrieval_embedder = ConfigurableEmbedder(model_id="retrieval-v1", dimension=2, vector=[0.6, 0.8])

    # Cross-process: write-v2 backfills the DB first.
    writer_store = HybridMemoryStorage(path, embedder=writer_embedder)
    _put(path, "task:mix", "mixed rollout signal")
    assert writer_store.backfill_vectors() == 1
    assert writer_store.vector_coverage()["covered"] == 1

    # Retrieval process uses retrieval-v1 (and may even have write_embedder=write-v2).
    serving_store = HybridMemoryStorage(path, embedder=retrieval_embedder)
    serving_store.write_embedder = writer_embedder
    serving_store.model_id = writer_embedder.model_id

    # Coverage reports retrieval model identity and does NOT count write-v2 vectors as covered.
    cov = serving_store.vector_coverage()
    assert cov["status"] == CoverageStatus.KNOWN
    assert cov["model_id"] == "retrieval-v1"
    assert cov["covered"] == 0
    assert cov["missing"] == 1
    status = serving_store.vector_status()
    assert status["model_id"] == "retrieval-v1"
    assert status["write_model_id"] == "write-v2"
    assert status["vec_rows"] == 0

    # _rank_middle does not use write-v2 vectors.
    rowid, _, _ = _row_meta(path, "task:mix")
    _, vector_used = serving_store._rank_middle(
        [{"rowid": rowid, "layer": "episodic", "key": "task:mix", "value": {"text": "mixed rollout signal"}}],
        "mixed rollout",
    )
    assert vector_used is False

    # Backfill with mismatched write_embedder refuses to write unusable write-v2 vectors.
    assert serving_store.backfill_vectors() == 0
    assert serving_store.last_backfill_stats["skipped_unusable"] >= 1
    assert serving_store.last_backfill_stats["finished"] is False
    assert serving_store.last_backfill_stats["coverage"]["model_id"] == "retrieval-v1"
    assert serving_store.last_backfill_stats["coverage"]["covered"] == 0


def test_mixed_rollout_passage_prefix_mismatch_not_covered(tmp_path):
    path = str(tmp_path / "m.db")
    plain_writer = ConfigurableEmbedder(model_id="e5-small", dimension=2, passage_prefix="")
    prefixed_reader = ConfigurableEmbedder(model_id="e5-small", dimension=2, passage_prefix="passage: ")

    writer_store = HybridMemoryStorage(path, embedder=plain_writer)
    _put(path, "task:pfx", "prefix mismatch")
    assert writer_store.backfill_vectors() == 1

    reader_store = HybridMemoryStorage(path, embedder=prefixed_reader)
    cov = reader_store.vector_coverage()
    assert cov["status"] == CoverageStatus.KNOWN
    assert cov["model_id"] == "e5-small"
    assert cov["covered"] == 0
    assert cov["missing"] == 1


# ── 5. Unknown model or dimension -> typed UNKNOWN, never 'covered' ─────


def test_unknown_serving_model_or_dimension_returns_typed_unknown(tmp_path, monkeypatch):
    for var in ("AGENT_CREW_MEMORY_ONNX_PATH", "AGENT_CREW_MEMORY_TOKENIZER_PATH",
                "AGENT_CREW_MEMORY_EMBED_ENDPOINT", "AGENT_CREW_MEMORY_MODEL_ID",
                "AGENT_CREW_MEMORY_EMBED_DIM"):
        monkeypatch.delenv(var, raising=False)

    path = str(tmp_path / "m.db")
    seeded = HybridMemoryStorage(path, embedder=ConfigurableEmbedder(model_id="e5-small", dimension=2))
    _put(path, "task:u", "populated vector")
    assert seeded.backfill_vectors() == 1

    # Case A: No retrieval embedder configured at all -> UNKNOWN (even though DB has vectors!).
    no_embedder_store = HybridMemoryStorage(path)
    cov_a = no_embedder_store.vector_coverage()
    assert cov_a["status"] == CoverageStatus.UNKNOWN
    assert cov_a["reason"] == "NO_SERVING_MODEL"
    assert cov_a["covered"] is None
    assert cov_a["missing"] is None
    assert no_embedder_store.remaining_vector_count() is None
    assert no_embedder_store.vector_status()["vec_rows"] is None

    # Case B: Embedder present, but model_id is empty -> UNKNOWN.
    empty_id = ConfigurableEmbedder(model_id="", dimension=2)
    cov_b = HybridMemoryStorage(path, embedder=empty_id).vector_coverage()
    assert cov_b["status"] == CoverageStatus.UNKNOWN
    assert cov_b["reason"] == "NO_SERVING_MODEL"
    assert cov_b["covered"] is None

    # Case C: Embedder has model_id, but dimension cannot be determined -> UNKNOWN.
    no_dim = ConfigurableEmbedder(model_id="e5-small", dimension=None)
    cov_c = HybridMemoryStorage(path, embedder=no_dim).vector_coverage()
    assert cov_c["status"] == CoverageStatus.UNKNOWN
    assert cov_c["reason"] == "UNKNOWN_DIMENSION"
    assert cov_c["model_id"] == "e5-small"
    assert cov_c["dimension"] is None
    assert cov_c["covered"] is None
    assert cov_c["missing"] is None

    # Case D: OnnxMiniLMEmbedder with symbolic (non-int) output dim -> UNKNOWN.
    monkeypatch.setattr(memory_hybrid, "pin_native_thread_pools", lambda: None)

    class SymbolicSession:
        def __init__(self, *_a, **_k):
            pass

        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state", shape=["batch", "seq", "hidden"])]

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(InferenceSession=SymbolicSession, SessionOptions=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "tokenizers",
                        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _p: None)))
    sym_embedder = OnnxMiniLMEmbedder("m.onnx", "tok.json", "e5-small")
    assert sym_embedder.dimension is None
    cov_d = HybridMemoryStorage(path, embedder=sym_embedder).vector_coverage()
    assert cov_d["status"] == CoverageStatus.UNKNOWN
    assert cov_d["reason"] == "UNKNOWN_DIMENSION"
    assert cov_d["covered"] is None

    # Case E: Endpoint-only write_embedder with no retrieval embedder -> backfill never claims finished.
    endpoint_only = HybridMemoryStorage(path)
    endpoint_only.write_embedder = EndpointEmbedder("http://127.0.0.1:9/embed", "e5-small", dimension=2)
    endpoint_only.model_id = "e5-small"
    assert endpoint_only.vector_coverage()["status"] == CoverageStatus.UNKNOWN
    assert endpoint_only.backfill_vectors() == 0
    assert endpoint_only.last_backfill_stats["finished"] is False
    assert endpoint_only.last_backfill_stats["remaining"] is None


def test_onnx_embedder_reads_static_output_dimension(monkeypatch):
    monkeypatch.setattr(memory_hybrid, "pin_native_thread_pools", lambda: None)

    class StaticSession:
        def __init__(self, *_a, **_k):
            pass

        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state", shape=["batch", "seq", 384])]

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(InferenceSession=StaticSession, SessionOptions=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "tokenizers",
                        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _p: None)))
    embedder = OnnxMiniLMEmbedder("m.onnx", "tok.json", "multilingual-e5-small")
    assert embedder.dimension == 384


# ── 6. Call-site map guard: every adr001_vec reader/writer uses usable_vector ──


def test_every_adr001_vec_reader_and_writer_is_mapped_to_usable_vector():
    """Pin the complete set of adr001_vec / adr001_vec_gloss data accessors in src/ and scripts/."""
    table_ref = re.compile(r"\badr001_vec(?:_gloss)?\b")
    ddl_only = {"ensure_index_schema", "ensure_gloss_schema", "drop_hybrid_schema"}
    data_sites: dict[tuple[str, str], set[str]] = {}

    def _called_names(node: ast.AST) -> set[str]:
        names = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    names.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    names.add(child.func.attr)
        return names

    def _has_vec_table_literal(func: ast.FunctionDef) -> bool:
        body = list(func.body)
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        for stmt in body:
            for child in ast.walk(stmt):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    if table_ref.search(child.value):
                        return True
        return False

    for root in (REPO_ROOT / "src" / "agent_crew", REPO_ROOT / "scripts"):
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for top in tree.body:
                funcs = (
                    [node for node in top.body if isinstance(node, ast.FunctionDef)]
                    if isinstance(top, ast.ClassDef)
                    else ([top] if isinstance(top, ast.FunctionDef) else [])
                )
                for func in funcs:
                    if func.name in ddl_only:
                        continue
                    if _has_vec_table_literal(func):
                        data_sites[(path.name, func.name)] = _called_names(func)

    expected_sites = {
        ("memory_hybrid.py", "vector_coverage"),
        ("memory_hybrid.py", "_stale_targets"),
        ("memory_hybrid.py", "_backfill_pass"),
        ("memory_hybrid.py", "_write_vectors_if_current"),
        ("memory_hybrid.py", "missing_vector_count"),
        ("memory_hybrid.py", "_lazy_embed"),
        ("memory_hybrid.py", "_rank_middle"),
        ("eval_embedding_models.py", "preembed_vectors"),
    }
    assert set(data_sites) == expected_sites

    # Every site calls usable_vector or _parse_usable_vector (and _backfill_pass also calls _stale_targets).
    for key, calls in data_sites.items():
        if key == ("memory_hybrid.py", "_backfill_pass"):
            assert "_stale_targets" in calls and "_parse_usable_vector" in calls
        else:
            assert calls & {"usable_vector", "_parse_usable_vector"}, (
                f"{key} touches adr001_vec without usable_vector"
            )
