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
import json
import math
import re
import sqlite3
import sys
import time
from array import array
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import (
    CoverageStatus,
    DimensionState,
    EndpointEmbedder,
    HybridMemoryStorage,
    OnnxMiniLMEmbedder,
    ServingModel,
    _content_sha_with_prefix,
    resolve_local_dimension_metadata,
    usable_vector,
    validate_local_output_dimension,
)
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage
from scripts import backfill_memory_vectors, eval_embedding_models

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


# ── 7. Public backfill CLI negative & positive controls ──────────────────


def _clear_embed_env(monkeypatch):
    for var in (
        "AGENT_CREW_MEMORY_ONNX_PATH",
        "AGENT_CREW_MEMORY_TOKENIZER_PATH",
        "AGENT_CREW_MEMORY_EMBED_ENDPOINT",
        "AGENT_CREW_MEMORY_MODEL_ID",
        "AGENT_CREW_MEMORY_EMBED_DIM",
        "AGENT_CREW_MEMORY_QUERY_PREFIX",
        "AGENT_CREW_MEMORY_PASSAGE_PREFIX",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(memory_hybrid, "_LOCAL_EMBEDDERS", {})


def _coverage_without_as_of(cov: dict) -> dict:
    return {k: v for k, v in cov.items() if k != "as_of"}


def _vec_counts(path: str) -> tuple[int, int]:
    with sqlite3.connect(path) as db:
        primary = db.execute("SELECT count(*) FROM adr001_vec").fetchone()[0]
        gloss = db.execute("SELECT count(*) FROM adr001_vec_gloss").fetchone()[0]
    return primary, gloss


class _JsonBytesResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _install_fake_onnx(monkeypatch, output_dim, *, actual_dim: int | None = None):
    """Install fake onnxruntime + tokenizers so configured_embedder() loads OnnxMiniLMEmbedder."""
    import numpy as np

    monkeypatch.setattr(memory_hybrid, "pin_native_thread_pools", lambda: None)
    run_dim = actual_dim if actual_dim is not None else (
        output_dim if isinstance(output_dim, int) and not isinstance(output_dim, bool) else 384
    )

    class FakeSession:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state", shape=["batch", "seq", output_dim])]

        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _output_names, feeds):
            seq_len = int(feeds["input_ids"].shape[1])
            out = np.zeros((1, seq_len, run_dim), dtype=np.float32)
            out[:, :, 0] = 1.0
            if run_dim > 1:
                out[:, :, 1] = 0.5
            return [out]

    class FakeTokenizer:
        def encode(self, _text):
            return SimpleNamespace(ids=[1, 2], attention_mask=[1, 1])

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(InferenceSession=FakeSession, SessionOptions=SimpleNamespace),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _p: FakeTokenizer())),
    )


def test_backfill_cli_endpoint_only_with_declared_dim_preserves_unknown_serving_model(
    tmp_path, monkeypatch, capsys
):
    """Endpoint-only CLI (ENDPOINT + MODEL_ID + EMBED_DIM, no ONNX) must never
    promote the writer into a fake serving identity: no writes, no KNOWN/finished
    claim, and coverage must match normal HybridMemoryStorage(db) construction."""
    _clear_embed_env(monkeypatch)
    path = str(tmp_path / "endpoint_only.db")
    HybridMemoryStorage(path)
    _put(path, "auth:ep", "endpoint only body", layer="authoritative", gloss="endpoint gloss")

    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "e5-endpoint")
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_DIM", "2")

    endpoint_calls = []

    def fake_urlopen(request, timeout):
        endpoint_calls.append(json.loads(request.data))
        return _JsonBytesResponse(b'{"embeddings": [[0.6, 0.8]]}')

    monkeypatch.setattr(memory_hybrid.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])

    rc = backfill_memory_vectors.main()
    cli_out = json.loads(capsys.readouterr().out)

    server = HybridMemoryStorage(path)
    server_cov = server.vector_coverage()

    assert rc == 0
    assert cli_out["embedded"] == 0
    assert cli_out["finished"] is False
    assert cli_out["remaining"] is None
    assert cli_out["model_id"] == ""
    assert cli_out["coverage"]["status"] == CoverageStatus.UNKNOWN
    assert cli_out["coverage"]["reason"] == "NO_SERVING_MODEL"
    assert cli_out["coverage"]["covered"] is None
    assert cli_out["coverage"]["missing"] is None
    assert _coverage_without_as_of(cli_out["coverage"]) == _coverage_without_as_of(server_cov)
    assert _vec_counts(path) == (0, 0)
    assert endpoint_calls == []
    # Normal server remains lexical_only on the same copy.
    retrieval = server.retrieve_ranked(SCOPE, "endpoint only", "implementer", 10, 10000)
    assert retrieval["mode"] == "lexical_only"


def test_backfill_cli_endpoint_vs_local_onnx_dimension_disagreement_matches_server(
    tmp_path, monkeypatch, capsys
):
    """Configured local ONNX (dim=384) + misconfigured endpoint (EMBED_DIM=2,
    returning 2-dim vectors): CLI must keep the real 384-dim serving identity,
    refuse 2-dim writes, never claim finished, and match normal server coverage."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim=384)
    path = str(tmp_path / "dim_mismatch.db")
    HybridMemoryStorage(path)
    _put(path, "auth:dim", "shape mismatch body", layer="authoritative", gloss="shape gloss")

    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "model.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "tokenizer.json"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "multilingual-e5-small")
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_DIM", "2")

    monkeypatch.setattr(
        memory_hybrid.urllib.request,
        "urlopen",
        lambda *_a, **_k: _JsonBytesResponse(b'{"embeddings": [[0.6, 0.8]]}'),
    )
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])

    rc = backfill_memory_vectors.main()
    cli_out = json.loads(capsys.readouterr().out)

    server = HybridMemoryStorage(path)
    server_cov = server.vector_coverage()

    assert rc == 1
    assert cli_out["embedded"] == 0
    assert cli_out["skipped_unusable"] >= 1
    assert cli_out["failed"] >= 1
    assert cli_out["finished"] is False
    assert cli_out["model_id"] == "multilingual-e5-small"
    assert cli_out["coverage"]["status"] == CoverageStatus.KNOWN
    assert cli_out["coverage"]["dimension"] == 384
    assert cli_out["coverage"]["covered"] == 0
    assert cli_out["coverage"]["missing"] == 2
    assert cli_out["remaining"] == 2
    assert _coverage_without_as_of(cli_out["coverage"]) == _coverage_without_as_of(server_cov)
    assert _vec_counts(path) == (0, 0)


@pytest.mark.parametrize(
    "local_kwargs,endpoint_kwargs",
    [
        (
            {"model_id": "local-v1", "dimension": 2, "passage_prefix": ""},
            {"model_id": "endpoint-v2", "dimension": 2, "passage_prefix": ""},
        ),
        (
            {"model_id": "e5-small", "dimension": 2, "passage_prefix": "passage: "},
            {"model_id": "e5-small", "dimension": 2, "passage_prefix": ""},
        ),
    ],
    ids=["model_id_mismatch", "passage_prefix_mismatch"],
)
def test_backfill_cli_endpoint_vs_local_identity_and_prefix_disagreement_matches_server(
    tmp_path, monkeypatch, capsys, local_kwargs, endpoint_kwargs
):
    """CLI must reject endpoint outputs whose model_id or passage_prefix
    disagrees with the configured retrieval embedder, matching normal server coverage."""
    _clear_embed_env(monkeypatch)
    path = str(tmp_path / "id_mismatch.db")
    HybridMemoryStorage(path)
    _put(path, "task:id", "identity disagreement body")

    local_embedder = ConfigurableEmbedder(**local_kwargs)
    endpoint_embedder = EndpointEmbedder("http://127.0.0.1:9999/embed", **endpoint_kwargs)
    monkeypatch.setattr(memory_hybrid, "configured_embedder", lambda: local_embedder)
    monkeypatch.setattr(memory_hybrid, "configured_write_embedder", lambda: endpoint_embedder)
    monkeypatch.setattr(
        memory_hybrid.urllib.request,
        "urlopen",
        lambda *_a, **_k: _JsonBytesResponse(b'{"embeddings": [[0.6, 0.8]]}'),
    )
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])

    rc = backfill_memory_vectors.main()
    cli_out = json.loads(capsys.readouterr().out)

    server = HybridMemoryStorage(path)
    server_cov = server.vector_coverage()

    assert rc == 1
    assert cli_out["embedded"] == 0
    assert cli_out["skipped_unusable"] >= 1
    assert cli_out["finished"] is False
    assert cli_out["model_id"] == local_embedder.model_id
    assert cli_out["coverage"]["status"] == CoverageStatus.KNOWN
    assert cli_out["coverage"]["covered"] == 0
    assert cli_out["coverage"]["missing"] == 1
    assert _coverage_without_as_of(cli_out["coverage"]) == _coverage_without_as_of(server_cov)
    assert _vec_counts(path) == (0, 0)


def test_backfill_cli_symbolic_local_dim_does_not_adopt_endpoint_dim(
    tmp_path, monkeypatch, capsys
):
    """Production-seam reproduction (c7523208212): symbolic ONNX metadata +
    AGENT_CREW_MEMORY_EMBED_DIM=2 + fake local output 384 + endpoint output 2,
    using the real configured_embedder() and configured_write_embedder().

    Must NOT adopt EMBED_DIM=2 as retrieval dimension: no accepted 2-vectors,
    no KNOWN/finished claim, and retrieval works with the real 384-d local model
    (or stays lexical_only before observation) instead of rejecting the 384-d
    query against fake 2-d coverage.
    """
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim="hidden", actual_dim=384)
    path = str(tmp_path / "sym_dim.db")
    HybridMemoryStorage(path)
    _put(path, "task:sym", "symbolic dim body")
    rowid, _, _ = _row_meta(path, "task:sym")

    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "model.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "tokenizer.json"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "e5-symbolic")
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_DIM", "2")

    # Sanity-check the real production factories directly (no monkeypatch bypass).
    real_local = memory_hybrid.configured_embedder()
    real_writer = memory_hybrid.configured_write_embedder()
    assert isinstance(real_local, OnnxMiniLMEmbedder)
    assert real_local.dimension is None
    assert isinstance(real_writer, EndpointEmbedder)
    assert real_writer.dimension == 2

    endpoint_calls = []

    def fake_urlopen(request, timeout):
        endpoint_calls.append(json.loads(request.data))
        return _JsonBytesResponse(b'{"embeddings": [[0.6, 0.8]]}')

    monkeypatch.setattr(memory_hybrid.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])

    rc = backfill_memory_vectors.main()
    cli_out = json.loads(capsys.readouterr().out)

    server = HybridMemoryStorage(path)
    server_cov = server.vector_coverage()

    assert rc == 0
    assert cli_out["embedded"] == 0
    assert cli_out["finished"] is False
    assert cli_out["remaining"] is None
    assert cli_out["coverage"]["status"] == CoverageStatus.UNKNOWN
    assert cli_out["coverage"]["reason"] == "UNKNOWN_DIMENSION"
    assert cli_out["coverage"]["dimension"] is None
    assert cli_out["coverage"]["covered"] is None
    assert cli_out["coverage"]["missing"] is None
    assert _coverage_without_as_of(cli_out["coverage"]) == _coverage_without_as_of(server_cov)
    assert _vec_counts(path) == (0, 0)
    assert endpoint_calls == []

    # Before local output is observed, ranking with no vectors is cleanly lexical_only
    # and coverage remains UNKNOWN (never guessed from EMBED_DIM=2).
    candidates = [{"rowid": rowid, "layer": "episodic", "key": "task:sym",
                   "value": {"text": "symbolic dim body"}}]
    _, vector_used_before = server._rank_middle(list(candidates), "symbolic dim")
    assert vector_used_before is False
    assert server.vector_coverage()["status"] == CoverageStatus.UNKNOWN

    # Full retrieval runs the real local 384-d embedder, observes 384-d from actual
    # local output, and serves hybrid retrieval (never rejecting the 384-d query).
    retrieval = server.retrieve_ranked(SCOPE, "symbolic dim", "implementer", 10, 10000)
    assert server.fallback_count == 0
    assert retrieval["mode"] == "hybrid"
    assert any(row["key"] == "task:sym" for row in retrieval["middle"])
    cov_after = server.vector_coverage()
    assert cov_after["status"] == CoverageStatus.KNOWN
    assert cov_after["dimension"] == 384
    assert cov_after["covered"] == 1
    assert cov_after["missing"] == 0

    # Even after local 384-d is observed, endpoint backfill returning 2-d vectors is refused.
    _put(path, "task:sym2", "second symbolic row")
    rowid2, _, _ = _row_meta(path, "task:sym2")
    assert server.backfill_vectors() == 0
    assert server.last_backfill_stats["skipped_unusable"] >= 1
    assert server.last_backfill_stats["failed"] >= 1
    assert server.last_backfill_stats["finished"] is False
    assert _vec_row(path, "adr001_vec", rowid2) is None
    assert len(endpoint_calls) >= 1
    cov_final = server.vector_coverage()
    assert cov_final["status"] == CoverageStatus.KNOWN
    assert cov_final["dimension"] == 384
    assert cov_final["covered"] == 1
    assert cov_final["missing"] == 1


def test_local_output_not_yet_observed_stays_unknown_even_with_embed_dim_env(
    tmp_path, monkeypatch
):
    """Symbolic ONNX local-only store with AGENT_CREW_MEMORY_EMBED_DIM=2 set must
    stay UNKNOWN until an actual local output is observed — even if 2-d vectors
    already sit in adr001_vec. Once local backfill observes 384-d, it repairs the
    unusable 2-d row to 384-d."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim="hidden", actual_dim=384)
    path = str(tmp_path / "unobserved.db")
    HybridMemoryStorage(path)
    _put(path, "task:unobs", "unobserved body")
    rowid, primary, _ = _row_meta(path, "task:unobs")
    sha = _content_sha_with_prefix(primary, "")
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
            (rowid, "e5-symbolic", sha, _pack([0.6, 0.8])),
        )
        db.commit()

    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "model.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "tokenizer.json"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "e5-symbolic")
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_DIM", "2")

    store = HybridMemoryStorage(path)
    assert store.embedder.dimension is None
    assert store.serving_model().dimension is None
    cov_before = store.vector_coverage()
    assert cov_before["status"] == CoverageStatus.UNKNOWN
    assert cov_before["reason"] == "UNKNOWN_DIMENSION"
    assert cov_before["covered"] is None
    assert cov_before["missing"] is None

    # Direct _rank_middle with pre-existing 2-d vector: local 384-d query observes 384-d,
    # refuses the 2-d stored row, and degrades cleanly to lexical_only (no fallback).
    candidates = [{"rowid": rowid, "layer": "episodic", "key": "task:unobs",
                   "value": {"text": "unobserved body"}}]
    _, vector_used = store._rank_middle(list(candidates), "unobserved")
    assert vector_used is False
    cov_observed = store.vector_coverage()
    assert cov_observed["status"] == CoverageStatus.KNOWN
    assert cov_observed["dimension"] == 384
    assert cov_observed["covered"] == 0
    assert cov_observed["missing"] == 1

    # Local backfill now repairs the 2-d row to a real 384-d vector.
    assert store.backfill_vectors() == 1
    assert store.last_backfill_stats["finished"] is True
    cov_repaired = store.vector_coverage()
    assert cov_repaired["status"] == CoverageStatus.KNOWN
    assert cov_repaired["dimension"] == 384
    assert cov_repaired["covered"] == 1
    assert cov_repaired["missing"] == 0
    _, vector_used_after = store._rank_middle(list(candidates), "unobserved")
    assert vector_used_after is True


def test_conflicting_local_dimension_metadata_returns_typed_conflict_and_blocks_all_paths(
    tmp_path, monkeypatch
):
    """Conflicting local dimension metadata (attribute disagreement or attribute vs
    static ONNX output shape) must fail closed as typed CONFLICT (distinct from
    UNKNOWN), refuse writes, coverage, lazy embed, and ranking scoring."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim=384, actual_dim=384)
    path = str(tmp_path / "conflict.db")
    HybridMemoryStorage(path)
    _put(path, "task:conf", "conflict body")
    rowid, primary, _ = _row_meta(path, "task:conf")
    digest = _content_sha_with_prefix(primary, "")

    # Case 1: Declared attributes disagree (dimension=384 vs embedding_dim=2).
    conflicting = ConfigurableEmbedder(model_id="e5-conflict", dimension=384, vector=[1.0] + [0.0] * 383)
    conflicting.embedding_dim = 2
    auth1 = resolve_local_dimension_metadata(conflicting)
    assert auth1.state == DimensionState.CONFLICT
    assert auth1.state != DimensionState.UNKNOWN

    store1 = HybridMemoryStorage(path, embedder=conflicting)
    assert store1.serving_model().dimension_state == DimensionState.CONFLICT
    assert store1.serving_model().is_conflict is True
    assert store1.serving_model().is_known is False

    cov1 = store1.vector_coverage()
    assert cov1["status"] == CoverageStatus.CONFLICT
    assert cov1["status"] != CoverageStatus.UNKNOWN
    assert cov1["reason"] == "CONFLICTING_DIMENSION"
    assert cov1["covered"] is None
    assert cov1["missing"] is None
    assert store1.vector_status()["vec_rows"] is None
    assert store1.backfill_vectors() == 0
    assert store1.last_backfill_stats["finished"] is False
    assert store1.last_backfill_stats["remaining"] is None
    assert store1.last_backfill_stats["coverage"]["status"] == CoverageStatus.CONFLICT
    # Direct write, lazy embed, and ranking all refuse on CONFLICT.
    direct_stats = {"embedded": 0, "skipped_locked": 0, "skipped_stale": 0, "skipped_unusable": 0}
    store1._write_vectors_if_current(
        [(rowid, "e5-conflict", [("adr001_vec", digest, [1.0] + [0.0] * 383)])],
        model_attr="model_id", embedder=conflicting, stats=direct_stats,
    )
    assert direct_stats["embedded"] == 0
    assert direct_stats["skipped_unusable"] == 1
    assert store1._lazy_embed([{"rowid": rowid}], time.perf_counter() + 5) == 1
    assert _vec_counts(path) == (0, 0)
    # Pre-seed a vector row and verify _rank_middle refuses scoring under CONFLICT.
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
            (rowid, "e5-conflict", digest, _pack([1.0] + [0.0] * 383)),
        )
        db.commit()
    candidates = [{"rowid": rowid, "layer": "episodic", "key": "task:conf",
                   "value": {"text": "conflict body"}}]
    _, vector_used = store1._rank_middle(list(candidates), "conflict")
    assert vector_used is False
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM adr001_vec")
        db.commit()

    # Case 2: OnnxMiniLMEmbedder with static 384 whose .dimension was tampered to 2.
    onnx_embedder = OnnxMiniLMEmbedder("m.onnx", "tok.json", "e5-conflict")
    assert onnx_embedder.dimension == 384
    onnx_embedder.dimension = 2
    store2 = HybridMemoryStorage(path, embedder=onnx_embedder)
    cov2 = store2.vector_coverage()
    assert cov2["status"] == CoverageStatus.CONFLICT
    assert cov2["status"] != CoverageStatus.UNKNOWN
    assert cov2["reason"] == "CONFLICTING_DIMENSION"
    assert cov2["covered"] is None
    assert store2.backfill_vectors() == 0
    assert store2.last_backfill_stats["finished"] is False
    assert _vec_counts(path) == (0, 0)


def test_endpoint_embedder_never_trusted_as_retrieval_identity(tmp_path, monkeypatch):
    """Even if an EndpointEmbedder is explicitly passed as embedder=, retrieval
    identity must remain UNKNOWN (NO_SERVING_MODEL) and no writes or endpoint calls occur."""
    _clear_embed_env(monkeypatch)
    path = str(tmp_path / "ep_as_retrieval.db")
    HybridMemoryStorage(path)
    _put(path, "task:ep", "endpoint as retrieval")

    called = []
    monkeypatch.setattr(
        memory_hybrid.urllib.request,
        "urlopen",
        lambda *_a, **_k: (called.append(1), _JsonBytesResponse(b'{"embeddings": [[0.6, 0.8]]}'))[1],
    )
    ep = EndpointEmbedder("http://127.0.0.1:9999/embed", "e5-endpoint", dimension=2)
    store = HybridMemoryStorage(path, embedder=ep)
    cov = store.vector_coverage()
    assert cov["status"] == CoverageStatus.UNKNOWN
    assert cov["reason"] == "NO_SERVING_MODEL"
    assert cov["covered"] is None
    assert store.backfill_vectors() == 0
    assert store.last_backfill_stats["finished"] is False
    assert store.last_backfill_stats["remaining"] is None
    retrieval = store.retrieve_ranked(SCOPE, "endpoint as retrieval", "implementer", 10, 10000)
    assert retrieval["mode"] == "lexical_only"
    assert called == []
    assert _vec_counts(path) == (0, 0)


def test_every_embed_dimension_reader_is_audited_and_isolated_from_retrieval():
    """Structural AST guard: AGENT_CREW_MEMORY_EMBED_DIM and configured_embed_dimension()
    may ONLY be read by EndpointEmbedder construction (configured_write_embedder), never
    by OnnxMiniLMEmbedder or serving_model; _onnx_output_dimension() is only read by
    trusted local metadata readers."""
    cfg_dim_callers: set[tuple[str, str]] = set()
    onnx_dim_callers: set[tuple[str, str]] = set()
    env_dim_readers: set[tuple[str, str]] = set()

    def _scan(path_name: str, owner: str, nodes: list[ast.AST]) -> None:
        for stmt in nodes:
            for child in ast.walk(stmt):
                if isinstance(child, ast.Call):
                    name = (child.func.id if isinstance(child.func, ast.Name)
                            else child.func.attr if isinstance(child.func, ast.Attribute)
                            else None)
                    if name == "configured_embed_dimension":
                        cfg_dim_callers.add((path_name, owner))
                    elif name == "_onnx_output_dimension":
                        onnx_dim_callers.add((path_name, owner))
                elif (isinstance(child, ast.Constant)
                      and child.value == "AGENT_CREW_MEMORY_EMBED_DIM"):
                    env_dim_readers.add((path_name, owner))

    for root in (REPO_ROOT / "src" / "agent_crew", REPO_ROOT / "scripts"):
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for top in tree.body:
                if isinstance(top, ast.ClassDef):
                    for node in top.body:
                        if isinstance(node, ast.FunctionDef):
                            body = list(node.body)
                            if (body and isinstance(body[0], ast.Expr)
                                    and isinstance(body[0].value, ast.Constant)
                                    and isinstance(body[0].value.value, str)):
                                body = body[1:]
                            _scan(path.name, f"{top.name}.{node.name}", body)
                        else:
                            _scan(path.name, top.name, [node])
                elif isinstance(top, ast.FunctionDef):
                    body = list(top.body)
                    if (body and isinstance(body[0], ast.Expr)
                            and isinstance(body[0].value, ast.Constant)
                            and isinstance(body[0].value.value, str)):
                        body = body[1:]
                    _scan(path.name, top.name, body)
                else:
                    _scan(path.name, "<module>", [top])

    assert cfg_dim_callers == {("memory_hybrid.py", "configured_write_embedder")}
    assert env_dim_readers == {("memory_hybrid.py", "configured_embed_dimension")}
    assert onnx_dim_callers == {
        ("eval_embedding_models.py", "EvalOnnxEmbedder.__init__"),
        ("memory_hybrid.py", "OnnxMiniLMEmbedder.__init__"),
        ("memory_hybrid.py", "resolve_local_dimension_metadata"),
    }


# ── 8. Eval path dimension authority, ranking usability & AST BLOB guard ──


def _find_blob_dimension_derivations(source: str, filename: str) -> list[str]:
    """AST guard: detect any dimension derivation from a stored BLOB (#741).

    Flags:
    1. Any call to ``_decode_vector`` outside ``memory_hybrid.py``'s two audited
       functions (``_parse_usable_vector``, ``validate_local_output_dimension``).
    2. Any call to ``frombytes`` / ``frombuffer`` outside ``memory_hybrid.py::_decode_vector``.
    3. Any ``ServingModel(...)`` construction outside ``memory_hybrid.py``'s
       audited authority functions (``HybridMemoryStorage.serving_model``,
       ``probe_local_serving_model``).
    4. Inside any function referencing ``adr001_vec`` / ``adr001_vec_gloss``:
       any call to ``_decode_vector`` / ``frombytes`` / ``frombuffer`` /
       ``struct.unpack``, any ``ServingModel(...)`` call, or any dimension
       assignment derived from ``len(...)`` or ``.shape``.
    5. Anywhere in a module: assigning a dimension target (``dim``, ``dimension``,
       ``embedding_dim``, ``_observed_dimension``) or ``ServingModel(..., dimension=...)``
       from ``len(...) // 4``, ``len(...) / 4``, or from ``len(x)`` / ``x.shape[...]``
       where ``x`` was produced by ``_decode_vector``, ``frombytes``, ``frombuffer``,
       or ``unpack`` (outside ``memory_hybrid.py::validate_local_output_dimension``).
    """
    table_ref = re.compile(r"\badr001_vec(?:_gloss)?\b")
    dim_target_names = {"dim", "dimension", "embedding_dim", "_observed_dimension"}
    allowed_decode = {
        ("memory_hybrid.py", "_parse_usable_vector"),
        ("memory_hybrid.py", "validate_local_output_dimension"),
    }
    allowed_frombytes = {("memory_hybrid.py", "_decode_vector")}
    allowed_serving_ctor = {
        ("memory_hybrid.py", "HybridMemoryStorage.serving_model"),
        ("memory_hybrid.py", "probe_local_serving_model"),
    }
    allowed_validated_output = {("memory_hybrid.py", "validate_local_output_dimension")}

    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _call_name(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None

    def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
        if (stmts and isinstance(stmts[0], ast.Expr)
                and isinstance(stmts[0].value, ast.Constant)
                and isinstance(stmts[0].value.value, str)):
            return stmts[1:]
        return stmts

    def _uses_vec_table(stmts: list[ast.stmt]) -> bool:
        for stmt in stmts:
            for child in ast.walk(stmt):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    if table_ref.search(child.value):
                        return True
        return False

    def _expr_is_byte_dim_math(expr: ast.AST) -> bool:
        for child in ast.walk(expr):
            if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.FloorDiv, ast.Div)):
                if (isinstance(child.right, ast.Constant) and child.right.value == 4
                        and isinstance(child.left, ast.Call)
                        and _call_name(child.left) == "len"):
                    return True
        return False

    def _expr_reads_len_or_shape(expr: ast.AST, tracked_vars: set[str] | None = None) -> bool:
        for child in ast.walk(expr):
            if isinstance(child, ast.Call) and _call_name(child) == "len" and child.args:
                if tracked_vars is None:
                    return True
                arg = child.args[0]
                if isinstance(arg, ast.Name) and arg.id in tracked_vars:
                    return True
                if isinstance(arg, ast.Call) and _call_name(arg) in {
                    "_decode_vector", "frombuffer", "unpack",
                }:
                    return True
            if isinstance(child, ast.Attribute) and child.attr == "shape":
                if tracked_vars is None:
                    return True
                if isinstance(child.value, ast.Name) and child.value.id in tracked_vars:
                    return True
                if isinstance(child.value, ast.Call) and _call_name(child.value) in {
                    "_decode_vector", "frombuffer", "unpack",
                }:
                    return True
        return False

    def _target_is_dim(target: ast.AST) -> bool:
        if isinstance(target, ast.Name):
            return target.id in dim_target_names
        if isinstance(target, ast.Attribute):
            return target.attr in dim_target_names
        return False

    def _inspect_owner(owner: str, stmts: list[ast.stmt]) -> None:
        key = (filename, owner)
        touches_vec_table = _uses_vec_table(stmts)
        decoded_vars: set[str] = set()

        # Pass 1: collect local variables produced by decoding/unpacking bytes.
        for stmt in stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Assign):
                    if isinstance(node.value, ast.Call) and _call_name(node.value) in {
                        "_decode_vector", "frombuffer", "unpack",
                    }:
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                decoded_vars.add(tgt.id)
                elif isinstance(node, ast.Call) and _call_name(node) == "frombytes":
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                        decoded_vars.add(node.func.value.id)

        # Pass 2: enforce structural invariants.
        for stmt in stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    cname = _call_name(node)
                    if cname == "_decode_vector" and key not in allowed_decode:
                        violations.append(f"{filename}:{node.lineno} ({owner}): unauthorized _decode_vector")
                    if cname in {"frombytes", "frombuffer"} and key not in allowed_frombytes:
                        violations.append(f"{filename}:{node.lineno} ({owner}): unauthorized {cname}")
                    if cname == "ServingModel" and key not in allowed_serving_ctor:
                        violations.append(f"{filename}:{node.lineno} ({owner}): unauthorized ServingModel()")
                    if touches_vec_table and cname in {"_decode_vector", "frombytes", "frombuffer", "unpack"}:
                        violations.append(f"{filename}:{node.lineno} ({owner}): blob decode in adr001_vec accessor")
                    if cname == "ServingModel":
                        for kw in node.keywords:
                            if kw.arg == "dimension" and (
                                _expr_is_byte_dim_math(kw.value)
                                or (key not in allowed_validated_output
                                    and _expr_reads_len_or_shape(kw.value, decoded_vars))
                            ):
                                violations.append(
                                    f"{filename}:{node.lineno} ({owner}): ServingModel dimension derived from decoded BLOB"
                                )
                elif isinstance(node, ast.Assign):
                    if any(_target_is_dim(tgt) for tgt in node.targets):
                        if _expr_is_byte_dim_math(node.value):
                            violations.append(
                                f"{filename}:{node.lineno} ({owner}): dimension derived via len(blob)//4"
                            )
                        if (key not in allowed_validated_output
                                and _expr_reads_len_or_shape(node.value, decoded_vars)):
                            violations.append(
                                f"{filename}:{node.lineno} ({owner}): dimension derived from decoded BLOB"
                            )
                        if touches_vec_table and _expr_reads_len_or_shape(node.value):
                            violations.append(
                                f"{filename}:{node.lineno} ({owner}): dimension derived from shape/len inside adr001_vec accessor"
                            )

    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            for node in top.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _inspect_owner(f"{top.name}.{node.name}", _strip_docstring(list(node.body)))
                else:
                    _inspect_owner(top.name, [node])
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _inspect_owner(top.name, _strip_docstring(list(top.body)))
        else:
            _inspect_owner("<module>", [top])

    return violations


def test_ast_guard_forbids_dimension_derivation_from_stored_blob():
    """Rule (5): AST guard passes on all production/script code and fails on any
    new dimension derivation from a stored BLOB anywhere."""
    all_violations: list[str] = []
    for root in (REPO_ROOT / "src" / "agent_crew", REPO_ROOT / "scripts"):
        for path in sorted(root.rglob("*.py")):
            all_violations.extend(
                _find_blob_dimension_derivations(path.read_text(), path.name)
            )
    assert all_violations == []

    # Mutation self-tests: every stored-BLOB dimension derivation pattern MUST fail the guard.
    bad_snippets = {
        "eval_first_cached_vector_fallback": """
def preembed_vectors(db, model_id):
    rows = db.execute("SELECT v.vec FROM adr001_vec v").fetchall()
    for (stored_vec,) in rows:
        decoded = _decode_vector(stored_vec)
        dim = len(decoded)
    return ServingModel(model_id=model_id, dimension=dim)
""",
        "raw_frombytes_dim": """
from array import array
def infer_dim(blob):
    arr = array("f")
    arr.frombytes(blob)
    dimension = len(arr)
    return dimension
""",
        "numpy_frombuffer_shape_dim": """
import numpy as np
def infer_dim(blob):
    dim = np.frombuffer(blob, dtype=np.float32).shape[0]
    return dim
""",
        "byte_length_div4_dim": """
def infer_dim(stored_vec):
    dim = len(stored_vec) // 4
    return dim
""",
        "direct_serving_model_in_reader": """
def sneaky_reader(db, model_id):
    row = db.execute("SELECT vec FROM adr001_vec LIMIT 1").fetchone()
    return ServingModel(model_id=model_id, dimension=len(row[0]) // 4)
""",
    }
    for name, snippet in bad_snippets.items():
        found = _find_blob_dimension_derivations(snippet, f"{name}.py")
        assert found, f"AST guard missed stored-BLOB dimension derivation: {name}"


def test_validate_local_output_dimension_refuses_stored_blobs_at_runtime():
    """Rule (1) runtime defense-in-depth: raw bytes/bytearray/memoryview (stored BLOBs)
    can never establish or observe a retrieval dimension."""
    embedder = ConfigurableEmbedder(model_id="e5-sym", dimension=None)
    blob = _pack([0.6, 0.8])
    for raw in (blob, bytearray(blob), memoryview(blob)):
        auth = validate_local_output_dimension(embedder, raw)
        assert auth.state == DimensionState.UNKNOWN
        assert auth.dimension is None


def test_eval_resumed_same_model_wrong_dimension_copy_gives_unknown_and_refuses_scoring(
    tmp_path, monkeypatch
):
    """Rule (3) & (4): resumed COPY with same model_id, symbolic ONNX metadata,
    actual local output 384, and cached 2-vector must return UNKNOWN and refuse
    scoring — NEVER certify embedded=total."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim="hidden", actual_dim=384)

    source = tmp_path / "source.db"
    workdir = tmp_path / "resume_work"
    workdir.mkdir()
    HybridMemoryStorage(str(source), embedder=None)
    _put(str(source), "owner:sym", "symbolic resume body", layer="authoritative")

    # Pre-create the resumed per-model copy with a matching model_id + content_sha
    # but a 2-d cached vector (the exact counterexample from c7524471490).
    resumed_copy = workdir / "e5-symbolic.db"
    eval_embedding_models.copy_database(source, resumed_copy)
    with sqlite3.connect(resumed_copy) as db:
        rowid, body = db.execute(
            "SELECT m.rowid, f.body FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid"
        ).fetchone()
        sha = hashlib.sha256(body.encode()).hexdigest()
        db.execute(
            "INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
            (rowid, "e5-symbolic", sha, _pack([0.6, 0.8])),
        )
        db.commit()

    sym_embedder = OnnxMiniLMEmbedder("m.onnx", "tok.json", "e5-symbolic")
    assert sym_embedder.dimension is None
    assert len(sym_embedder.embed_kind("probe", "query")) == 384

    # Direct preembed_vectors call must refuse to certify embedded=total.
    direct_cov = eval_embedding_models.preembed_vectors(
        resumed_copy, sym_embedder, "e5-symbolic", probe_text="symbolic resume"
    )
    assert direct_cov["status"] == CoverageStatus.UNKNOWN
    assert direct_cov["status"] != CoverageStatus.CONFLICT
    assert direct_cov["embedded"] is None
    assert direct_cov["total"] == 1

    # Full score_model(..., resume=True) must report UNKNOWN and refuse to score.
    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (sym_embedder, 100))
    cases = {
        "owner_cases": [{"project": "test", "query": "symbolic resume", "expected": ["owner:sym"]}],
        "task_cases": [],
    }
    row = eval_embedding_models.score_model(
        source, workdir, "e5-symbolic", cases, tmp_path,
        k=10, byte_budget=65536, resume=True,
    )
    assert row["status"] == CoverageStatus.UNKNOWN
    assert row["scoring_refused"] is True
    assert row["owner_hits"] is None
    assert row["task_hits"] is None
    assert row["p95_retrieve_ms"] is None
    assert row["retrieval_modes"] == {}
    assert row["vector_coverage"]["status"] == CoverageStatus.UNKNOWN
    assert row["vector_coverage"]["embedded"] is None
    assert row["vector_coverage"]["total"] == 1

    # choose_model must never select a refused row.
    lexical = {"model_id": "lexical_only", "owner_hits": 0, "task_hits": 0,
               "p95_retrieve_ms": 1.0, "model_size_bytes": 0}
    assert eval_embedding_models.choose_model([lexical, row]) is None

    # Verify the cached 2-vector was not silently overwritten and ranking rejects it.
    with sqlite3.connect(resumed_copy) as db:
        blob = db.execute("SELECT vec FROM adr001_vec WHERE rowid=?", (rowid,)).fetchone()[0]
    assert blob == _pack([0.6, 0.8])
    store = HybridMemoryStorage(str(resumed_copy), embedder=sym_embedder)
    _, vector_used = store._rank_middle(
        [{"rowid": rowid, "layer": "authoritative", "key": "owner:sym",
          "value": {"text": "symbolic resume body"}}],
        "symbolic resume",
    )
    assert vector_used is False


def test_eval_conflicting_local_metadata_gives_typed_conflict_and_refuses_scoring(
    tmp_path, monkeypatch
):
    """Rule (2) & (4): conflicting local metadata in eval gives typed CONFLICT
    (distinct from UNKNOWN), writes nothing, and refuses scoring — even when
    cached vectors exist."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim=384, actual_dim=384)

    source = tmp_path / "source.db"
    workdir = tmp_path / "conflict_work"
    workdir.mkdir()
    HybridMemoryStorage(str(source), embedder=None)
    _put(str(source), "owner:conf", "conflict eval body", layer="authoritative")

    resumed_copy = workdir / "e5-conflict.db"
    eval_embedding_models.copy_database(source, resumed_copy)
    with sqlite3.connect(resumed_copy) as db:
        rowid, body = db.execute(
            "SELECT m.rowid, f.body FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid"
        ).fetchone()
        sha = hashlib.sha256(body.encode()).hexdigest()
        db.execute(
            "INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) VALUES(?,?,?,?)",
            (rowid, "e5-conflict", sha, _pack([0.6, 0.8])),
        )
        db.commit()

    # Case A: Static ONNX metadata (384) conflicts with declared attribute (2).
    conflicting = OnnxMiniLMEmbedder("m.onnx", "tok.json", "e5-conflict")
    conflicting.dimension = 2
    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (conflicting, 100))
    cases = {
        "owner_cases": [{"project": "test", "query": "conflict eval", "expected": ["owner:conf"]}],
        "task_cases": [],
    }
    row = eval_embedding_models.score_model(
        source, workdir, "e5-conflict", cases, tmp_path,
        k=10, byte_budget=65536, resume=True,
    )
    assert row["status"] == CoverageStatus.CONFLICT
    assert row["status"] != CoverageStatus.UNKNOWN
    assert row["scoring_refused"] is True
    assert row["owner_hits"] is None
    assert row["task_hits"] is None
    assert row["retrieval_modes"] == {}
    assert row["vector_coverage"]["status"] == CoverageStatus.CONFLICT
    assert row["vector_coverage"]["embedded"] is None

    # Case B: Declared local metadata (384) disagrees with actual live probe output (2).
    bad_live = ConfigurableEmbedder(model_id="e5-conflict-live", dimension=384, vector=[0.6, 0.8])
    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (bad_live, 100))
    row_live = eval_embedding_models.score_model(
        source, workdir, "e5-conflict-live", cases, tmp_path,
        k=10, byte_budget=65536, resume=False,
    )
    assert row_live["status"] == CoverageStatus.CONFLICT
    assert row_live["scoring_refused"] is True
    assert row_live["vector_coverage"]["status"] == CoverageStatus.CONFLICT
    assert row_live["vector_coverage"]["embedded"] is None


def test_eval_unknown_dimension_no_metadata_no_validated_output_refuses_writes_and_scoring(
    tmp_path, monkeypatch
):
    """Rule (2) & (3): no metadata and no validated output (zero-norm probe or
    endpoint embedder) gives typed UNKNOWN (distinct from CONFLICT), writes
    nothing, and refuses scoring."""
    _clear_embed_env(monkeypatch)
    source = tmp_path / "source.db"
    workdir = tmp_path / "unknown_work"
    workdir.mkdir()
    HybridMemoryStorage(str(source), embedder=None)
    _put(str(source), "owner:unk", "unknown eval body", layer="authoritative")

    cases = {
        "owner_cases": [{"project": "test", "query": "unknown eval", "expected": ["owner:unk"]}],
        "task_cases": [],
    }

    # Case A: Local embedder with no metadata whose probe returns unusable zero vector.
    zero_embedder = ConfigurableEmbedder(model_id="e5-zero", dimension=None, vector=[0.0, 0.0])
    # Also verify HybridMemoryStorage refuses writes, coverage and scoring as typed UNKNOWN.
    zero_store = HybridMemoryStorage(str(source), embedder=zero_embedder)
    zero_cov = zero_store.vector_coverage()
    assert zero_cov["status"] == CoverageStatus.UNKNOWN
    assert zero_cov["status"] != CoverageStatus.CONFLICT
    assert zero_cov["covered"] is None
    assert zero_store.backfill_vectors() == 0
    assert zero_store.last_backfill_stats["finished"] is False
    assert zero_store.last_backfill_stats["coverage"]["status"] == CoverageStatus.UNKNOWN
    rowid_u, primary_u, _ = _row_meta(str(source), "owner:unk")
    digest_u = _content_sha_with_prefix(primary_u, "")
    direct_stats = {"embedded": 0, "skipped_locked": 0, "skipped_stale": 0, "skipped_unusable": 0}
    zero_store._write_vectors_if_current(
        [(rowid_u, "e5-zero", [("adr001_vec", digest_u, [0.6, 0.8])])],
        model_attr="model_id", embedder=zero_embedder, stats=direct_stats,
    )
    assert direct_stats["embedded"] == 0
    assert direct_stats["skipped_unusable"] == 1
    assert _vec_counts(str(source)) == (0, 0)
    _, zero_vec_used = zero_store._rank_middle(
        [{"rowid": rowid_u, "layer": "authoritative", "key": "owner:unk",
          "value": {"text": "unknown eval body"}}],
        "unknown eval",
    )
    assert zero_vec_used is False

    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (zero_embedder, 50))
    row_zero = eval_embedding_models.score_model(
        source, workdir, "e5-zero", cases, tmp_path, k=10, byte_budget=65536
    )
    assert row_zero["status"] == CoverageStatus.UNKNOWN
    assert row_zero["status"] != CoverageStatus.CONFLICT
    assert row_zero["scoring_refused"] is True
    assert row_zero["owner_hits"] is None
    assert row_zero["retrieval_modes"] == {}
    assert row_zero["vector_coverage"]["status"] == CoverageStatus.UNKNOWN
    assert row_zero["vector_coverage"]["embedded"] is None
    assert _vec_counts(str(workdir / "e5-zero.db")) == (0, 0)

    # Case B: EndpointEmbedder with EMBED_DIM=2 is never a retrieval authority in eval.
    ep_embedder = EndpointEmbedder("http://127.0.0.1:9999/embed", "e5-ep", dimension=2)
    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (ep_embedder, 50))
    row_ep = eval_embedding_models.score_model(
        source, workdir, "e5-ep", cases, tmp_path, k=10, byte_budget=65536
    )
    assert row_ep["status"] == CoverageStatus.UNKNOWN
    assert row_ep["scoring_refused"] is True
    assert row_ep["vector_coverage"]["reason"] == "NO_SERVING_MODEL"
    assert _vec_counts(str(workdir / "e5-ep.db")) == (0, 0)


def test_eval_agreeing_resume_with_trusted_static_onnx_metadata_passes_without_reembed(
    tmp_path, monkeypatch
):
    """Positive control: agreeing-dimension resume with trusted local ONNX metadata
    verifies ranking usability via probe and reuses cached vectors cleanly."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim=384, actual_dim=384)

    source = tmp_path / "source.db"
    workdir = tmp_path / "agree_work"
    workdir.mkdir()
    HybridMemoryStorage(str(source), embedder=None)
    _put(str(source), "owner:ok", "agreeing onnx body", layer="authoritative")

    onnx_embedder = OnnxMiniLMEmbedder("m.onnx", "tok.json", "e5-static-384")
    assert onnx_embedder.dimension == 384
    passage_calls = []
    orig_embed_kind = onnx_embedder.embed_kind

    def tracked_embed_kind(text, kind):
        if kind == "passage":
            passage_calls.append(text)
        return orig_embed_kind(text, kind)

    onnx_embedder.embed_kind = tracked_embed_kind
    monkeypatch.setattr(eval_embedding_models, "download_model", lambda *_a: (onnx_embedder, 100))
    cases = {
        "owner_cases": [{"project": "test", "query": "agreeing onnx", "expected": ["owner:ok"]}],
        "task_cases": [],
    }
    first = eval_embedding_models.score_model(
        source, workdir, "e5-static-384", cases, tmp_path,
        k=10, byte_budget=65536, resume=False,
    )
    assert first["vector_coverage"] == {"embedded": 1, "total": 1}
    assert first["retrieval_modes"] == {"hybrid": 1}
    assert first["owner_hits"] == 1
    assert len(passage_calls) == 1

    resumed = eval_embedding_models.score_model(
        source, workdir, "e5-static-384", cases, tmp_path,
        k=10, byte_budget=65536, resume=True,
    )
    assert resumed["vector_coverage"] == {"embedded": 1, "total": 1}
    assert resumed["retrieval_modes"] == {"hybrid": 1}
    assert resumed["owner_hits"] == 1
    assert len(passage_calls) == 1


@pytest.mark.parametrize("embed_dim", [None, "384"], ids=["embed_dim_unset", "embed_dim_384"])
def test_backfill_cli_agreeing_endpoint_and_local_onnx_writes_usable_vectors(
    tmp_path, monkeypatch, capsys, embed_dim
):
    """Positive control: when endpoint and local ONNX agree on model_id,
    dimension and passage_prefix, CLI writes via endpoint and server agrees."""
    _clear_embed_env(monkeypatch)
    _install_fake_onnx(monkeypatch, output_dim=384)
    path = str(tmp_path / "agree.db")
    HybridMemoryStorage(path)
    _put(path, "auth:ok", "agreeing body", layer="authoritative", gloss="agreeing gloss")

    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "model.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "tokenizer.json"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "multilingual-e5-small")
    monkeypatch.setenv("AGENT_CREW_MEMORY_PASSAGE_PREFIX", "passage: ")
    if embed_dim is not None:
        monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_DIM", embed_dim)

    unit_384 = [1.0] + [0.0] * 383
    payload = json.dumps({"embeddings": [unit_384]}).encode()
    endpoint_calls = []

    def fake_urlopen(request, timeout):
        endpoint_calls.append(json.loads(request.data))
        return _JsonBytesResponse(payload)

    monkeypatch.setattr(memory_hybrid.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])

    rc = backfill_memory_vectors.main()
    cli_out = json.loads(capsys.readouterr().out)

    server = HybridMemoryStorage(path)
    server_cov = server.vector_coverage()

    assert rc == 0
    assert cli_out["embedded"] == 1
    assert cli_out["finished"] is True
    assert cli_out["remaining"] == 0
    assert cli_out["model_id"] == "multilingual-e5-small"
    assert cli_out["coverage"]["status"] == CoverageStatus.KNOWN
    assert cli_out["coverage"]["dimension"] == 384
    assert cli_out["coverage"]["targets"] == 2
    assert cli_out["coverage"]["covered"] == 2
    assert cli_out["coverage"]["missing"] == 0
    assert _coverage_without_as_of(cli_out["coverage"]) == _coverage_without_as_of(server_cov)
    assert _vec_counts(path) == (1, 1)
    assert len(endpoint_calls) == 2
    assert all(call["input"].startswith("passage: ") for call in endpoint_calls)
