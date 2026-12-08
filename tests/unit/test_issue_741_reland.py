"""#741 re-land: ORT thread pin, /health vector readback, v1-store upgrade."""
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import HybridMemoryStorage, OnnxMiniLMEmbedder
from agent_crew.memory_runtime import MemoryRecord, MemoryScope


class StubEmbedder:
    dimension = 2

    def __init__(self, model_id="fixture-v1"):
        self.model_id = model_id
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return [1.0, 0.5]


def _fake_ort(monkeypatch):
    captured = {}
    # The real pin writes os.environ, which monkeypatch would not restore.
    monkeypatch.setattr(memory_hybrid, "pin_native_thread_pools", lambda: None)

    class Session:
        def __init__(self, _path, sess_options=None, providers=None):
            captured["options"] = sess_options
            captured["providers"] = providers

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(InferenceSession=Session, SessionOptions=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(
        Tokenizer=SimpleNamespace(from_file=lambda _p: None)))
    return captured


def test_onnx_session_threads_default_to_one(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_MEMORY_ONNX_THREADS", raising=False)
    captured = _fake_ort(monkeypatch)
    OnnxMiniLMEmbedder("model", "tokens", "e5")
    assert captured["options"].intra_op_num_threads == 1
    assert captured["options"].inter_op_num_threads == 1
    assert captured["providers"] == ["CPUExecutionProvider"]


@pytest.mark.parametrize("raw,expected", [("4", 4), ("0", 1), ("junk", 1)])
def test_onnx_session_threads_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_THREADS", raw)
    captured = _fake_ort(monkeypatch)
    OnnxMiniLMEmbedder("model", "tokens", "e5")
    assert captured["options"].intra_op_num_threads == expected
    assert captured["options"].inter_op_num_threads == expected


def test_vector_status_reports_model_and_cached_count(tmp_path, monkeypatch):
    store = HybridMemoryStorage(str(tmp_path / "m.db"), embedder=StubEmbedder("e5-small"))
    store.put(MemoryRecord("decision", "d1", {"text": "alpha"}, MemoryScope(project="p")))
    store.backfill_vectors()
    status = store.vector_status()
    coverage = status.pop("coverage")
    assert status == {"model_id": "e5-small", "write_model_id": "e5-small",
                      "vec_rows": 1, "embedder_error": "", "lazy_embed_skipped_locked": 0}
    assert (coverage["model_id"], coverage["targets"], coverage["covered"],
            coverage["missing"]) == ("e5-small", 1, 1, 0)
    store.put(MemoryRecord("decision", "d2", {"text": "beta"}, MemoryScope(project="p")))
    store.backfill_vectors()
    assert store.vector_status()["vec_rows"] == 1  # cached
    monkeypatch.setattr(memory_hybrid, "VECTOR_STATUS_TTL_SECONDS", 0.0)
    assert store.vector_status()["vec_rows"] == 2


def test_vector_status_without_embedder_is_empty_model(tmp_path, monkeypatch):
    for name in ("AGENT_CREW_MEMORY_ONNX_PATH", "AGENT_CREW_MEMORY_EMBED_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    store = HybridMemoryStorage(str(tmp_path / "m.db"))
    status = store.vector_status()
    assert status["model_id"] == ""
    assert status["vec_rows"] is None
    assert status["coverage"]["status"] == "UNKNOWN"
    assert status["coverage"]["reason"] == "NO_SERVING_MODEL"


def test_embedder_init_failure_is_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_hybrid, "EMBEDDER_INIT_ERROR", "")
    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "missing.json"))

    def boom(*_a, **_k):
        raise RuntimeError("no model")
    monkeypatch.setattr(memory_hybrid, "OnnxMiniLMEmbedder", boom)
    store = HybridMemoryStorage(str(tmp_path / "m.db"))
    status = store.vector_status()
    assert status["model_id"] == ""
    assert status["embedder_error"] == "RuntimeError: no model"


def test_health_exposes_vector_readback(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app

    path = tmp_path / "hybrid.db"
    HybridMemoryStorage(str(path))
    monkeypatch.setenv("AGENT_CREW_MEMORY_BACKEND", "hybrid")
    monkeypatch.setenv("AGENT_CREW_MEMORY_DB", str(path))
    monkeypatch.delenv("AGENT_CREW_MEMORY_ONNX_PATH", raising=False)
    monkeypatch.delenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", raising=False)
    app = create_app(db_path=str(tmp_path / "tasks.db"))
    body = TestClient(app).get("/health").json()["hybrid_memory"]
    assert body["available"] is True
    assert body["model_id"] == ""
    assert body["vec_rows"] is None
    assert body["coverage"]["status"] == "UNKNOWN"


def test_writer_put_many_then_backfill_embeds(tmp_path):
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "m.db"), embedder=embedder)
    store.put_many([MemoryRecord("decision", f"k{i}", {"text": f"t{i}"},
                                 MemoryScope(project="p")) for i in range(3)])
    assert embedder.calls == []
    assert store.backfill_vectors() == 3
    with sqlite3.connect(tmp_path / "m.db") as db:
        assert db.execute("SELECT count(*) FROM adr001_vec").fetchone()[0] == 3


def test_v1_store_gains_gloss_table_without_index_rerun(tmp_path, monkeypatch):
    """A store provisioned before the gloss table gets it from a DDL-only
    migration: ensure_index_schema (full scans, FTS rebuild) does not rerun."""
    path = tmp_path / "m.db"
    HybridMemoryStorage(str(path))
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE adr001_vec_gloss")
        for name in ("adr001_vec_gloss_ad", "adr001_vec_gloss_au",
                     "adr001_vec_gloss_effectiveness_au"):
            db.execute(f"DROP TRIGGER {name}")
        db.execute("DELETE FROM adr001_migrations WHERE name='hybrid_vec_gloss_v1'")

    def rerun(_db):
        raise AssertionError("hybrid_index_v1 must not rerun")
    monkeypatch.setattr(memory_hybrid, "ensure_index_schema", rerun)
    store = HybridMemoryStorage(str(path), embedder=StubEmbedder())
    store.put(MemoryRecord("authoritative", "a", {"text": "x", "gloss_en": "y"},
                           MemoryScope(project="p")))
    store.backfill_vectors()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM adr001_vec_gloss").fetchone()[0] == 1
        assert {r[0] for r in db.execute("SELECT name FROM adr001_migrations")} >= {
            "hybrid_index_v1", "hybrid_vec_gloss_v1"}
        db.execute("UPDATE adr001_memory SET value=json_object('text','z','gloss_en','w')")
        assert db.execute("SELECT count(*) FROM adr001_vec_gloss").fetchone()[0] == 0


def test_fts_trigger_definitions_unchanged_from_main():
    """Changing either FTS trigger rebuilds the whole FTS index at startup."""
    assert memory_hybrid._FTS_AU_SQL.endswith("DELETE FROM adr001_vec WHERE rowid=new.rowid; END;")
    assert "vec_gloss" not in memory_hybrid._FTS_AU_SQL + memory_hybrid._FTS_AI_SQL


def test_real_e5_is_l2_normalized_with_one_thread():
    """Optional: the real snapshot, when present on this host."""
    import os
    import pwd
    # conftest points HOME at a tmp dir; the snapshot lives in the real one.
    snap = os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".cache/huggingface/hub/models--intfloat--multilingual-e5-small/"
                              "snapshots/614241f622f53c4eeff9890bdc4f31cfecc418b3")
    if not os.path.isfile(os.path.join(snap, "onnx/model.onnx")):
        pytest.skip("e5-small snapshot not present")
    pytest.importorskip("onnxruntime")
    embedder = OnnxMiniLMEmbedder(os.path.join(snap, "onnx/model.onnx"),
                                  os.path.join(snap, "tokenizer.json"), "multilingual-e5-small",
                                  query_prefix="query: ", passage_prefix="passage: ")
    vector = embedder.embed_kind("owner directive approval", "query")
    assert embedder.dimension == 384
    assert vector.shape == (384,)
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-4


def test_checkpoints_get_no_vectors(tmp_path):
    """Checkpoints are never vector-ranked; neither write nor backfill embeds them."""
    embedder = StubEmbedder()
    path = tmp_path / "m.db"
    store = HybridMemoryStorage(str(path), embedder=embedder)
    store.put(MemoryRecord("checkpoint", "c1", {"text": "cp"}, MemoryScope(project="p")))
    store.put(MemoryRecord("episodic", "e1", {"text": "ep"}, MemoryScope(project="p")))
    assert embedder.calls == []
    assert store.backfill_vectors() == 1
    assert embedder.calls == ['{"text": "ep"}']
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM adr001_vec")
    assert store.remaining_vector_count() == 1
    assert store.missing_vector_count() == 1
    assert store.backfill_vectors() == 1
    assert len(embedder.calls) == 2
    assert store.backfill_vectors() == 0


def test_backfill_script_uses_local_onnx_without_endpoint(tmp_path, monkeypatch, capsys):
    import json
    from scripts import backfill_memory_vectors

    path = tmp_path / "m.db"
    HybridMemoryStorage(str(path)).put(
        MemoryRecord("decision", "d", {"text": "x"}, MemoryScope(project="p")))
    monkeypatch.delenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", raising=False)
    local = StubEmbedder("e5-local")
    monkeypatch.setattr(memory_hybrid, "configured_write_embedder", lambda: None)
    monkeypatch.setattr(memory_hybrid, "configured_embedder", lambda: local)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", str(path)])
    assert backfill_memory_vectors.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model_id"] == "e5-local" and out["embedded"] == 1 and out["remaining"] == 0
    assert "rows_per_s" in out and "wall_s" in out


_THREAD_PROBE = """
import os, sys
sys.path.insert(0, sys.argv[1])
from agent_crew import memory_hybrid
memory_hybrid.pin_native_thread_pools()
import numpy
numpy.ones((64, 64)) @ numpy.ones((64, 64))
print(len(os.listdir('/proc/self/task')))
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs /proc")
def test_embedder_process_threads_pinned_before_numpy_import():
    """numpy's OpenBLAS starts one thread per core on import; the ORT pin alone
    left an embedder process at 16 OS threads on the 16-core host (#741)."""
    src = os.path.join(os.path.dirname(memory_hybrid.__file__), os.pardir)
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "AGENT_CREW_MEMORY_ONNX_THREADS")}
    # conftest points HOME at a tmp dir; numpy may live in the real user site.
    import pwd
    import site
    env.setdefault("PYTHONUSERBASE", site.USER_BASE if os.path.isdir(site.USER_BASE)
                   else os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".local"))
    out = subprocess.run([sys.executable, "-c", _THREAD_PROBE, os.path.abspath(src)],
                         env=env, capture_output=True, text=True, timeout=60, check=True)
    assert int(out.stdout.strip()) <= 8


def test_pin_native_thread_pools_keeps_explicit_setting(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "5")
    monkeypatch.setenv("OMP_NUM_THREADS", "")
    monkeypatch.delenv("OMP_NUM_THREADS")
    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_THREADS", "2")
    memory_hybrid.pin_native_thread_pools()
    assert os.environ["OPENBLAS_NUM_THREADS"] == "3"
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_onnx_embedder_pins_native_pools(monkeypatch):
    calls = []
    _fake_ort(monkeypatch)
    monkeypatch.setattr(memory_hybrid, "pin_native_thread_pools", lambda: calls.append(1))
    OnnxMiniLMEmbedder("model", "tokens", "e5")
    assert calls == [1]
