"""Producer write paths embed without an injected embedder (#741, PR #1166 r1).

The rollout is local ONNX only: no endpoint. Every producer must then write
vectors through the process's one local session, and lifecycle transitions
(compare_and_set) must re-embed the row they rewrote.
"""
import json
import sqlite3

import pytest

from agent_crew import memory_hybrid
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_capture import capture_result_best_effort
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import MemoryRecord, MemoryScope
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

T0 = 1_800_000_000.0
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]


class FakeOnnx:
    """Stands in for OnnxMiniLMEmbedder; counts model loads."""
    loads = 0
    fail = False

    def __init__(self, model_path, tokenizer_path, model_id, *, query_prefix="",
                 passage_prefix=""):
        type(self).loads += 1
        self.model_id = model_id
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.calls = []

    def __call__(self, text):
        return self.embed_kind(text, "passage")

    def embed_kind(self, text, kind):
        self.calls.append((kind, text))
        if type(self).fail:
            raise RuntimeError("embed down")
        return [1.0, float(len(text) % 7)]


@pytest.fixture
def onnx_only_env(tmp_path, monkeypatch):
    """The intended rollout: ONNX paths set, no endpoint, hybrid backend."""
    for name in ("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "AGENT_CREW_MEMORY_QUERY_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_CREW_MEMORY_BACKEND", "hybrid")
    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "e5.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "tok.json"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "e5-small-fixture")
    monkeypatch.setenv("AGENT_CREW_MEMORY_PASSAGE_PREFIX", "passage: ")
    fake = type("Onnx", (FakeOnnx,), {"loads": 0, "fail": False})
    monkeypatch.setattr(memory_hybrid, "OnnxMiniLMEmbedder", fake)
    return fake


def _covered(path, model_id):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT m.key FROM adr001_memory m JOIN adr001_vec v "
                          "ON v.rowid=m.rowid WHERE v.model_id=? AND v.vec IS NOT NULL",
                          (model_id,)).fetchall()


def _result():
    return type("Result", (), {"status": "completed", "summary": "done",
                               "verdict": None, "pr_number": None})()


def test_onnx_only_result_capture_embeds_at_write_with_one_model_load(
        tmp_path, monkeypatch, onnx_only_env):
    path = str(tmp_path / "memory.db")
    HybridMemoryStorage(path)  # the provisioned live store
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", path)
    task_db = str(tmp_path / "tasks.db")
    queue = TaskQueue(task_db)
    for task_id in ("onnx-a", "onnx-b"):
        queue.enqueue(TaskRequest(task_id=task_id, task_type="implement",
                                  description="capture", project="agent_crew", context={}))
    loads_before = onnx_only_env.loads
    capture_result_best_effort(task_db, "onnx-a", _result())
    capture_result_best_effort(task_db, "onnx-b", _result())
    keys = {key for (key,) in _covered(path, "e5-small-fixture")}
    assert any("onnx-a" in key for key in keys) and any("onnx-b" in key for key in keys)
    # One session per process, shared by every capture, not one per capture.
    assert onnx_only_env.loads - loads_before <= 1


def test_onnx_only_store_writes_and_retrieves_with_the_same_session(
        tmp_path, onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    assert store.write_embedder is store.embedder is not None
    assert store.model_id == store.retrieval_model_id == "e5-small-fixture"
    store.put(MemoryRecord("decision", "d1", {"text": "alpha"}, MemoryScope(project="p")))
    assert _covered(store.path, "e5-small-fixture") == [("d1",)]
    assert store.remaining_vector_count() == 0


def test_unset_env_still_embeds_nothing(tmp_path, monkeypatch):
    for name in ("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "AGENT_CREW_MEMORY_ONNX_PATH",
                 "AGENT_CREW_MEMORY_TOKENIZER_PATH"):
        monkeypatch.delenv(name, raising=False)
    assert memory_hybrid.configured_write_embedder() is None
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    store.put(MemoryRecord("decision", "d1", {"text": "alpha"}, MemoryScope(project="p")))
    assert _covered(store.path, "") == []


def test_broken_local_model_is_loaded_once_and_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", raising=False)
    monkeypatch.setenv("AGENT_CREW_MEMORY_ONNX_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("AGENT_CREW_MEMORY_TOKENIZER_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setattr(memory_hybrid, "EMBEDDER_INIT_ERROR", "")
    attempts = []

    def boom(*_a, **_k):
        attempts.append(1)
        raise RuntimeError("no model")
    monkeypatch.setattr(memory_hybrid, "OnnxMiniLMEmbedder", boom)
    for _ in range(3):
        assert memory_hybrid.configured_write_embedder() is None
    assert len(attempts) == 1
    assert memory_hybrid.EMBEDDER_INIT_ERROR == "RuntimeError: no model"


# ── lifecycle writer (compare_and_set) ───────────────────────────────


@pytest.fixture
def writers(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    path.write_text(json.dumps({"pl-proj-a": {"project": "proj-a",
                                              "key_prefixes": [pl.KEY_PREFIX],
                                              "layers": [pl.LAYER]}}))
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))


def _create(store, event, **kw):
    return pl.create_at_decision(
        store.writer("pl-proj-a"), project="proj-a", source_event_id=event,
        decision_ref=f"decision:{event}", source_ref=f"task:{event}",
        title="Check the precondition", rule=f"Verify the precondition ({event})",
        trigger={"outcome_signature": "failed: x"}, evidence=TWO,
        scope={"repos": ["r"]}, required_action="verify the precondition", now=T0, **kw)


def _vec_row(path, key):
    with sqlite3.connect(path) as db:
        return db.execute(
            "SELECT m.rowid,v.model_id,v.content_sha,g.model_id FROM adr001_memory m "
            "LEFT JOIN adr001_vec v ON v.rowid=m.rowid "
            "LEFT JOIN adr001_vec_gloss g ON g.rowid=m.rowid WHERE m.key=?", (key,)).fetchone()


def _served_middle(store, query="precondition"):
    ranked = store.retrieve_ranked(MemoryScope(project="proj-a"), query,
                                   "implementer", 50, 10**6)
    return {r["key"] for r in ranked["head"] + ranked["middle"]}, ranked


def test_lifecycle_promote_and_supersede_embed_after_commit(tmp_path, writers, onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    old = _create(store, "evt-old")
    assert pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                candidate_id=old.candidate_id, approver=COORD, now=T0).ok
    # Promotion rewrote `value`: the trigger dropped the candidate vector and
    # compare_and_set must embed the now-active row.
    rowid, model, digest, _ = _vec_row(store.path, old.key)
    assert model == "e5-small-fixture" and digest
    with sqlite3.connect(store.path) as db:
        layer, value, body = db.execute(
            "SELECT m.layer,m.value,f.body FROM adr001_memory m JOIN adr001_fts f "
            "ON f.rowid=m.rowid WHERE m.rowid=?", (rowid,)).fetchone()
    primary, _gloss = memory_hybrid._vector_text(layer, value, body)
    assert digest == memory_hybrid._content_sha(primary, store.write_embedder, "passage")
    assert store.remaining_vector_count() == 0

    new = _create(store, "evt-new", supersedes=old.candidate_id)
    assert pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                candidate_id=new.candidate_id, approver=COORD,
                                now=T0 + 60).ok
    assert _vec_row(store.path, new.key)[1] == "e5-small-fixture"
    # The deprecated row is no longer effective: no vector, never served.
    assert _vec_row(store.path, old.key)[1:] == (None, None, None)
    served, ranked = _served_middle(store)
    assert new.key in served and old.key not in served
    assert ranked["mode"] != "lexical_only"
    assert store.remaining_vector_count() == 0


def test_lifecycle_embed_failure_keeps_the_transition(tmp_path, writers, onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    out = _create(store, "evt-1")
    onnx_only_env.fail = True
    promoted = pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                    candidate_id=out.candidate_id, approver=COORD, now=T0)
    assert promoted.ok
    row = pl.candidate(store, project="proj-a", candidate_id=out.candidate_id, reviewer=COORD)
    assert row.status == pm.ACTIVE and row.version == 2
    assert _vec_row(store.path, out.key)[1] is None
    assert store.remaining_vector_count() == 1
    onnx_only_env.fail = False
    assert store.backfill_vectors() == 1
    assert _vec_row(store.path, out.key)[1] == "e5-small-fixture"


def test_failed_compare_and_set_embeds_nothing(tmp_path, writers, onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    store.put(MemoryRecord("decision", "d", {"text": "v1"}, MemoryScope(project="p")))
    calls = len(store.write_embedder.calls)
    stale = MemoryRecord("decision", "d", {"text": "v2"}, MemoryScope(project="p"), version=2)
    assert store.compare_and_set([(stale, 99)]) is False
    assert len(store.write_embedder.calls) == calls
