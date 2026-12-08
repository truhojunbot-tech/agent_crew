"""No vector work on any write path (#741, PR #1166 r2).

Every write API — put, put_many, put_many_shadow (incl. its _append_revision
revisions), compare_and_set and result capture — costs exactly what it costs
on main: zero embedder calls, no extra SQLite connection, no vector rows.
Vectors for those rows come from the incremental backfill.
"""
import json
import sqlite3

import pytest

from agent_crew import memory_hybrid
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_capture import capture_result_best_effort, capture_task_outcome
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

T0 = 1_800_000_000.0
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]
WRITE_APIS = ("put", "put_many", "put_many_shadow", "compare_and_set",
              "_append_revision", "writer", "put_if_absent")


class FakeOnnx:
    """Stands in for OnnxMiniLMEmbedder; counts model loads and calls."""
    loads = 0
    fail = False
    dimension = 2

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


class CountingEmbedder:
    model_id = "count-v1"
    dimension = 2

    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        return [1.0, 0.5]


def _vec_total(path):
    with sqlite3.connect(path) as db:
        return (db.execute("SELECT count(*) FROM adr001_vec").fetchone()[0] +
                db.execute("SELECT count(*) FROM adr001_vec_gloss").fetchone()[0])


def _covered(path, model_id):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT m.key FROM adr001_memory m JOIN adr001_vec v "
                          "ON v.rowid=m.rowid WHERE v.model_id=? AND v.vec IS NOT NULL",
                          (model_id,)).fetchall()


def _result(summary="done"):
    return type("Result", (), {"status": "completed", "summary": summary,
                               "verdict": None, "pr_number": None})()


@pytest.mark.parametrize("name", WRITE_APIS)
def test_hybrid_store_inherits_every_write_api_from_main(name):
    """Not overridden at all: a hybrid write runs main's code, nothing more."""
    assert getattr(HybridMemoryStorage, name) is getattr(SQLiteMemoryStorage, name)


def test_every_write_api_makes_zero_embed_calls(tmp_path):
    embedder = CountingEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "m.db"), embedder=embedder)
    scope = MemoryScope(project="p")
    store.put(MemoryRecord("decision", "d1", {"text": "alpha", "gloss_en": "g"}, scope))
    store.put(MemoryRecord("decision", "d1", {"text": "alpha2"}, scope, version=2))
    store.put_many([MemoryRecord("decision", f"k{i}", {"text": f"t{i}"}, scope)
                    for i in range(3)])
    store.put_many_shadow([MemoryRecord("episodic", "task:s", {"text": "one"}, scope)])
    store.put_many_shadow([MemoryRecord("episodic", "task:s", {"text": "two"}, scope)])
    assert store.compare_and_set([(MemoryRecord("decision", "k0", {"text": "t0b"}, scope,
                                                version=2), 1)]) is True
    assert embedder.calls == 0
    assert _vec_total(store.path) == 0


def test_hybrid_write_opens_no_more_connections_than_main(tmp_path, monkeypatch):
    plain = SQLiteMemoryStorage(str(tmp_path / "plain.db"))
    hybrid = HybridMemoryStorage(str(tmp_path / "hybrid.db"), embedder=CountingEmbedder())
    real_connect = sqlite3.connect
    opened = []

    def counting_connect(*args, **kwargs):
        opened.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counting_connect)
    counts = []
    for store in (plain, hybrid):
        opened.clear()
        scope = MemoryScope(project="p")
        store.put_many_shadow([MemoryRecord("episodic", "task:c", {"text": "v1"}, scope)])
        store.put_many_shadow([MemoryRecord("episodic", "task:c", {"text": "v2"}, scope)])
        store.put(MemoryRecord("decision", "d", {"text": "x"}, scope))
        counts.append(len(opened))
    assert counts[0] == counts[1]


def test_revised_task_outcome_embeds_nothing_then_backfills_new_key(tmp_path):
    """The real producer: capture_task_outcome -> put_many_shadow ->
    _append_revision writes <key>@v<n>-<uuid> and supersedes the old row."""
    embedder = CountingEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "m.db"), embedder=embedder)
    first = capture_task_outcome(store, project="agent_crew", repo="r", task_id="t-rev",
                                 status="failed", summary="first attempt")
    assert first and embedder.calls == 0
    assert store.backfill_vectors() == len(_covered(store.path, "count-v1")) > 0
    calls_after_first = embedder.calls
    capture_task_outcome(store, project="agent_crew", repo="r", task_id="t-rev",
                         status="completed", summary="second attempt")
    assert embedder.calls == calls_after_first
    with sqlite3.connect(store.path) as db:
        revised = [key for (key,) in db.execute(
            "SELECT key FROM adr001_memory WHERE key LIKE '%@v%' AND superseded_by IS NULL")]
        superseded = [key for (key,) in db.execute(
            "SELECT key FROM adr001_memory WHERE superseded_by IS NOT NULL")]
    assert revised and superseded
    assert store.backfill_vectors() == len(revised)
    covered = {key for (key,) in _covered(store.path, "count-v1")}
    assert set(revised) <= covered
    assert not set(superseded) & covered
    assert store.backfill_vectors() == 0


def test_onnx_only_result_capture_embeds_nothing(tmp_path, monkeypatch, onnx_only_env):
    path = str(tmp_path / "memory.db")
    HybridMemoryStorage(path)  # the provisioned live store
    monkeypatch.setenv("AGENT_CREW_SHADOW_MEMORY_DB", path)
    task_db = str(tmp_path / "tasks.db")
    queue = TaskQueue(task_db)
    for task_id in ("onnx-a", "onnx-b"):
        queue.enqueue(TaskRequest(task_id=task_id, task_type="implement",
                                  description="capture", project="agent_crew", context={}))
    session = memory_hybrid.configured_embedder()
    capture_result_best_effort(task_db, "onnx-a", _result())
    capture_result_best_effort(task_db, "onnx-b", _result())
    assert session.calls == []
    with sqlite3.connect(path) as db:
        keys = [k for (k,) in db.execute("SELECT key FROM adr001_memory")]
    assert any("onnx-a" in k for k in keys) and any("onnx-b" in k for k in keys)
    assert _vec_total(path) == 0
    # The incremental backfill covers them with the same process session.
    store = HybridMemoryStorage(path)
    assert store.write_embedder is store.embedder is session
    assert store.backfill_vectors() > 0
    assert store.remaining_vector_count() == 0
    assert onnx_only_env.loads == 1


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


def test_lifecycle_transitions_embed_nothing_backfill_covers_them(tmp_path, writers,
                                                                  onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    old = _create(store, "evt-old")
    assert pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                candidate_id=old.candidate_id, approver=COORD, now=T0).ok
    assert store.write_embedder.calls == []
    assert store.backfill_vectors() == 1
    rowid, model, digest, _ = _vec_row(store.path, old.key)
    with sqlite3.connect(store.path) as db:
        layer, value, body = db.execute(
            "SELECT m.layer,m.value,f.body FROM adr001_memory m JOIN adr001_fts f "
            "ON f.rowid=m.rowid WHERE m.rowid=?", (rowid,)).fetchone()
    primary, _gloss = memory_hybrid._vector_text(layer, value, body)
    assert model == "e5-small-fixture"
    assert digest == memory_hybrid._content_sha(primary, store.write_embedder, "passage")

    new = _create(store, "evt-new", supersedes=old.candidate_id)
    calls = len(store.write_embedder.calls)
    assert pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                candidate_id=new.candidate_id, approver=COORD,
                                now=T0 + 60).ok
    assert len(store.write_embedder.calls) == calls
    assert store.backfill_vectors() == 1
    assert _vec_row(store.path, new.key)[1] == "e5-small-fixture"
    # The deprecated row is no longer effective: no vector, never served.
    assert _vec_row(store.path, old.key)[1:] == (None, None, None)
    served, ranked = _served_middle(store)
    assert new.key in served and old.key not in served
    assert ranked["mode"] != "lexical_only"
    assert store.remaining_vector_count() == 0


def test_embed_failure_never_touches_the_transition(tmp_path, writers, onnx_only_env):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    out = _create(store, "evt-1")
    onnx_only_env.fail = True
    promoted = pl.promote_candidate(store.writer("pl-proj-a"), project="proj-a",
                                    candidate_id=out.candidate_id, approver=COORD, now=T0)
    assert promoted.ok
    row = pl.candidate(store, project="proj-a", candidate_id=out.candidate_id, reviewer=COORD)
    assert row.status == pm.ACTIVE and row.version == 2
    assert store.backfill_vectors() == 0
    assert store.last_backfill_stats["failed"] == 1
    assert store.remaining_vector_count() == 1
    onnx_only_env.fail = False
    assert store.backfill_vectors() == 1
    assert _vec_row(store.path, out.key)[1] == "e5-small-fixture"
