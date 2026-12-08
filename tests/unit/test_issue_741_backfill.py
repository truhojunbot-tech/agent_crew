"""Incremental ADR-001 vector backfill: the only producer of new vectors (#741).

No write API embeds (PR #1166 r2). New and revised effective rows get vectors
from the bounded retrieval-time lazy embed and from backfill_vectors, which
is bounded by limit and max_seconds and skips a held write lock.
"""
import hashlib
import json
import sqlite3
import sys
import time
from io import BytesIO
from unittest.mock import patch

from agent_crew.memory_hybrid import (EndpointEmbedder, HybridMemoryStorage,
                                      LATENCY_BUDGET_SECONDS, configured_write_embedder)
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage
from scripts import backfill_memory_vectors


class StubEmbedder:
    dimension = 2

    def __init__(self, model_id="fixture-v1", fail=False, delay=0.0):
        self.model_id = model_id
        self.fail = fail
        self.delay = delay
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("offline")
        return [1.0, 0.5]


def _put(store, key, text):
    store.put(MemoryRecord("episodic", key, {"text": text}, MemoryScope(project="test")))


def _vectors(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT m.key,f.body,v.model_id,v.content_sha FROM adr001_memory m "
                          "JOIN adr001_fts f ON f.rowid=m.rowid "
                          "LEFT JOIN adr001_vec v ON v.rowid=m.rowid ORDER BY m.key").fetchall()


def _vec_count(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT count(*) FROM adr001_vec").fetchone()[0]


def test_three_writes_then_one_backfill_give_three_vectors(tmp_path):
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    for index in range(3):
        _put(store, f"task:{index}", f"body {index}")
    assert embedder.calls == [] and _vec_count(store.path) == 0
    assert store.backfill_vectors() == 3
    rows = _vectors(store.path)
    assert len(rows) == 3
    assert all(model == "fixture-v1" and digest == hashlib.sha256(body.encode()).hexdigest()
               for _, body, model, digest in rows)
    stats = store.last_backfill_stats
    assert {k: stats[k] for k in ("embedded", "skipped_locked", "skipped_stale", "failed",
                                  "remaining", "finished", "passes")} == {
        "embedded": 3, "skipped_locked": 0, "skipped_stale": 0, "failed": 0,
        "remaining": 0, "finished": True, "passes": 1}
    assert stats["coverage"]["missing"] == 0 and stats["coverage"]["targets"] == 3
    # Idempotent: a second run embeds nothing.
    assert store.backfill_vectors() == 0
    assert len(embedder.calls) == 3


def test_model_change_reembeds_stale_only_and_resumes(tmp_path):
    path = str(tmp_path / "memory.db")
    first = HybridMemoryStorage(path, embedder=StubEmbedder())
    for index in range(3):
        _put(first, f"task:{index}", f"body {index}")
    assert first.backfill_vectors() == 3
    newer = StubEmbedder("fixture-v2")
    store = HybridMemoryStorage(path, embedder=newer)
    assert store.backfill_vectors(limit=1) == 1
    assert store.last_backfill_stats["remaining"] == 2
    assert store.backfill_vectors() == 2
    assert store.backfill_vectors() == 0
    assert len(newer.calls) == 3
    assert {row[2] for row in _vectors(path)} == {"fixture-v2"}
    # Only the one new row is stale for the current model.
    _put(store, "task:new", "fresh")
    assert store.backfill_vectors() == 1
    assert len(newer.calls) == 4


def test_backfill_is_newest_first(tmp_path):
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=StubEmbedder())
    for index in range(5):
        _put(store, f"task:{index}", f"body {index}")
    assert store.backfill_vectors(limit=1) == 1
    covered = [key for key, _, model, _ in _vectors(store.path) if model]
    assert covered == ["task:4"]


def test_embedder_raising_never_affects_writes(tmp_path):
    embedder = StubEmbedder(fail=True)
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    _put(store, "task:failed", "saved")
    assert embedder.calls == []
    assert _vectors(store.path)[0][2] is None
    assert store.backfill_vectors() == 0
    assert store.last_backfill_stats["failed"] == 1
    embedder.fail = False
    assert store.backfill_vectors() == 1
    assert _vectors(store.path)[0][2] == embedder.model_id


def test_revised_shadow_outcome_backfills_new_key_only(tmp_path):
    """put_many_shadow -> _append_revision writes <key>@v<n>-<uuid> and
    supersedes the old row: the next backfill embeds the new key only."""
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    scope = MemoryScope(project="test")
    store.put_many_shadow([MemoryRecord("episodic", "task:t1", {"text": "first"}, scope)])
    assert store.backfill_vectors() == 1
    store.put_many_shadow([MemoryRecord("episodic", "task:t1", {"text": "revised"}, scope)])
    assert len(embedder.calls) == 1  # the revision itself embedded nothing
    with sqlite3.connect(store.path) as db:
        rows = db.execute("SELECT m.key,m.superseded_by,v.model_id FROM adr001_memory m "
                          "LEFT JOIN adr001_vec v ON v.rowid=m.rowid ORDER BY m.rowid").fetchall()
    (old_key, old_sup, old_vec), (new_key, new_sup, new_vec) = rows
    assert new_key.startswith("task:t1@v") and old_sup == new_key and new_sup is None
    assert old_vec is None and new_vec is None  # trigger dropped the superseded vector
    assert store.backfill_vectors() == 1
    with sqlite3.connect(store.path) as db:
        covered = dict(db.execute("SELECT m.key,v.model_id FROM adr001_memory m "
                                  "LEFT JOIN adr001_vec v ON v.rowid=m.rowid").fetchall())
    assert covered == {old_key: None, new_key: "fixture-v1"}
    assert store.backfill_vectors() == 0


def test_held_write_lock_skips_within_a_second(tmp_path):
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    for index in range(3):
        _put(store, f"task:{index}", f"body {index}")
    holder = sqlite3.connect(store.path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        assert store.backfill_vectors(batch_size=2) == 0
        elapsed = time.perf_counter() - started
    finally:
        holder.rollback()
        holder.close()
    assert elapsed < 1.5
    stats = store.last_backfill_stats
    assert stats["skipped_locked"] == 2 and stats["embedded"] == 0
    assert stats["remaining"] == 3
    assert _vec_count(store.path) == 0
    # Released: the next run completes.
    assert store.backfill_vectors() == 3


def test_held_write_lock_cli_exits_zero(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "memory.db")
    store = HybridMemoryStorage(path)
    _put(store, "task:0", "body")
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_embedder",
                        lambda: StubEmbedder())
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_write_embedder",
                        lambda: StubEmbedder())
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])
    holder = sqlite3.connect(path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        assert backfill_memory_vectors.main() == 0
        assert time.perf_counter() - started < 1.5
    finally:
        holder.rollback()
        holder.close()
    output = json.loads(capsys.readouterr().out)
    assert (output["embedded"], output["skipped_locked"], output["remaining"]) == (0, 1, 1)


def test_max_seconds_is_respected(tmp_path):
    embedder = StubEmbedder(delay=0.1)
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    for index in range(20):
        _put(store, f"task:{index}", f"body {index}")
    started = time.perf_counter()
    embedded = store.backfill_vectors(max_seconds=0.35, batch_size=2)
    elapsed = time.perf_counter() - started
    assert 1 <= embedded <= 5
    assert elapsed < 0.9
    assert store.last_backfill_stats["remaining"] == 20 - embedded
    assert _vec_count(store.path) == embedded


def test_unset_endpoint_does_not_embed(tmp_path, monkeypatch):
    for name in ("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "AGENT_CREW_MEMORY_MODEL_ID",
                 "AGENT_CREW_MEMORY_ONNX_PATH", "AGENT_CREW_MEMORY_TOKENIZER_PATH"):
        monkeypatch.delenv(name, raising=False)
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    _put(store, "task:off", "saved")
    assert store.backfill_vectors() == 0
    assert _vectors(store.path)[0][2] is None


def test_configured_endpoint_sends_model_and_input(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/api/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "chosen-model")
    embedder = configured_write_embedder()
    assert isinstance(embedder, EndpointEmbedder)

    class Response(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_open(request, timeout):
        assert request.full_url == "http://127.0.0.1:9999/api/embed"
        assert json.loads(request.data) == {"model": "chosen-model", "input": "body"}
        assert timeout == 30
        return Response(b'{"embeddings": [[1.0, 0.5]]}')

    with patch("agent_crew.memory_hybrid.urllib.request.urlopen", side_effect=fake_open):
        assert embedder("body") == [1.0, 0.5]


def test_backfill_covers_all_effective_rows_on_db_copy(tmp_path):
    source = tmp_path / "source.db"
    original = SQLiteMemoryStorage(str(source))
    for index in range(12):
        _put(original, f"task:{index}", f"body {index}")
    copy = tmp_path / "copy.db"
    with sqlite3.connect(source) as src, sqlite3.connect(copy) as dst:
        src.backup(dst)
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(copy), embedder=embedder)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE adr001_memory SET invalidated_at=123 WHERE key='task:0'")
        db.execute("UPDATE adr001_memory SET superseded_by='task:2' WHERE key='task:1'")
        db.commit()
    assert store.backfill_vectors(limit=4) == 4
    assert store.backfill_vectors() == 6
    assert store.backfill_vectors() == 0
    with sqlite3.connect(copy) as db:
        covered = db.execute("SELECT count(*) FROM adr001_memory m JOIN adr001_vec v "
                             "ON m.rowid=v.rowid WHERE m.invalidated_at IS NULL "
                             "AND m.superseded_by IS NULL").fetchone()[0]
    assert covered == 10


def test_endpoint_is_not_called_on_retrieval_path(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_MEMORY_EMBED_ENDPOINT", "http://127.0.0.1:9999/embed")
    monkeypatch.setenv("AGENT_CREW_MEMORY_MODEL_ID", "slow-endpoint")
    path = str(tmp_path / "memory.db")
    store = HybridMemoryStorage(path)
    SQLiteMemoryStorage.existing(path).put(MemoryRecord(
        "episodic", "slow:one", {"text": "slow query"}, MemoryScope(project="test")))
    calls = []

    def slow_open(*args, **kwargs):
        calls.append(1)
        time.sleep(.35)
        raise TimeoutError("slow endpoint")

    with patch("agent_crew.memory_hybrid.urllib.request.urlopen", side_effect=slow_open):
        started = time.perf_counter()
        store.retrieve_ranked(MemoryScope(project="test"), "slow query",
                              "implementer", 10, 10000)
    assert not calls
    assert time.perf_counter() - started < .3


def test_lazy_embed_skips_held_write_lock_within_budget(tmp_path):
    """The retrieve-path lazy embed also writes adr001_vec: it must skip a held
    lock within its 50 ms busy timeout, never block the retrieve."""
    embedder = StubEmbedder()
    store = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=embedder)
    for index in range(3):
        _put(store, f"lazy:{index}", f"lazy body {index}")
    holder = sqlite3.connect(store.path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        result = store.retrieve_ranked(MemoryScope(project="test"), "lazy body",
                                       "implementer", 10, 10000)
        elapsed = time.perf_counter() - started
    finally:
        holder.rollback()
        holder.close()
    assert elapsed < LATENCY_BUDGET_SECONDS
    assert result["head"] + result["middle"]
    assert store.lazy_embed_skipped_locked == 1
    assert store.vector_status()["lazy_embed_skipped_locked"] == 1
    assert _vec_count(store.path) == 0
    # Unlocked, the same lazy path writes as before.
    store.retrieve_ranked(MemoryScope(project="test"), "lazy body", "implementer", 10, 10000)
    assert _vec_count(store.path) >= 1


def test_backfill_cli_reports_failures(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "memory.db")
    store = HybridMemoryStorage(path)
    for index in range(6):
        _put(store, f"backfill:{index}", f"body {index}")
    embedder = StubEmbedder(fail=True)
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_embedder",
                        lambda: StubEmbedder())
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_write_embedder",
                        lambda: embedder)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path])
    assert backfill_memory_vectors.main() == 1
    output = json.loads(capsys.readouterr().out)
    assert output["embedded"] == 0
    assert output["failed"] == 3
    assert output["remaining"] == 6
    assert len(embedder.calls) == 3


def test_backfill_cli_reports_complete_coverage(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "memory.db")
    store = HybridMemoryStorage(path)
    for index in range(2):
        _put(store, f"complete:{index}", f"body {index}")
    embedder = StubEmbedder()
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_embedder",
                        lambda: StubEmbedder())
    monkeypatch.setattr("agent_crew.memory_hybrid.configured_write_embedder",
                        lambda: embedder)
    monkeypatch.setattr(sys, "argv", ["backfill_memory_vectors.py", "--db", path,
                                      "--limit", "10", "--max-seconds", "30"])
    assert backfill_memory_vectors.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert (output["embedded"], output["skipped_locked"], output["failed"],
            output["remaining"]) == (2, 0, 0, 0)
