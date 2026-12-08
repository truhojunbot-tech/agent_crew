"""#741 r3: every vector write is conditional at commit; coverage is one snapshot.

The one writer (_write_vectors_if_current) writes a vector only if, inside its
BEGIN IMMEDIATE, the row is still effective in a vector-ranked layer, the hash
of its current text equals the hash the vector was computed from, and the model
id is current. vector_coverage() is one read-transaction SELECT; backfill and
/health report completion from it, not from a scan counter.
"""
import hashlib
import re
import sqlite3
import time
from pathlib import Path

from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage

SCOPE = MemoryScope(project="test")
SRC = Path(__file__).resolve().parents[2] / "src" / "agent_crew"


class HookEmbedder:
    """Returns a fixed vector; runs ``hook(text)`` once, mid-inference."""
    dimension = 2

    def __init__(self, model_id="fixture-v1", hook=None, trigger=None):
        self.model_id = model_id
        self.hook = hook
        self.trigger = trigger
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        if self.hook is not None and (self.trigger is None or text == self.trigger):
            hook, self.hook = self.hook, None
            hook(text)
        return [1.0, 0.5]


def _put(path, key, text, layer="episodic"):
    SQLiteMemoryStorage.existing(path).put(MemoryRecord(layer, key, {"text": text}, SCOPE))


def _rowid(path, key):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT rowid FROM adr001_memory WHERE key=?", (key,)).fetchone()[0]


def _vec(path, rowid):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT model_id,content_sha FROM adr001_vec WHERE rowid=?",
                          (rowid,)).fetchone()


def test_row_appended_during_backfill_inference_shows_missing_in_snapshot(tmp_path):
    """Reviewer control: B is appended (real put) while A is being embedded.

    The descending cursor is already below B, so one pass never sees it. The
    snapshot must still count B as missing; the next run embeds it.
    """
    path = str(tmp_path / "m.db")
    embedder = HookEmbedder(hook=lambda _t: _put(path, "task:B", "appended body"))
    store = HybridMemoryStorage(path, embedder=embedder)
    _put(path, "task:A", "first body")
    assert store.backfill_vectors(max_passes=1) == 1
    stats = store.last_backfill_stats
    assert stats["finished"] is False
    assert stats["remaining"] == 1 and stats["coverage"]["missing"] == 1
    assert stats["coverage"]["effective_rows"] == 2
    assert _vec(path, _rowid(path, "task:B")) is None
    assert store.backfill_vectors() == 1
    assert store.last_backfill_stats["finished"] is True
    assert _vec(path, _rowid(path, "task:B"))[0] == "fixture-v1"


def test_shadow_revision_appended_during_inference_is_embedded_by_next_pass(tmp_path):
    """Same race through put_many_shadow; a multi-pass run reaches the revision."""
    path = str(tmp_path / "m.db")
    store_ref = {}

    def revise(_text):
        store_ref["s"].put_many_shadow([MemoryRecord("episodic", "task:t1",
                                                     {"text": "revised"}, SCOPE)])

    embedder = HookEmbedder(hook=revise)
    store = HybridMemoryStorage(path, embedder=embedder)
    store_ref["s"] = store
    store.put_many_shadow([MemoryRecord("episodic", "task:t1", {"text": "first"}, SCOPE)])
    store.backfill_vectors()
    stats = store.last_backfill_stats
    # Pass 1's vector was for the now-superseded row: skipped at commit.
    assert stats["skipped_stale"] == 1
    assert stats["passes"] == 2 and stats["finished"] is True
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT m.key,m.superseded_by,v.model_id FROM adr001_memory m "
                          "LEFT JOIN adr001_vec v ON v.rowid=m.rowid ORDER BY m.rowid").fetchall()
    (_, old_sup, old_vec), (new_key, new_sup, new_vec) = rows
    assert old_sup == new_key and old_vec is None
    assert new_sup is None and new_vec == "fixture-v1"


def test_backfill_passes_are_bounded(tmp_path):
    """A producer that appends during every inference cannot keep the run going."""
    path = str(tmp_path / "m.db")
    counter = iter(range(100))

    class Appending(HookEmbedder):
        def __call__(self, text):
            _put(path, f"task:n{next(counter)}", f"new body {text}")
            return super().__call__(text)

    store = HybridMemoryStorage(path, embedder=Appending())
    _put(path, "task:seed", "seed")
    store.backfill_vectors(max_passes=3)
    stats = store.last_backfill_stats
    assert stats["passes"] == 3
    assert stats["finished"] is False and stats["remaining"] >= 1


def test_retire_during_lazy_inference_writes_no_vector(tmp_path):
    path = str(tmp_path / "m.db")
    store_ref = {}

    def retire(_text):
        store_ref["s"].put_many_shadow([MemoryRecord("episodic", "task:r",
                                                     {"text": "replacement"}, SCOPE)])

    embedder = HookEmbedder(hook=retire, trigger='{"text": "original"}')
    store = HybridMemoryStorage(path, embedder=embedder)
    store_ref["s"] = store
    store.put_many_shadow([MemoryRecord("episodic", "task:r", {"text": "original"}, SCOPE)])
    old = _rowid(path, "task:r")
    store._lazy_embed([{"rowid": old}], time.perf_counter() + 5)
    assert embedder.calls == ['{"text": "original"}']
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT superseded_by FROM adr001_memory WHERE rowid=?",
                          (old,)).fetchone()[0] is not None
    assert _vec(path, old) is None
    assert store.lazy_embed_stats["skipped_stale"] == 1
    assert store.lazy_embed_stats["embedded"] == 0


def test_invalidate_during_lazy_inference_writes_no_vector(tmp_path):
    path = str(tmp_path / "m.db")

    def invalidate(_text):
        with sqlite3.connect(path) as db:
            db.execute("UPDATE adr001_memory SET invalidated_at=1 WHERE key='task:i'")

    store = HybridMemoryStorage(path, embedder=HookEmbedder(hook=invalidate))
    _put(path, "task:i", "to be retired")
    rowid = _rowid(path, "task:i")
    store._lazy_embed([{"rowid": rowid}], time.perf_counter() + 5)
    assert _vec(path, rowid) is None
    assert store.lazy_embed_stats["skipped_stale"] == 1


def test_cas_during_lazy_inference_keeps_the_fresher_backfill_vector(tmp_path):
    """Lazy embed computes from the old text; meanwhile CAS changes the text and
    the backfill writes the new text's vector. The old result is skipped."""
    path = str(tmp_path / "m.db")
    backfiller = HybridMemoryStorage(path, embedder=HookEmbedder())

    def cas_then_backfill(_text):
        assert backfiller.compare_and_set([(MemoryRecord(
            "decision", "d1", {"text": "new text"}, SCOPE, version=2), 1)]) is True
        assert backfiller.backfill_vectors() == 1

    lazy = HybridMemoryStorage(path, embedder=HookEmbedder(hook=cas_then_backfill,
                                                           trigger='{"text": "old text"}'))
    _put(path, "d1", "old text", layer="decision")
    rowid = _rowid(path, "d1")
    lazy._lazy_embed([{"rowid": rowid}], time.perf_counter() + 5)
    assert lazy.lazy_embed_stats["skipped_stale"] == 1
    assert _vec(path, rowid) == ("fixture-v1", hashlib.sha256(b'{"text": "new text"}').hexdigest())
    assert lazy.vector_coverage()["missing"] == 0


def test_cas_during_backfill_inference_skips_the_stale_result(tmp_path):
    path = str(tmp_path / "m.db")
    other = SQLiteMemoryStorage.existing

    def cas(_text):
        assert other(path).compare_and_set([(MemoryRecord(
            "decision", "d1", {"text": "new text"}, SCOPE, version=2), 1)]) is True

    store = HybridMemoryStorage(path, embedder=HookEmbedder(hook=cas, trigger='{"text": "old text"}'))
    _put(path, "d1", "old text", layer="decision")
    store.backfill_vectors()
    stats = store.last_backfill_stats
    assert stats["skipped_stale"] == 1 and stats["finished"] is True
    assert _vec(path, _rowid(path, "d1"))[1] == hashlib.sha256(b'{"text": "new text"}').hexdigest()


def test_model_change_counts_old_vectors_as_missing(tmp_path):
    path = str(tmp_path / "m.db")
    first = HybridMemoryStorage(path, embedder=HookEmbedder("fixture-v1"))
    for index in range(3):
        _put(path, f"task:{index}", f"body {index}")
    first.backfill_vectors()
    assert first.vector_coverage()["missing"] == 0
    second = HybridMemoryStorage(path, embedder=HookEmbedder("fixture-v2"))
    coverage = second.vector_coverage()
    assert (coverage["status"], coverage["model_id"], coverage["dimension"],
            coverage["targets"], coverage["covered"], coverage["missing"]) == (
                "KNOWN", "fixture-v2", 2, 3, 0, 3)
    assert set(coverage) == {"status", "reason", "model_id", "dimension", "as_of",
                             "effective_rows", "targets", "covered", "missing"}


def test_coverage_ignores_retired_rows_and_checkpoints(tmp_path):
    path = str(tmp_path / "m.db")
    store = HybridMemoryStorage(path, embedder=HookEmbedder())
    _put(path, "task:live", "live")
    _put(path, "task:gone", "gone")
    _put(path, "cp:1", "checkpoint", layer="checkpoint")
    store.backfill_vectors()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE adr001_memory SET invalidated_at=1 WHERE key='task:gone'")
    coverage = store.vector_coverage()
    assert (coverage["effective_rows"], coverage["covered"], coverage["missing"]) == (1, 1, 0)


def test_model_id_changed_between_compute_and_commit_is_skipped(tmp_path):
    path = str(tmp_path / "m.db")
    store_ref = {}

    def roll_model(_text):
        store_ref["s"].model_id = "fixture-v2"

    store = HybridMemoryStorage(path, embedder=HookEmbedder(hook=roll_model))
    store_ref["s"] = store
    _put(path, "task:m", "body")
    store.backfill_vectors(max_passes=1)
    assert _vec(path, _rowid(path, "task:m")) is None
    assert store.last_backfill_stats["skipped_stale"] == 1
    assert store.last_backfill_stats["remaining"] == 1


def test_held_lock_skips_both_writers_within_50ms(tmp_path):
    path = str(tmp_path / "m.db")
    store = HybridMemoryStorage(path, embedder=HookEmbedder())
    _put(path, "task:l", "locked body")
    rowid = _rowid(path, "task:l")
    holder = sqlite3.connect(path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        store._lazy_embed([{"rowid": rowid}], time.perf_counter() + 5)
        lazy_elapsed = time.perf_counter() - started
        started = time.perf_counter()
        assert store.backfill_vectors(busy_timeout_seconds=1.0) == 0
        backfill_elapsed = time.perf_counter() - started
    finally:
        holder.rollback()
        holder.close()
    assert lazy_elapsed < 0.2 and backfill_elapsed < 0.4
    assert store.lazy_embed_skipped_locked == 1
    assert store.last_backfill_stats["skipped_locked"] == 1
    assert store.last_backfill_stats["finished"] is False
    assert _vec(path, rowid) is None


def test_one_conditional_function_writes_every_vector_table():
    """Writer map: the only INSERT/UPDATE/REPLACE into a vector table in src/
    and scripts/ is _write_vectors_if_current (triggers only DELETE).

    The one other site is the offline model eval, which pre-embeds a per-model
    copy it made itself (score_model -> copy_database) with no concurrent
    producer; it never opens a serving store. Pinned so a new site fails here.
    """
    writer = re.compile(r"(INSERT|REPLACE|UPDATE)\b[^\"']*\s(adr001_vec\w*|\{table\})", re.I)
    hits = []
    for root in (SRC, SRC.parents[1] / "scripts"):
        for path in sorted(root.rglob("*.py")):
            function = None
            for line in path.read_text().splitlines():
                match = re.match(r"\s*def (\w+)", line)
                if match:
                    function = match.group(1)
                if writer.search(line) and "adr001_fts" not in line:
                    hits.append((path.name, function))
    assert sorted(hits) == [("eval_embedding_models.py", "preembed_vectors"),
                    ("memory_hybrid.py", "_write_vectors_if_current")]
