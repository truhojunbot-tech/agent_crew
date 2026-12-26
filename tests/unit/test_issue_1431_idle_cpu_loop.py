"""Regression tests for #1431: 8101 idle CPU loop on the ADR-001 ingest owner."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agent_crew.memory_hybrid import HybridMemoryStorage, StorageRole
from agent_crew.memory_runtime import MemoryRecord, MemoryScope
from agent_crew.memory_vectors import (
    OnnxMiniLMEmbedder,
    ProducedVector,
    ProducerContract,
    ServingLease,
    sha,
)


class _Tokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[2 if "semantic" in text else 1], attention_mask=[1])


class _Session:
    dimension = 2

    def get_outputs(self):
        return [SimpleNamespace(shape=[None, None, 2])]

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, _, feeds):
        ids = feeds["input_ids"]
        output = np.zeros((*ids.shape, self.dimension), dtype=np.float32)
        for i in range(len(ids)):
            output[i, :, 0 if ids[i, 0] == 1 else 1] = 1
        return [output]


def _embedder():
    e = object.__new__(OnnxMiniLMEmbedder)
    e.model_id = "fixture-1431"
    e.contract = ProducerContract("fixture-1431", "model-bytes", "tokenizer-bytes")
    e.session, e.tokenizer, e.timings_ms = _Session(), _Tokenizer(), []
    return e


def _store(path, role=StorageRole.SERVING):
    return HybridMemoryStorage(str(path), embedder=_embedder(), role=role)


def _seed(storage, count=2, prefix="row"):
    for i in range(count):
        storage.put(
            MemoryRecord(
                "episodic",
                f"{prefix}-{i}",
                {"text": f"entry {prefix} {i}"},
                MemoryScope(project="p"),
            )
        )


def test_idle_maintain_vectors_performs_zero_db_rescans(tmp_path, monkeypatch):
    """When idle with no new rows, maintain_vectors does zero DB rescans."""
    s = _store(tmp_path / "m.db")
    try:
        _seed(s, 3)
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 3

        # First maintenance tick establishes coverage and latches the idle marker.
        first = s.maintain_vectors()
        assert first["action"] == "refreshed"
        assert first["missing"] == 0
        assert s.cached_vector_status()["finished"] is True

        # Instrument every DB scan/open path on the storage object.
        db_opens = []
        universe_calls = []
        coverage_calls = []
        original_vector_db = s._vector_db
        original_universe = s._universe
        original_coverage = s.vector_coverage

        def count_db(*args, **kwargs):
            db_opens.append(1)
            return original_vector_db(*args, **kwargs)

        def count_universe(*args, **kwargs):
            universe_calls.append(1)
            return original_universe(*args, **kwargs)

        def count_coverage(*args, **kwargs):
            coverage_calls.append(1)
            return original_coverage(*args, **kwargs)

        monkeypatch.setattr(s, "_vector_db", count_db)
        monkeypatch.setattr(s, "_universe", count_universe)
        monkeypatch.setattr(s, "vector_coverage", count_coverage)

        # Repeated idle ticks must not open _vector_db or scan the universe.
        for _ in range(10):
            tick = s.maintain_vectors()
            assert tick["action"] == "idle"
            assert tick["worked"] is False
            assert tick["in_progress"] is False
        assert db_opens == []
        assert universe_calls == []
        assert coverage_calls == []
    finally:
        s.close()


def test_idle_ingest_vectors_skips_universe_scan_and_write_txn(tmp_path, monkeypatch):
    """Direct ingest_vectors calls on an unchanged DB skip scans and BEGIN IMMEDIATE."""
    s = _store(tmp_path / "m.db")
    try:
        _seed(s, 2)
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 2

        statements = []
        original = s._vector_db

        def traced(*args, **kwargs):
            db = original(*args, **kwargs)
            db.set_trace_callback(statements.append)
            return db

        monkeypatch.setattr(s, "_vector_db", traced)

        # First empty ingest checks staging and prunes without starting a write tx.
        r1 = s.ingest_vectors()
        assert r1["status"] == "OK" and r1["admitted"] == 0
        assert not any("BEGIN IMMEDIATE" in sql for sql in statements)

        # Second call with unchanged DB must not open _vector_db at all.
        statements.clear()
        r2 = s.ingest_vectors()
        assert r2["status"] == "OK" and r2["admitted"] == 0
        assert statements == []
    finally:
        s.close()


def test_new_row_from_external_writer_ingested_on_next_tick(tmp_path):
    """A new row written while idle wakes maintain_vectors immediately on the next tick."""
    path = tmp_path / "m.db"
    s = _store(path)
    worker = _store(path, StorageRole.WORKER)
    try:
        _seed(s, 2, prefix="init")
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 2
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"

        # Separate connection/process inserts a new row.
        worker.put(
            MemoryRecord(
                "episodic",
                "late-row",
                {"text": "arrived while idle"},
                MemoryScope(project="p"),
            )
        )

        # Next tick immediately detects data_version change, backfills and admits it.
        tick = s.maintain_vectors()
        assert tick["action"] == "backfill"
        assert tick["worked"] is True
        assert s.vector_coverage()["covered"] == 3
        assert s.vector_coverage()["missing"] == 0

        # One confirmation tick latches idle again; subsequent ticks do zero work.
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"
    finally:
        worker.close()
        s.close()


def test_worker_staged_row_while_idle_admitted_without_reembedding(tmp_path):
    """Worker-staged rows wake an idle owner and are admitted on the next tick."""
    path = tmp_path / "m.db"
    s = _store(path)
    worker = _store(path, StorageRole.WORKER)
    try:
        _seed(s, 2, prefix="init")
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 2
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"

        owner_embeds_before = len(s.embedder.timings_ms)
        worker.put(
            MemoryRecord(
                "episodic",
                "worker-staged",
                {"text": "pre-embedded by worker"},
                MemoryScope(project="p"),
            )
        )
        assert worker.backfill_vectors()["staged"] >= 1

        tick = s.maintain_vectors()
        assert tick["action"] == "refreshed"
        assert tick["missing"] == 0
        assert len(s.embedder.timings_ms) == owner_embeds_before
        assert s.vector_coverage()["covered"] == 3

        # Confirm then return to idle.
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"
    finally:
        worker.close()
        s.close()


def test_external_vector_or_row_deletion_wakes_idle_owner(tmp_path):
    """Deleting a cached vector or memory row invalidates idle and repairs/prunes."""
    path = tmp_path / "m.db"
    s = _store(path)
    try:
        _seed(s, 2)
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 2
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"

        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM adr001_vec WHERE rowid = (SELECT min(rowid) FROM adr001_vec)")

        assert s.maintain_vectors()["action"] == "backfill"
        assert s.vector_coverage()["missing"] == 0
        assert s.maintain_vectors()["action"] == "refreshed"
        assert s.maintain_vectors()["action"] == "idle"

        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM adr001_memory")

        assert s.maintain_vectors()["action"] == "refreshed"
        assert not s._admission
        assert s.maintain_vectors()["action"] == "idle"
    finally:
        s.close()


@pytest.mark.parametrize("total_rows", [6, 7])
def test_restart_catchup_uses_bounded_cursor_and_avoids_per_batch_coverage_scans(
    tmp_path, monkeypatch, total_rows
):
    """Multi-batch restart catch-up avoids full coverage scans on every batch."""
    path = tmp_path / "m.db"
    w = _store(path, StorageRole.WORKER)
    try:
        _seed(w, total_rows, prefix="bulk")
    finally:
        w.close()

    s = _store(path)
    try:
        coverage_calls = []
        original_coverage = s.vector_coverage

        def count_coverage():
            coverage_calls.append(1)
            return original_coverage()

        monkeypatch.setattr(s, "vector_coverage", count_coverage)

        ticks = []
        for _ in range(10):
            res = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0)
            ticks.append(res)
            if res["action"] == "idle":
                break

        assert ticks[-1]["action"] == "idle"
        assert original_coverage()["covered"] == total_rows
        assert original_coverage()["missing"] == 0
        # Initial scan + final verification (plus at most one EOF scan for exact multiples),
        # never one full coverage scan per 3-row batch.
        assert len(coverage_calls) <= 3
    finally:
        s.close()


def test_non_owner_maintain_vectors_never_opens_db(tmp_path, monkeypatch):
    """Non-owners (e.g. 8105/8114) perform zero DB opens on repeated ticks."""
    path = tmp_path / "m.db"
    owner = _store(path)
    contender = _store(path)
    try:
        _seed(owner, 2)
        db_opens = []
        monkeypatch.setattr(contender, "_vector_db", lambda *a, **kw: db_opens.append(1))
        for _ in range(5):
            res = contender.maintain_vectors()
            assert res["action"] == "denied"
            assert res["status"] == "not_serving_owner"
            assert res["worked"] is False
        assert db_opens == []
        assert contender._change_db is None
    finally:
        contender.close()
        owner.close()


def test_server_memory_ingest_idle_no_rescan_new_row_and_shutdown_releases_lock(
    tmp_path, monkeypatch
):
    """End-to-end lifespan check: idle has zero rescans, new row ingests, shutdown releases lock."""
    from fastapi.testclient import TestClient
    import agent_crew.memory_hybrid as hybrid
    from agent_crew.server import create_app

    path = tmp_path / "m.db"
    s = _store(path)
    _seed(s, 2, prefix="boot")
    assert s.backfill_vectors()["status"] == "OK"
    assert s.ingest_vectors()["admitted"] == 2
    lock_inode = os.stat(s._lease.path).st_ino

    universe_calls = []
    original_universe = s._universe

    def count_universe(*args, **kwargs):
        universe_calls.append(time.monotonic())
        return original_universe(*args, **kwargs)

    monkeypatch.setattr(s, "_universe", count_universe)
    monkeypatch.setenv("AGENT_CREW_MEMORY_BACKEND", "hybrid")
    monkeypatch.setenv("AGENT_CREW_MEMORY_DB", str(path))
    monkeypatch.setenv("AGENT_CREW_MEMORY_INGEST_INTERVAL", "0.05")
    monkeypatch.setattr(hybrid, "HybridMemoryStorage", lambda *a, **kw: s)

    app = create_app(
        str(tmp_path / "tasks.db"),
        project="p",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )

    with TestClient(app) as client:
        # Wait for the initial maintenance tick to publish cached status.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            vec = client.get("/health").json()["hybrid_memory"]["vectors"]
            if vec["status"] == "KNOWN" and vec["finished"]:
                break
            time.sleep(0.02)
        assert client.get("/health").json()["hybrid_memory"]["vectors"]["finished"] is True

        # Allow several idle intervals (~6 ticks) to pass: zero additional DB scans.
        scans_after_boot = len(universe_calls)
        time.sleep(0.35)
        assert len(universe_calls) == scans_after_boot

        # Insert a new row from an independent worker connection while server is idle.
        worker = _store(path, StorageRole.WORKER)
        try:
            worker.put(
                MemoryRecord(
                    "episodic",
                    "live-arrival",
                    {"text": "fresh memory row"},
                    MemoryScope(project="p"),
                )
            )
        finally:
            worker.close()

        # New row must be ingested and reflected in /health within a few short intervals.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            vec = client.get("/health").json()["hybrid_memory"]["vectors"]
            if vec["status"] == "KNOWN" and vec["covered"] == 3 and vec["missing"] == 0:
                break
            time.sleep(0.02)
        vec = client.get("/health").json()["hybrid_memory"]["vectors"]
        assert vec["status"] == "KNOWN"
        assert vec["covered"] == 3
        assert vec["missing"] == 0

        # Once ingested, idle returns to zero rescans.
        time.sleep(0.15)
        scans_after_ingest = len(universe_calls)
        time.sleep(0.35)
        assert len(universe_calls) == scans_after_ingest

    # After lifespan shutdown, the change watcher DB handle is closed and
    # the ingest owner lock is released on the same persistent lock inode.
    assert s._change_db is None
    new_owner = ServingLease(path)
    try:
        assert new_owner.valid()
        assert os.stat(new_owner.path).st_ino == lock_inode
    finally:
        new_owner.close()


def _admitted_digest(storage, rowid):
    for table, rid, _model, digest, _contract in storage._admission:
        if table == "adr001_vec" and rid == rowid:
            return digest
    return None


def test_96_row_restart_append_low_rowid_update_and_worker_staging_during_catchup(
    tmp_path, monkeypatch
):
    """During 96-row catch-up, appends, low-rowid updates, and worker staging enter on next tick."""
    path = tmp_path / "m.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 96, prefix="bulk")

    clock = [0.0]
    s = HybridMemoryStorage(str(path), embedder=_embedder(), role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        universe_calls = []
        coverage_calls = []
        original_universe = s._universe
        original_coverage = s.vector_coverage

        def count_universe(db, rowids=None, **kwargs):
            universe_calls.append((rowids, dict(kwargs)))
            return original_universe(db, rowids=rowids, **kwargs)

        def count_coverage():
            coverage_calls.append(1)
            return original_coverage()

        monkeypatch.setattr(s, "_universe", count_universe)
        monkeypatch.setattr(s, "vector_coverage", count_coverage)

        # Tick 1: first 32 bulk rows admitted, catch-up active at cursor 32.
        t1 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
        assert t1["in_progress"] is True
        assert s._backfill_cursor == 32
        assert s._bulk_committed_cursor == 32
        assert len(s._admission) == 32

        # External changes arrive right after tick 1:
        # 1) Append row 97 from another writer.
        worker.put(MemoryRecord("episodic", "late-97", {"text": "appended row 97"}, MemoryScope(project="p")))
        # 2) In-place update on low rowid 5 (behind bulk cursor 32).
        updated_val = json.dumps({"text": "updated low rowid 5"})
        with sqlite3.connect(path) as db:
            late_rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='late-97'").fetchone()[0]
            db.execute("UPDATE adr001_memory SET value=? WHERE rowid=5", (updated_val,))
            db.commit()
        # 3) Worker inserts and pre-stages row 98.
        worker.put(MemoryRecord("episodic", "worker-98", {"text": "worker staged 98"}, MemoryScope(project="p")))
        with sqlite3.connect(path) as db:
            worker_rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='worker-98'").fetchone()[0]
        assert worker.backfill_vectors(rowids=[worker_rowid])["staged"] == 1

        owner_embeds_before_t2 = len(s.embedder.timings_ms)
        # Tick 2: all three live changes must be admitted on tick 2 without resetting bulk cursor.
        t2 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
        assert t2["in_progress"] is True
        assert _admitted_digest(s, late_rowid) is not None, "appended row 97 delayed past tick 2"
        assert _admitted_digest(s, 5) == sha(updated_val), "low-rowid update waited for wraparound"
        assert _admitted_digest(s, worker_rowid) is not None, "worker-staged row 98 delayed past tick 2"
        # Owner embedded row 97 + row 5 + remaining bulk budget (not worker-staged row 98).
        assert len(s.embedder.timings_ms) - owner_embeds_before_t2 <= 32
        # Bulk cursor progressed past 32 (never reset to None / 0 on owner's writes).
        assert s._backfill_cursor > 32

        # Track behind-cursor missing_vec_for scans on subsequent owner-only bulk ticks.
        behind_scans_before = sum(1 for _, kw in universe_calls if kw.get("missing_vec_for") is not None)
        ticks = [t1, t2]
        for _ in range(10):
            res = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
            ticks.append(res)
            if res["action"] == "idle":
                break
        behind_scans_after = sum(1 for _, kw in universe_calls if kw.get("missing_vec_for") is not None)
        # Owner's own writes during ticks 2..N must NOT re-trigger behind-cursor scans.
        assert behind_scans_after == behind_scans_before
        assert ticks[-1]["action"] == "idle"
        assert original_coverage()["covered"] == 98
        assert original_coverage()["missing"] == 0
        # Only initial + final coverage scans across the entire 98-row catch-up.
        assert len(coverage_calls) == 2
    finally:
        worker.close()
        s.close()


def test_server_memory_ingest_loop_one_interval_arrival_during_paced_catchup_fake_clock(
    tmp_path, monkeypatch
):
    """Paced server loop checks live changes every idle_interval (1s), not 15s, with fake clock."""
    from agent_crew.server import _memory_ingest_loop

    path = tmp_path / "m.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 96, prefix="bulk")

    clock = [0.0]
    sleeps = []

    emb = _embedder()
    orig_produce = emb.produce

    def timed_produce(text, kind="passage"):
        # Each embedding costs 0.05s -> 32 rows take 1.6s -> duty=0.10 paces bulk for 14.4s.
        clock[0] += 0.05
        return orig_produce(text, kind)

    emb.produce = timed_produce
    s = HybridMemoryStorage(str(path), embedder=emb, role=StorageRole.SERVING, clock=lambda: clock[0])

    try:
        db_opens = []
        universe_calls = []
        orig_db = s._vector_db
        orig_universe = s._universe

        def count_db(*args, **kwargs):
            db_opens.append(clock[0])
            return orig_db(*args, **kwargs)

        def count_universe(db, rowids=None, **kwargs):
            universe_calls.append((clock[0], rowids, dict(kwargs)))
            return orig_universe(db, rowids=rowids, **kwargs)

        monkeypatch.setattr(s, "_vector_db", count_db)
        monkeypatch.setattr(s, "_universe", count_universe)

        events = {}
        tick_log = []
        late_rowid = None
        worker_rowid = None
        updated_val = json.dumps({"text": "paced low-rowid update 5"})

        async def fake_sleep(dt):
            sleeps.append(dt)
            clock[0] += dt

        def on_tick(tick_num, result):
            nonlocal late_rowid, worker_rowid
            tick_log.append((tick_num, round(clock[0], 2), result["action"], len(s._admission), len(db_opens)))
            if tick_num == 1:
                assert result["in_progress"] is True
                assert s._backfill_cursor == 32
                events["db_opens_after_t1"] = len(db_opens)
            elif tick_num == 2:
                # Unchanged paced tick: O(1) no-op, zero DB opens!
                assert result["action"] == "paced"
                assert len(db_opens) == events["db_opens_after_t1"]
                # Append row 97 well inside the 14.4s bulk cooldown!
                worker.put(MemoryRecord("episodic", "paced-append-97", {"text": "arrived mid-cooldown"}, MemoryScope(project="p")))
                with sqlite3.connect(path) as db:
                    late_rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='paced-append-97'").fetchone()[0]
                events["append_t"] = clock[0]
            elif tick_num == 3:
                # Admitted on the very next 1s interval!
                assert result["action"] == "live"
                assert _admitted_digest(s, late_rowid) is not None
                assert clock[0] - events["append_t"] <= 1.2
                assert s._backfill_cursor == 32
                events["db_opens_after_t3"] = len(db_opens)
            elif tick_num == 4:
                # Owner's own live write must NOT trigger another scan on the next paced tick!
                assert result["action"] == "paced"
                assert len(db_opens) == events["db_opens_after_t3"]
                # Low-rowid update behind cursor while still inside bulk cooldown!
                with sqlite3.connect(path) as db:
                    db.execute("UPDATE adr001_memory SET value=? WHERE rowid=5", (updated_val,))
                    db.commit()
                events["update_t"] = clock[0]
            elif tick_num == 5:
                assert result["action"] == "live"
                assert _admitted_digest(s, 5) == sha(updated_val)
                assert clock[0] - events["update_t"] <= 1.2
                assert s._backfill_cursor == 32
                # Worker stages row 98 while still inside bulk cooldown!
                worker.put(MemoryRecord("episodic", "paced-worker-98", {"text": "staged mid-cooldown"}, MemoryScope(project="p")))
                with sqlite3.connect(path) as db:
                    worker_rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='paced-worker-98'").fetchone()[0]
                assert worker.backfill_vectors(rowids=[worker_rowid])["staged"] == 1
                events["worker_embeds_before_t6"] = len(s.embedder.timings_ms)
                events["worker_t"] = clock[0]
            elif tick_num == 6:
                assert result["action"] == "live"
                assert _admitted_digest(s, worker_rowid) is not None
                assert len(s.embedder.timings_ms) == events["worker_embeds_before_t6"]
                assert clock[0] - events["worker_t"] <= 1.2
                assert s._backfill_cursor == 32
                events["db_opens_after_t6"] = len(db_opens)
            elif tick_num == 10:
                # Still inside bulk cooldown -> zero DB opens between tick 6 and tick 10!
                assert result["action"] == "paced"
                assert len(db_opens) == events["db_opens_after_t6"]
                assert s._backfill_cursor == 32

        asyncio.run(
            _memory_ingest_loop(
                s,
                idle_interval=1.0,
                backfill_max_duty=0.10,
                backfill_max_sleep=15.0,
                clock=lambda: clock[0],
                sleep=fake_sleep,
                maintain_kwargs={"backfill_limit": 32, "coverage_refresh_interval": 3600.0},
                max_ticks=55,
                on_tick=on_tick,
            )
        )

        # Server NEVER slept > idle_interval (1.0s)!
        assert sleeps and all(dt == 1.0 for dt in sleeps)
        # Bulk catch-up completed after cooldowns and reached idle with all 98 rows covered.
        assert any(entry[2] == "idle" for entry in tick_log)
        assert s.vector_coverage()["covered"] == 98
        assert s.vector_coverage()["missing"] == 0
    finally:
        worker.close()
        s.close()


def test_bad_prefix_does_not_starve_tail_backs_off_and_recovers_exactly_once(
    tmp_path, monkeypatch
):
    """32 unusable prefix rows must not starve row 33, must back off without rescans, and recover once."""
    path = tmp_path / "m.db"
    worker = _store(path, StorageRole.WORKER)
    for i in range(32):
        worker.put(MemoryRecord("episodic", f"bad-{i:03d}", {"text": f"BADPREFIX {i}"}, MemoryScope(project="p")))
    worker.put(MemoryRecord("episodic", "good-33", {"text": "GOOD 33"}, MemoryScope(project="p")))
    with sqlite3.connect(path) as db:
        good_rowid = db.execute("SELECT rowid FROM adr001_memory WHERE key='good-33'").fetchone()[0]

    clock = [0.0]
    bad_enabled = [True]
    emb = _embedder()
    orig_produce = emb.produce

    def flaky_produce(text, kind="passage"):
        pv = orig_produce(text, kind)
        if bad_enabled[0] and "BADPREFIX" in text:
            return ProducedVector(
                pv.producer_kind, pv.model_id, pv.contract_id,
                pv.actual_prefix, "mismatched-digest", pv.vector,
            )
        return pv

    emb.produce = flaky_produce
    s = HybridMemoryStorage(str(path), embedder=emb, role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        admission_events = []
        orig_after_admission = s._after_admission

        def record_admission():
            admission_events.extend(sorted(s._last_ingest_admitted_rowids))
            orig_after_admission()

        s._after_admission = record_admission

        universe_calls = []
        coverage_calls = []
        orig_universe = s._universe
        orig_coverage = s.vector_coverage

        monkeypatch.setattr(
            s, "_universe",
            lambda db, rowids=None, **kw: (universe_calls.append((rowids, dict(kw))), orig_universe(db, rowids=rowids, **kw))[1],
        )
        monkeypatch.setattr(
            s, "vector_coverage",
            lambda: (coverage_calls.append(1), orig_coverage())[1],
        )

        # Tick 1: scans 1..32 -> all 32 unusable -> queued for retry, cursor advances to 32, paced!
        r1 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0, retry_base_delay=2.0)
        assert r1["in_progress"] is True
        assert s._backfill_cursor == 32
        assert s._bulk_committed_cursor == 0
        assert len(s._retry_rows) == 32

        # Tick 2: scans row 33 -> good-33 admitted immediately (no starvation)!
        r2 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0, retry_base_delay=2.0)
        assert r2["in_progress"] is True
        assert _admitted_digest(s, good_rowid) is not None
        assert s._bulk_scan_done is True

        # Ticks 3..5 while in retry backoff (t < 2.0): zero additional coverage/universe/embed calls!
        clock[0] = 0.5
        univ_before_backoff = len(universe_calls)
        embeds_before_backoff = len(emb.timings_ms)
        for _ in range(3):
            rb = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0, retry_base_delay=2.0)
            assert rb["action"] == "backoff"
            assert rb["in_progress"] is True
        assert len(coverage_calls) == 1
        assert len(universe_calls) == univ_before_backoff
        assert len(emb.timings_ms) == embeds_before_backoff

        # Fix the bad prefix and advance clock past retry_base_delay (2.0s).
        bad_enabled[0] = False
        clock[0] = 2.5
        r6 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0, retry_base_delay=2.0)
        assert r6["in_progress"] is False
        assert not s._retry_rows

        r7 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
        assert r7["action"] == "refreshed"
        assert r7["missing"] == 0
        r8 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
        assert r8["action"] == "idle"

        # Every one of the 33 rows was admitted EXACTLY ONCE, with bounded scans!
        assert sorted(admission_events) == list(range(1, 34))
        assert len(admission_events) == 33
        assert len(coverage_calls) == 2
        assert orig_coverage()["covered"] == 33
        assert orig_coverage()["missing"] == 0
    finally:
        worker.close()
        s.close()


def test_temporary_lock_on_ingest_and_stage_tracks_progress_and_recovers_exactly_once(
    tmp_path, monkeypatch
):
    """Temporary LOCKED on ingest/staging stays paced, avoids rescans, and admits each row once."""
    # Case A: staging succeeds for batch 1 (rows 1..3), then ingest fails LOCKED -> drains without re-embedding.
    path_a = tmp_path / "lock_ingest.db"
    worker_a = _store(path_a, StorageRole.WORKER)
    _seed(worker_a, 6, prefix="lock-ingest")
    clock = [0.0]
    s = HybridMemoryStorage(str(path_a), embedder=_embedder(), role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        admission_events = []
        s._after_admission = lambda: admission_events.extend(sorted(s._last_ingest_admitted_rowids))
        coverage_calls = []
        universe_calls = []
        orig_cov = s.vector_coverage
        orig_univ = s._universe
        monkeypatch.setattr(s, "vector_coverage", lambda: (coverage_calls.append(1), orig_cov())[1])
        monkeypatch.setattr(s, "_universe", lambda db, rowids=None, **kw: (universe_calls.append((rowids, dict(kw))), orig_univ(db, rowids=rowids, **kw))[1])

        lock_ingest = [True]
        orig_ingest = s.ingest_vectors
        ingest_calls = [0]

        def flaky_ingest(*args, **kwargs):
            ingest_calls[0] += 1
            # Fail after initial empty-staging drain (call 2 is after first backfill stages 1..3).
            if lock_ingest[0] and ingest_calls[0] >= 2:
                return dict(status="LOCKED", admitted=0, materialized_unpublished=0, refused=0, cleanup_pending=0, fenced=0)
            return orig_ingest(*args, **kwargs)

        monkeypatch.setattr(s, "ingest_vectors", flaky_ingest)

        # Tick 1: stages rows 1..3, ingest fails LOCKED -> scanned=3, committed=0, stays paced!
        r1 = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
        assert r1["action"] == "backoff"
        assert r1["status"] == "LOCKED"
        assert r1["in_progress"] is True
        assert s._backfill_cursor == 3
        assert s._bulk_committed_cursor == 0
        assert s._pending_staged_rowids == {1, 2, 3}
        assert len(s.embedder.timings_ms) == 3

        # During backoff (t < 2.0): zero coverage or universe scans, zero re-embeddings!
        clock[0] = 0.5
        univ_before = len(universe_calls)
        for _ in range(3):
            rb = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
            assert rb["action"] == "backoff"
            assert rb["in_progress"] is True
        assert len(coverage_calls) == 1
        assert len(universe_calls) == univ_before
        assert len(s.embedder.timings_ms) == 3

        # Clear lock and advance clock -> drains 1..3 WITHOUT re-embedding them, then finishes 4..6!
        lock_ingest[0] = False
        clock[0] = 2.5
        for _ in range(8):
            res = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert sorted(admission_events) == [1, 2, 3, 4, 5, 6]
        assert len(admission_events) == 6
        assert len(s.embedder.timings_ms) == 6
        assert len(coverage_calls) == 2
    finally:
        worker_a.close()
        s.close()

    # Case B: _stage_batch fails LOCKED -> cursor does not skip un-staged rows, backs off, then recovers.
    path_b = tmp_path / "lock_stage.db"
    worker_b = _store(path_b, StorageRole.WORKER)
    _seed(worker_b, 6, prefix="lock-stage")
    clock_b = [0.0]
    sb = HybridMemoryStorage(str(path_b), embedder=_embedder(), role=StorageRole.SERVING, clock=lambda: clock_b[0])
    try:
        admitted_b = []
        sb._after_admission = lambda: admitted_b.extend(sorted(sb._last_ingest_admitted_rowids))
        cov_b = []
        orig_cov_b = sb.vector_coverage
        monkeypatch.setattr(sb, "vector_coverage", lambda: (cov_b.append(1), orig_cov_b())[1])

        lock_stage = [True]
        orig_stage = sb._stage_batch
        monkeypatch.setattr(
            sb, "_stage_batch",
            lambda batch: (
                dict(status="LOCKED", staged=0, staged_vectors=0, expired_purged=0, retained_rows=None, retained_bytes=None)
                if lock_stage[0] else orig_stage(batch)
            ),
        )

        r1 = sb.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
        assert r1["action"] == "backoff"
        assert r1["status"] == "LOCKED"
        assert r1["in_progress"] is True
        assert sb._backfill_cursor is None

        clock_b[0] = 0.5
        for _ in range(3):
            assert sb.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)["action"] == "backoff"
        assert len(cov_b) == 1

        lock_stage[0] = False
        clock_b[0] = 2.5
        for _ in range(8):
            res = sb.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert sorted(admitted_b) == [1, 2, 3, 4, 5, 6]
        assert len(admitted_b) == 6
        assert len(cov_b) == 2
    finally:
        worker_b.close()
        sb.close()


def test_temporary_staging_full_drains_backs_off_and_recovers_exactly_once(
    tmp_path, monkeypatch
):
    """STAGING_FULL drains existing staging, backs off when blocked by foreign rows, then recovers once."""
    path = tmp_path / "full.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 6, prefix="full")

    clock = [0.0]
    s = HybridMemoryStorage(str(path), embedder=_embedder(), role=StorageRole.SERVING, clock=lambda: clock[0])
    s.staging_row_cap = 3
    try:
        admitted = []
        s._after_admission = lambda: admitted.extend(sorted(s._last_ingest_admitted_rowids))
        cov_calls = []
        univ_calls = []
        orig_cov = s.vector_coverage
        orig_univ = s._universe
        monkeypatch.setattr(s, "vector_coverage", lambda: (cov_calls.append(1), orig_cov())[1])
        monkeypatch.setattr(s, "_universe", lambda db, rowids=None, **kw: (univ_calls.append((rowids, dict(kw))), orig_univ(db, rowids=rowids, **kw))[1])

        # Fill staging with 3 foreign-contract unexpired rows so drain cannot consume them yet.
        now_wall = time.time()
        with sqlite3.connect(path) as db:
            for i in range(3):
                db.execute(
                    "INSERT INTO adr001_vec_staging VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"foreign-{i}", f"sha-{i}", "other-contract", "w0", "episodic", f"k{i}", "{}",
                     "other-model", "psha", b"\x00\x00\x80\x3f", None, None, 64, now_wall, now_wall + 3600),
                )
            db.commit()

        # Tick 1: hits STAGING_FULL, attempts drain (0 progress), stays paced + backs off!
        r1 = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
        assert r1["action"] == "backoff"
        assert r1["status"] == "STAGING_FULL"
        assert r1["in_progress"] is True
        assert s._backfill_cursor is None

        # Backoff ticks do zero full coverage scans or universe scans.
        clock[0] = 0.5
        univ_before = len(univ_calls)
        for _ in range(3):
            rb = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
            assert rb["action"] == "backoff"
            assert rb["in_progress"] is True
        assert len(cov_calls) == 1
        assert len(univ_calls) == univ_before

        # Expire the foreign rows and advance clock -> _stage_batch purges them and catch-up completes!
        with sqlite3.connect(path) as db:
            db.execute("UPDATE adr001_vec_staging SET expires_at=0 WHERE contract_id='other-contract'")
            db.commit()
        clock[0] = 2.5
        for _ in range(8):
            res = s.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert sorted(admitted) == [1, 2, 3, 4, 5, 6]
        assert len(admitted) == 6
        assert len(cov_calls) == 2
        assert orig_cov()["covered"] == 6
        assert orig_cov()["missing"] == 0
    finally:
        worker.close()
        s.close()

    # Case B: own-contract worker rows fill staging -> STAGING_FULL immediately drains & recovers
    # without re-embedding the worker-staged rows.
    path_own = tmp_path / "full_own.db"
    worker_own = _store(path_own, StorageRole.WORKER)
    _seed(worker_own, 6, prefix="full-own")
    s_own = _store(path_own)
    s_own.staging_row_cap = 3
    try:
        admitted_own = []
        s_own._after_admission = lambda: admitted_own.extend(sorted(s_own._last_ingest_admitted_rowids))
        cov_own = []
        orig_cov_own = s_own.vector_coverage
        monkeypatch.setattr(s_own, "vector_coverage", lambda: (cov_own.append(1), orig_cov_own())[1])

        # Tick 1 admits rows 1..3 and enters catch-up at cursor 3.
        t1 = s_own.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0)
        assert t1["in_progress"] is True
        assert s_own._backfill_cursor == 3

        # Simulate a concurrent worker filling staging with row 4 mid-inference so
        # owner's _stage_batch of [4, 5, 6] hits STAGING_FULL (1 + 3 > cap 3).
        staged_concurrently = [False]
        orig_produce_own = s_own.embedder.produce

        def racing_produce(text, kind="passage"):
            if not staged_concurrently[0]:
                staged_concurrently[0] = True
                assert worker_own.backfill_vectors(rowids=[4])["staged"] == 1
            return orig_produce_own(text, kind)

        s_own.embedder.produce = racing_produce

        # Tick 2 hits STAGING_FULL, drains worker-staged row 4 immediately, stays paced.
        t2 = s_own.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0)
        assert t2["action"] == "drain"
        assert t2["status"] == "OK"
        assert t2["in_progress"] is True
        assert _admitted_digest(s_own, 4) is not None

        # Subsequent ticks finish rows 5..6 and reach idle cleanly with every row admitted once.
        for _ in range(6):
            res = s_own.maintain_vectors(backfill_limit=3, coverage_refresh_interval=3600.0)
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert sorted(admitted_own) == [1, 2, 3, 4, 5, 6]
        assert len(admitted_own) == 6
        assert len(cov_own) == 2
    finally:
        worker_own.close()
        s_own.close()


def test_bounded_live_id_reconciliation_avoids_full_scans_and_preserves_revocation(
    tmp_path, monkeypatch
):
    """Nonempty ingest never scans full live universe, bounds reconcile slices, and revokes deletions."""
    path = tmp_path / "reconcile.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 60, prefix="rec")

    s = _store(path)
    try:
        ingest_univ_calls = []
        in_ingest = [False]
        orig_ingest = s.ingest_vectors
        orig_univ = s._universe

        def wrap_ingest(*args, **kwargs):
            in_ingest[0] = True
            try:
                return orig_ingest(*args, **kwargs)
            finally:
                in_ingest[0] = False

        def wrap_univ(db, rowids=None, **kwargs):
            if in_ingest[0]:
                ingest_univ_calls.append((rowids, dict(kwargs)))
            return orig_univ(db, rowids=rowids, **kwargs)

        monkeypatch.setattr(s, "ingest_vectors", wrap_ingest)
        monkeypatch.setattr(s, "_universe", wrap_univ)

        for _ in range(10):
            res = s.maintain_vectors(
                backfill_limit=15, coverage_refresh_interval=3600.0, reconcile_live_limit=20,
            )
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert len(s._admission) == 60

        # Zero full-universe (rowids=None) calls inside ingest_vectors!
        assert ingest_univ_calls
        assert all(rowids is not None for rowids, _ in ingest_univ_calls)
        assert all(kw.get("rowids_only") is True for _, kw in ingest_univ_calls)
        # During bulk catch-up ticks, reconciliation chunks never exceeded reconcile_live_limit (20),
        # except the final full admitted-set check at idle verification (60 rowids in one bounded IN).
        bulk_reconcile_sizes = [len(rowids) for rowids, _ in ingest_univ_calls[:-1]]
        assert all(sz <= 20 for sz in bulk_reconcile_sizes)

        # Revocation must NOT be weakened: deleting and superseding rows revokes them immediately.
        pub_before = s._publication
        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM adr001_memory WHERE rowid=1")
            db.execute("UPDATE adr001_memory SET superseded_by='replacement' WHERE rowid=2")
            db.commit()

        s.maintain_vectors(backfill_limit=15, coverage_refresh_interval=3600.0)
        admitted_rids = {i[1] for i in s._admission}
        assert 1 not in admitted_rids
        assert 2 not in admitted_rids
        assert len(admitted_rids) == 58
        assert s._publication > pub_before
    finally:
        worker.close()
        s.close()
