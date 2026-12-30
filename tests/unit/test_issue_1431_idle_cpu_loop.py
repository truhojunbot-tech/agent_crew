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


@pytest.mark.parametrize("burst_size", [1, 32, 33])
def test_rc_finding1_burst_arrivals_with_capped_retry_discover_without_extra_writes(
    tmp_path, burst_size
):
    """Finding 1: with bulk done at 96 and a capped retry (next_retry_at=inf),
    1/32/33 arrivals all admit through bounded continuation without another write,
    and editing the capped-retry row unpins and admits it on the next poll."""
    path = tmp_path / f"burst_{burst_size}.db"
    worker = _store(path, StorageRole.WORKER)
    worker.put(MemoryRecord("episodic", "bad-1", {"text": "BAD_CAP_ROW"}, MemoryScope(project="p")))
    for i in range(2, 97):
        worker.put(MemoryRecord("episodic", f"bulk-{i:03d}", {"text": f"bulk row {i}"}, MemoryScope(project="p")))

    clock = [0.0]
    bad_enabled = [True]
    emb = _embedder()
    orig_produce = emb.produce

    def flaky_produce(text, kind="passage"):
        pv = orig_produce(text, kind)
        if bad_enabled[0] and "BAD_CAP_ROW" in text:
            return ProducedVector(
                pv.producer_kind, pv.model_id, pv.contract_id,
                pv.actual_prefix, "mismatched-digest", pv.vector,
            )
        return pv

    emb.produce = flaky_produce
    s = HybridMemoryStorage(str(path), embedder=emb, role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        admission_events = []
        orig_after = s._after_admission

        def record_admission():
            admission_events.extend(sorted(s._last_ingest_admitted_rowids))
            orig_after()

        s._after_admission = record_admission

        # Drive bulk catch-up to completion at 96 and exhaust retries on row 1 (next_retry_at=inf).
        for _ in range(10):
            clock[0] += 100.0
            s.maintain_vectors(
                backfill_limit=32, coverage_refresh_interval=3600.0,
                retry_base_delay=1.0, retry_max_delay=2.0, retry_max_attempts=2,
            )
            if s._bulk_scan_done and 1 in s._retry_rows and s._retry_rows[1]["next_retry_at"] == float("inf"):
                break
        assert s._bulk_scan_done is True
        assert s._retry_rows[1]["next_retry_at"] == float("inf")
        assert len(s._admission) == 95  # rows 2..96 admitted

        # Append burst_size rows (97..96+burst_size) together in one batch.
        burst_rowids = []
        for i in range(burst_size):
            worker.put(
                MemoryRecord("episodic", f"burst-{i:03d}", {"text": f"burst entry {i}"}, MemoryScope(project="p"))
            )
        with sqlite3.connect(path) as db:
            burst_rowids = [
                r[0] for r in db.execute(
                    "SELECT rowid FROM adr001_memory WHERE key LIKE 'burst-%' ORDER BY rowid ASC"
                ).fetchall()
            ]
        assert len(burst_rowids) == burst_size

        # Poll with allow_bulk=False and ZERO further writes:
        # Poll 1 handles up to 32 rows; Poll 2 must handle row 33 without any extra write!
        p1 = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert p1["worked"] is True
        admitted_after_p1 = {rid for rid in burst_rowids if _admitted_digest(s, rid) is not None}
        assert len(admitted_after_p1) == min(32, burst_size)

        if burst_size > 32:
            p2 = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
            assert p2["worked"] is True
            admitted_after_p2 = {rid for rid in burst_rowids if _admitted_digest(s, rid) is not None}
            assert admitted_after_p2 == set(burst_rowids), (
                f"row 129 starved after bounded burst: missing {set(burst_rowids) - admitted_after_p2}"
            )

        # No further work on subsequent paced polls once burst is complete.
        p_idle = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert p_idle["worked"] is False

        # Every burst row admitted EXACTLY ONCE.
        burst_admissions = [rid for rid in admission_events if rid in set(burst_rowids)]
        assert sorted(burst_admissions) == burst_rowids
        assert len(burst_admissions) == burst_size

        # Updating the capped-retry row 1 with a new valid value must clear its cap and admit it on next poll.
        fixed_val = json.dumps({"text": "FIXED_ROW_1"})
        with sqlite3.connect(path) as db:
            db.execute("UPDATE adr001_memory SET value=? WHERE rowid=1", (fixed_val,))
            db.commit()
        p_fix = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert p_fix["worked"] is True
        assert _admitted_digest(s, 1) == sha(fixed_val)
        assert 1 not in s._retry_rows
    finally:
        worker.close()
        s.close()


def test_rc_finding1_interleaved_commit_delayed_staging_lock_and_restart(tmp_path, monkeypatch):
    """Finding 1: interleaved append/edit/delete/worker-staging during drain are discovered on
    the very next poll without another write, delayed staging never double-admits, lock recovery
    and restart preserve exactly-once admission."""
    path = tmp_path / "interleaved.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 96, prefix="base")

    clock = [0.0]
    s = HybridMemoryStorage(str(path), embedder=_embedder(), role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        admission_events = []
        interleaved_hook = [None]
        orig_after = s._after_admission

        def on_after_admission():
            admission_events.extend(sorted(s._last_ingest_admitted_rowids))
            hook = interleaved_hook[0]
            if hook is not None:
                interleaved_hook[0] = None
                hook()
            orig_after()

        s._after_admission = on_after_admission

        # Tick 1: first 32 rows admitted, catch-up active at cursor 32.
        t1 = s.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
        assert t1["in_progress"] is True
        assert s._backfill_cursor == 32

        # Append row 97. During row 97's drain (_after_admission), concurrently commit:
        # - row 98 (append)
        # - row 5 value update (behind cursor)
        # - row 6 deletion (behind cursor)
        # - row 99 inserted + worker-staged
        worker.put(MemoryRecord("episodic", "live-97", {"text": "row 97"}, MemoryScope(project="p")))
        updated_5 = json.dumps({"text": "interleaved edit on row 5"})
        ids = {}

        def commit_interleaved():
            worker.put(MemoryRecord("episodic", "live-98", {"text": "interleaved row 98"}, MemoryScope(project="p")))
            worker.put(MemoryRecord("episodic", "live-99", {"text": "interleaved worker 99"}, MemoryScope(project="p")))
            with sqlite3.connect(path) as db:
                ids["98"] = db.execute("SELECT rowid FROM adr001_memory WHERE key='live-98'").fetchone()[0]
                ids["99"] = db.execute("SELECT rowid FROM adr001_memory WHERE key='live-99'").fetchone()[0]
                db.execute("UPDATE adr001_memory SET value=? WHERE rowid=5", (updated_5,))
                db.execute("DELETE FROM adr001_memory WHERE rowid=6")
                db.commit()
            assert worker.backfill_vectors(rowids=[ids["99"]])["staged"] == 1

        interleaved_hook[0] = commit_interleaved
        with sqlite3.connect(path) as db:
            ids["97"] = db.execute("SELECT rowid FROM adr001_memory WHERE key='live-97'").fetchone()[0]

        # Poll 1 handles row 97; interleaved commit lands DURING row 97's drain!
        p1 = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert p1["worked"] is True
        assert _admitted_digest(s, ids["97"]) is not None
        assert "98" in ids  # hook ran

        owner_embeds_before_p2 = len(s.embedder.timings_ms)
        # Poll 2 (ZERO extra external writes, allow_bulk=False) MUST discover and apply ALL FOUR!
        p2 = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert p2["worked"] is True
        assert _admitted_digest(s, ids["98"]) is not None, "interleaved append 98 missed!"
        assert _admitted_digest(s, ids["99"]) is not None, "interleaved worker-staged 99 missed!"
        assert _admitted_digest(s, 5) == sha(updated_5), "interleaved behind-cursor edit 5 missed!"
        assert _admitted_digest(s, 6) is None, "interleaved delete 6 not revoked!"
        # Owner embedded 98 + 5 (2 rows), NOT worker-staged 99!
        assert len(s.embedder.timings_ms) - owner_embeds_before_p2 == 2

        # Delayed staging: worker stages row 97 AFTER owner already admitted it.
        # Next poll must drain/clean staging WITHOUT double-admitting row 97!
        assert worker.backfill_vectors(rowids=[ids["97"]])["staged"] == 1
        admissions_of_97_before = admission_events.count(ids["97"])
        assert admissions_of_97_before == 1
        s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
        assert admission_events.count(ids["97"]) == 1, "delayed worker staging double-admitted row 97!"
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT count(*) FROM adr001_vec_staging").fetchone()[0] == 0

        # Lock recovery on a live append burst: temporary LOCKED during staging must NOT lose rows.
        lock_stage = [True]
        orig_stage = s._stage_batch
        monkeypatch.setattr(
            s, "_stage_batch",
            lambda batch: (
                dict(status="LOCKED", staged=0, staged_vectors=0, expired_purged=0, retained_rows=None, retained_bytes=None)
                if lock_stage[0] else orig_stage(batch)
            ),
        )
        worker.put(MemoryRecord("episodic", "live-100", {"text": "locked row 100"}, MemoryScope(project="p")))
        with sqlite3.connect(path) as db:
            ids["100"] = db.execute("SELECT rowid FROM adr001_memory WHERE key='live-100'").fetchone()[0]
        p_lock = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
        assert p_lock["action"] == "backoff"
        assert p_lock["status"] == "LOCKED"
        assert _admitted_digest(s, ids["100"]) is None

        # Unlock and advance clock past backoff -> row 100 admitted without any extra write!
        lock_stage[0] = False
        clock[0] += 3.0
        p_rec = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0, error_backoff_base=2.0)
        assert p_rec["worked"] is True
        assert _admitted_digest(s, ids["100"]) is not None
        assert admission_events.count(ids["100"]) == 1
    finally:
        s.close()

    # Restart: fresh owner starts with empty admission, catches up all 99 live rows + interleaved arrival once.
    s2 = _store(path)
    try:
        restarted_admissions = []
        interleaved_on_boot = [False]
        orig_after2 = s2._after_admission

        def after_boot_admission():
            restarted_admissions.extend(sorted(s2._last_ingest_admitted_rowids))
            if not interleaved_on_boot[0]:
                interleaved_on_boot[0] = True
                worker.put(MemoryRecord("episodic", "boot-interleaved", {"text": "arrived during boot"}, MemoryScope(project="p")))
            orig_after2()

        s2._after_admission = after_boot_admission
        for _ in range(15):
            res = s2.maintain_vectors(backfill_limit=32, coverage_refresh_interval=3600.0)
            if res["action"] == "idle":
                break
        assert res["action"] == "idle"
        assert s2.vector_coverage()["covered"] == 100
        assert s2.vector_coverage()["missing"] == 0
        assert len(restarted_admissions) == 100
        assert len(set(restarted_admissions)) == 100
    finally:
        worker.close()
        s2.close()


def test_rc_finding2_examined_work_stays_constant_across_corpus_scale_near_catchup_end(
    tmp_path, monkeypatch
):
    """Finding 2: recurring appends, low-ID edits, and low-ID deletes/supersessions near the
    end of catch-up must keep total SQLite scanned work O(1) (independent of corpus size),
    and bulk scans over covered/checkpoint rows must bound examined work per poll."""
    def measure_near_end(total_rows: int, historical_changes: int) -> dict:
        path = tmp_path / f"scale_{total_rows}.db"
        worker = _store(path, StorageRole.WORKER)
        # Seed total_rows in one transaction for fast test setup.
        with sqlite3.connect(path) as db:
            db.executemany(
                "INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                [
                    ("episodic", f"row-{i:05d}", json.dumps({"text": f"body {i}"}), '{"project":"p"}', 1, 1.0)
                    for i in range(1, total_rows + 1)
                ],
            )
            db.commit()

        s = _store(path)
        try:
            # Fast-forward to near end of catch-up: rows 1..(total_rows - 32) already covered & admitted,
            # bulk cursor at (total_rows - 32), bulk_high_water at total_rows.
            covered_end = total_rows - 32
            model = s.serving_model()
            vec_blob = np.asarray([1.0, 0.0], dtype=np.float32).tobytes()
            admitted = set()
            with sqlite3.connect(path) as db:
                vec_rows = []
                for i in range(1, covered_end + 1):
                    text = f"body {i}"
                    digest = sha(model.passage_prefix + text)
                    vec_rows.append((i, model.model_id, digest, vec_blob, model.contract_id))
                    admitted.add(("adr001_vec", i, model.model_id, digest, model.contract_id))
                db.executemany(
                    "INSERT INTO adr001_vec(rowid,model_id,content_sha,vec,producer_contract_id) VALUES (?,?,?,?,?)",
                    vec_rows,
                )
                db.executemany(
                    "INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(1,'upsert')",
                    [()] * (historical_changes - total_rows),
                )
                max_seq = db.execute("SELECT MAX(seq) FROM adr001_vec_changes").fetchone()[0]
                db.commit()

            s._admission = frozenset(admitted)
            s._publication = 1
            s._backfill_in_progress = True
            s._backfill_cursor = covered_end
            s._bulk_committed_cursor = covered_end
            s._bulk_high_water = total_rows
            s._live_high_water = total_rows
            if hasattr(s, "_observed_max_rowid"):
                s._observed_max_rowid = total_rows
            s._change_seq = max_seq
            s._observed_change_seq = max_seq
            s._bulk_scan_done = False
            s._catchup_model_key = (id(s.embedder), model.model_id, model.contract_id, model.binding, model.epoch)
            s._last_maintenance_token = s._db_change_token()

            # Instrument EVERY sqlite3 connection opened via _vector_db with progress_handler(100 VM ops).
            cb_counter = [0]
            orig_vector_db = s._vector_db

            def metered_vector_db(*args, **kwargs):
                db = orig_vector_db(*args, **kwargs)
                db.set_progress_handler(lambda: (cb_counter.__setitem__(0, cb_counter[0] + 1), 0)[1], 100)
                return db

            monkeypatch.setattr(s, "_vector_db", metered_vector_db)
            if s._change_db is not None:
                s._change_db.set_progress_handler(lambda: (cb_counter.__setitem__(0, cb_counter[0] + 1), 0)[1], 100)

            metrics = {"append_cbs": [], "edit_cbs": 0, "delete_cbs": 0, "prune_cbs": []}

            # 1) Three recurring external appends on paced ticks (allow_bulk=False).
            for k in range(3):
                worker.put(MemoryRecord("episodic", f"app-{k}", {"text": f"recurring append {k}"}, MemoryScope(project="p")))
                with sqlite3.connect(path) as db:
                    app_rid = db.execute("SELECT rowid FROM adr001_memory WHERE key=?", (f"app-{k}",)).fetchone()[0]
                cb_counter[0] = 0
                res = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
                metrics["append_cbs"].append(cb_counter[0])
                assert res["worked"] is True
                assert _admitted_digest(s, app_rid) is not None

            # 2) Low-ID edit at rowid=5 (far behind cursor).
            new_val = json.dumps({"text": "edited low row 5"})
            with sqlite3.connect(path) as db:
                db.execute("UPDATE adr001_memory SET value=? WHERE rowid=5", (new_val,))
                db.commit()
            cb_counter[0] = 0
            res = s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
            metrics["edit_cbs"] = cb_counter[0]
            assert res["worked"] is True
            assert _admitted_digest(s, 5) == sha(new_val)

            # 3) Low-ID delete (rowid=6) and supersession (rowid=7) -> immediate revocation!
            with sqlite3.connect(path) as db:
                db.execute("DELETE FROM adr001_memory WHERE rowid=6")
                db.execute("UPDATE adr001_memory SET superseded_by='newer' WHERE rowid=7")
                db.commit()
            cb_counter[0] = 0
            s.maintain_vectors(backfill_limit=32, allow_bulk=False, coverage_refresh_interval=3600.0)
            metrics["delete_cbs"] = cb_counter[0]
            assert _admitted_digest(s, 6) is None, "deleted low rowid 6 not immediately revoked"
            assert _admitted_digest(s, 7) is None, "superseded low rowid 7 not immediately revoked"

            # Cross the old 128-change threshold with a tail beyond the 64-row
            # consumption budget. Meter the entire poll, including its DELETE.
            with sqlite3.connect(path) as db:
                db.executemany("UPDATE adr001_memory SET version=version+1 WHERE rowid=1", [()] * 129)
                db.commit()
                last_seq = db.execute("SELECT MAX(seq) FROM adr001_vec_changes").fetchone()[0]
                # The fourth poll is paced, with no new work to trigger cleanup.
                for unconsumed in (65, 1, 0, 0):
                    before = db.execute("SELECT COUNT(*) FROM adr001_vec_changes").fetchone()[0]
                    cb_counter[0] = 0
                    s.maintain_vectors(backfill_limit=32, allow_bulk=False)
                    metrics["prune_cbs"].append(cb_counter[0])
                    remaining, first = db.execute("SELECT COUNT(*), MIN(seq) FROM adr001_vec_changes").fetchone()
                    assert last_seq - s._change_seq == unconsumed
                    assert before - remaining == min(128, before - unconsumed)
                    if remaining:
                        assert first == last_seq - remaining + 1

            return metrics
        finally:
            worker.close()
            s.close()

    small = measure_near_end(128, 128)
    large = measure_near_end(2048, 46_525)

    # Corpus is 16x larger (2048 vs 128), yet per-poll SQLite work MUST NOT scale linearly!
    # Allow generous constant slack (3x + 50), whereas linear anti-join / full-reconcile scales >10x.
    assert max(large["append_cbs"]) <= max(small["append_cbs"]) * 3 + 50, (
        f"append scanned work scaled with corpus size: small={small['append_cbs']} large={large['append_cbs']}"
    )
    assert large["edit_cbs"] <= small["edit_cbs"] * 3 + 50, (
        f"low-ID edit scanned work scaled with corpus size: small={small['edit_cbs']} large={large['edit_cbs']}"
    )
    assert large["delete_cbs"] <= small["delete_cbs"] * 3 + 50, (
        f"low-ID delete scanned work scaled with corpus size: small={small['delete_cbs']} large={large['delete_cbs']}"
    )
    assert max(large["prune_cbs"]) <= max(small["prune_cbs"]) * 3 + 50, (
        f"prune work scaled with backlog: small={small['prune_cbs']} large={large['prune_cbs']}"
    )


def test_restart_prunes_in_chunks_and_retries_locked_idle_tick(tmp_path, monkeypatch):
    path = tmp_path / "prune.db"
    s = _store(path)
    try:
        _seed(s, 1)
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 1
        with sqlite3.connect(path) as db:
            # Startup sees 3 full chunks. No live writes after this point.
            db.executemany("UPDATE adr001_memory SET version=version+1", [()] * 383)
            db.commit()

            def remaining():
                return db.execute("SELECT COUNT(*) FROM adr001_vec_changes").fetchone()[0]

            assert remaining() == 384
            assert s.maintain_vectors()["action"] == "refreshed"
            assert remaining() == 256
            monkeypatch.setattr(s, "_universe", lambda *a, **kw: pytest.fail("cleanup rescanned memory"))
            db.execute("BEGIN IMMEDIATE")
            locked = s.maintain_vectors()
            assert locked["status"] == "LOCKED" and not locked["worked"]
            assert remaining() == 256
            db.rollback()
            for expected in (128, 0):
                s.maintain_vectors()
                assert remaining() == expected

        monkeypatch.setattr(s, "_vector_db", lambda *a, **kw: pytest.fail("idle reopened DB"))
        for _ in range(4):
            assert s.maintain_vectors()["action"] == "idle"
    finally:
        s.close()


def test_idle_prune_preserves_update_committed_before_delete(tmp_path, monkeypatch):
    path = tmp_path / "arrival.db"
    s = _store(path)
    try:
        _seed(s, 1)
        assert s.backfill_vectors()["status"] == "OK"
        assert s.ingest_vectors()["admitted"] == 1
        with sqlite3.connect(path) as db:
            db.executemany("UPDATE adr001_memory SET version=version+1", [()] * 128)
            db.commit()
            assert s.maintain_vectors()["action"] == "refreshed"
            consumed = s._change_seq
            new_value = json.dumps({"text": "arrived during idle cleanup"})
            prune = s._prune_change_log

            def concurrent_update():
                db.execute("UPDATE adr001_memory SET value=?", (new_value,))
                db.commit()
                return prune()

            with monkeypatch.context() as patch:
                patch.setattr(s, "_prune_change_log", concurrent_update)
                s.maintain_vectors()
            arrivals = db.execute("SELECT seq,kind FROM adr001_vec_changes ORDER BY seq").fetchall()
            assert [seq for seq, _ in arrivals] == [consumed + 1, consumed + 2]
            assert {kind for _, kind in arrivals} == {"upsert", "vec_del"}
            s.maintain_vectors()
            assert _admitted_digest(s, 1) == sha(new_value)
            assert s._change_seq == consumed + 2
    finally:
        s.close()


def test_metadata_only_polls_drain_change_log_without_more_writes(tmp_path, monkeypatch):
    path = tmp_path / "metadata.db"
    s = _store(path)
    try:
        _seed(s, 1)
        assert s.maintain_vectors()["action"] == "backfill"
        assert s.maintain_vectors()["action"] == "refreshed"
        with sqlite3.connect(path) as db:
            for _ in range(130):
                db.execute("UPDATE adr001_memory SET version=version+1")
                db.commit()
                s.maintain_vectors()
            for _ in range(3):
                s.maintain_vectors()
            assert db.execute("SELECT COUNT(*) FROM adr001_vec_changes").fetchone()[0] == 0
        monkeypatch.setattr(s, "_vector_db", lambda *a, **kw: pytest.fail("idle reopened DB"))
        assert s.maintain_vectors()["action"] == "idle"
    finally:
        s.close()


def test_rc_finding2_bulk_scan_bounds_examined_rows_over_checkpoints_and_covered(
    tmp_path, monkeypatch
):
    """Finding 2: a bulk tick scanning through many already-covered or checkpoint rows
    must bound examined rows per poll via scan_limit rather than walking the whole corpus."""
    def measure_bulk_tick(checkpoint_count: int) -> int:
        path = tmp_path / f"ckpt_{checkpoint_count}.db"
        s = _store(path)
        try:
            with sqlite3.connect(path) as db:
                db.executemany(
                    "INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                    [
                        ("checkpoint", f"cp-{i:05d}", json.dumps({"text": f"cp {i}"}), '{"project":"p"}', 1, 1.0)
                        for i in range(1, checkpoint_count + 1)
                    ] + [
                        ("episodic", "tail-row", json.dumps({"text": "tail eligible"}), '{"project":"p"}', 1, 1.0)
                    ],
                )
                db.commit()
            model = s.serving_model()
            s._backfill_in_progress = True
            s._backfill_cursor = 0
            s._bulk_committed_cursor = 0
            s._bulk_high_water = checkpoint_count + 1
            s._live_high_water = checkpoint_count + 1
            s._bulk_scan_done = False
            s._catchup_model_key = (id(s.embedder), model.model_id, model.contract_id, model.binding, model.epoch)
            s._last_maintenance_token = s._db_change_token()

            cb_counter = [0]
            orig_vector_db = s._vector_db

            def metered_vector_db(*args, **kwargs):
                db = orig_vector_db(*args, **kwargs)
                db.set_progress_handler(lambda: (cb_counter.__setitem__(0, cb_counter[0] + 1), 0)[1], 100)
                return db

            monkeypatch.setattr(s, "_vector_db", metered_vector_db)
            s.maintain_vectors(backfill_limit=32, allow_bulk=True, coverage_refresh_interval=3600.0)
            return cb_counter[0]
        finally:
            s.close()

    small_cbs = measure_bulk_tick(150)
    large_cbs = measure_bulk_tick(2500)
    assert large_cbs <= small_cbs * 3 + 50, (
        f"bulk scan examined work scaled with checkpoint prefix: small={small_cbs} large={large_cbs}"
    )


def test_rc_server_loop_live_burst_extends_bulk_cooldown_without_delaying_live_polls(tmp_path):
    """_memory_ingest_loop accounts for live burst CPU in bulk cooldown while still polling
    live arrivals at idle_interval (1s) and completing a 33-row live burst across consecutive polls."""
    from agent_crew.server import _memory_ingest_loop

    path = tmp_path / "loop_burst.db"
    worker = _store(path, StorageRole.WORKER)
    _seed(worker, 96, prefix="bulk")

    clock = [0.0]
    sleeps = []
    emb = _embedder()
    orig_produce = emb.produce

    def timed_produce(text, kind="passage"):
        clock[0] += 0.05
        return orig_produce(text, kind)

    emb.produce = timed_produce
    s = HybridMemoryStorage(str(path), embedder=emb, role=StorageRole.SERVING, clock=lambda: clock[0])
    try:
        burst_rowids = []
        tick_actions = []

        async def fake_sleep(dt):
            sleeps.append(dt)
            clock[0] += dt

        def on_tick(tick_num, result):
            tick_actions.append((tick_num, round(clock[0], 2), result.get("action"), result.get("bulk_worked")))
            if tick_num == 2:
                # Inject a 33-row burst mid-cooldown (bulk cursor is 32).
                for i in range(33):
                    worker.put(
                        MemoryRecord("episodic", f"loop-burst-{i:02d}", {"text": f"lb {i}"}, MemoryScope(project="p"))
                    )
                with sqlite3.connect(path) as db:
                    burst_rowids.extend(
                        r[0] for r in db.execute(
                            "SELECT rowid FROM adr001_memory WHERE key LIKE 'loop-burst-%' ORDER BY rowid ASC"
                        ).fetchall()
                    )
            elif tick_num == 3:
                # First 32 burst rows handled on tick 3 (within 1s!).
                admitted = {rid for rid in burst_rowids if _admitted_digest(s, rid) is not None}
                assert len(admitted) == 32
                assert result["action"] == "live"
                assert result["bulk_worked"] is False
            elif tick_num == 4:
                # 33rd burst row handled on tick 4 with ZERO extra writes (within 1s!).
                admitted = {rid for rid in burst_rowids if _admitted_digest(s, rid) is not None}
                assert admitted == set(burst_rowids)
                assert result["action"] == "live"
                assert result["bulk_worked"] is False
            elif tick_num == 12:
                # Live burst spent ~1.65s of CPU at t~4.2s -> bulk cooldown extended past t=16s,
                # so tick 12 (t~12.2s) must still be paced (bulk paused while live burst cooled down).
                assert result["action"] == "paced"
                assert result["bulk_worked"] is False

        asyncio.run(
            _memory_ingest_loop(
                s,
                idle_interval=1.0,
                backfill_max_duty=0.10,
                backfill_max_sleep=15.0,
                clock=lambda: clock[0],
                sleep=fake_sleep,
                maintain_kwargs={"backfill_limit": 32, "coverage_refresh_interval": 3600.0},
                max_ticks=65,
                on_tick=on_tick,
            )
        )
        assert sleeps and all(dt == 1.0 for dt in sleeps)
        assert s.vector_coverage()["covered"] == 129
        assert s.vector_coverage()["missing"] == 0
        assert any(a == "idle" for _, _, a, _ in tick_actions)
    finally:
        worker.close()
        s.close()
