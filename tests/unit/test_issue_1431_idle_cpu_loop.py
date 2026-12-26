"""Regression tests for #1431: 8101 idle CPU loop on the ADR-001 ingest owner."""
from __future__ import annotations

import os
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agent_crew.memory_hybrid import HybridMemoryStorage, StorageRole
from agent_crew.memory_runtime import MemoryRecord, MemoryScope
from agent_crew.memory_vectors import OnnxMiniLMEmbedder, ProducerContract, ServingLease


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
