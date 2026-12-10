"""Retained serving, delivery, and static-map contracts on isolated fixtures."""
import ast
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from agent_crew import memory_hybrid as hybrid
from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage, _canonical_scope_json
from agent_crew.memory_delivery import pending, prove_delivery, render_predecessors, credit_result
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

SCOPE = MemoryScope(project="fixture", fleet="fleet")


def test_t39_t45_partial_callback_has_no_io(monkeypatch):
    def fail(*a, **kw):
        raise AssertionError("I/O or hashing in callback")
    monkeypatch.setattr(sqlite3, "connect", fail)
    monkeypatch.setattr(hashlib, "sha256", fail)
    result = hybrid.partial_response("deadline", time.monotonic()-.01)
    assert result["status"] == "PARTIAL"
    assert result["head"] == result["middle"] == result["standing_overflow"] == []
    assert result["latency_ms"] >= 10


def test_t40_t46_complete_receipt_and_clamps(tmp_path):
    store = hybrid.HybridMemoryStorage(str(tmp_path/"memory.db"))
    store.put(MemoryRecord("decision", "standing:one", {"text": "signal"}, SCOPE))
    result = store.retrieve_ranked(SCOPE, "signal", "coordinator", 10**6, 10**9)
    assert result["status"] == "COMPLETE"
    assert result["contract"] == "v6"
    assert result["as_of"]["identities"][0]["incarnation"]
    assert len(result["middle"]) <= 96


def test_t44_t56_changed_row_is_not_served(tmp_path, monkeypatch):
    store = hybrid.HybridMemoryStorage(str(tmp_path/"memory.db"))
    key = "standing:one"
    store.put(MemoryRecord("decision", key, {"text": "signal"}, SCOPE))
    rank = store._rank_middle
    def changed(*args):
        store.put(MemoryRecord("decision", key, {"text": "new signal"}, SCOPE, 2))
        return rank(*args)
    monkeypatch.setattr(store, "_rank_middle", changed)
    result = store.retrieve_ranked(SCOPE, "signal", "coordinator", 96, 65536)
    assert result["status"] == "PARTIAL"
    assert result["head"] == result["middle"] == []
    assert result["reason"] == "STALE_IDENTITY"


def test_t41_saturated_pool_keeps_default_executor_available(monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    class Stalled:
        def retrieve_ranked(self, *args, **kwargs):
            entered.set()
            release.wait(2)
            return hybrid.partial_response("deadline", time.monotonic())
    async def run():
        tasks = [asyncio.create_task(hybrid.retrieve_ranked_bounded(
            Stalled(), SCOPE, "", "", 1, 1, deadline=time.monotonic()+.05))
                 for _ in range(hybrid.RANKED_WORKERS)]
        await asyncio.to_thread(entered.wait, .5)
        result = await hybrid.retrieve_ranked_bounded(Stalled(), SCOPE, "", "", 1, 1)
        assert result["reason"] == "saturated"
        assert await asyncio.to_thread(lambda: "healthy") == "healthy"
        results = await asyncio.gather(*tasks)
        assert all(r["reason"] == "deadline" for r in results)
    try:
        asyncio.run(run())
    finally:
        release.set()


def test_t49_argv_real_fake_provider_and_t50_fast_exit():
    payload = b"fixture decision evidence"
    observation = pending("nonce", "argv", payload, [], ["parent"])
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(2)", payload.decode()],
        stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline() == b"ready\n"
        assert prove_delivery(observation, child.pid)["state"] == "delivered"
    finally:
        child.terminate()
        child.wait(timeout=3)
    assert prove_delivery(observation, child.pid)["state"] == "unknown"


def test_t51_stdin_fsync_and_failures(tmp_path):
    from agent_crew.server import _write_dispatch_prompt_file
    payload = b"fixture evidence"
    observation = pending("nonce", "stdin_file", payload, [], ["parent"])
    path = _write_dispatch_prompt_file(str(tmp_path), "task", payload)
    with open(path, "rb") as stream:
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=stream)
        assert prove_delivery(observation, child.pid, prompt_path=path)["state"] == "delivered"
        child.wait(timeout=3)
    assert prove_delivery(observation, None, prompt_path=path)["state"] == "unknown"
    assert prove_delivery(observation, 1, prompt_path=str(tmp_path/"missing"))["state"] == "unknown"


def test_t52_t55_nonce_bytes_recall_not_adoption(tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("delivery", "implement", "fixture"))
    queue.record_attribution("delivery")
    observation = pending("new", "argv", b"bytes",
                          [{"logical_key": "task:parent:decision", "layer": "decision",
                            "canonical_scope_json": _canonical_scope_json(
                                MemoryScope(project="fixture", task_id="parent"))}], ["parent"])
    observation["state"] = "delivered"
    queue.patch_context("delivery", {"memory_delivery": observation})
    def recalled():
        with queue._connect() as db:
            return db.execute("SELECT required_context_recalled FROM task_attribution "
                              "WHERE task_id='delivery'").fetchone()[0]
    for nonce in (None, "old"):
        credit_result(queue, "delivery", nonce)
        assert recalled() is None
    credit_result(queue, "delivery", "new")
    assert recalled() == 1
    assert queue.get_task_context("delivery")["memory_delivery"]["adoption"] is None


def test_t54_unsupported_transport():
    observation = pending("nonce", "http", b"payload", [], ["parent"])
    assert prove_delivery(observation, 1)["state"] == "unknown"


def test_t54_rendered_identity_is_not_relabelled(tmp_path):
    store = SQLiteMemoryStorage(str(tmp_path/"memory.db"))
    key = "task:parent:decision"
    store.put(MemoryRecord("decision", key, {"text": "original"}, MemoryScope(project="fixture", task_id="parent")))
    rendered, identities = render_predecessors(
        store, "fixture", ["parent"], deadline=time.monotonic()+1)
    store.put(MemoryRecord("decision", key, {"text": "changed"}, MemoryScope(project="fixture", task_id="parent"), 2))
    assert "original" in rendered and "changed" not in rendered
    assert identities[0]["revision"] == 1


def unmapped_writers(source, filename):
    """Enumerate actual SQL owner functions, not a count of grep hits."""
    allowed = {
        ("memory_runtime.py", "_append_revision"),
        ("memory_runtime.py", "put_many"),
    }
    tree = ast.parse(source)
    bad = []
    def visit(node, owner=""):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = node.name
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"execute", "executemany"}:
            sql = node.args[0] if node.args else None
            if isinstance(sql, ast.Constant) and isinstance(sql.value, str):
                normalized = " ".join(sql.value.upper().split())
                if normalized.startswith("INSERT INTO ADR001_MEMORY"):
                    if ((filename, owner) not in allowed or "INCARNATION" not in normalized
                            or not any("_revision_head" in ast.get_source_segment(source, n)
                                       for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                                       and n.name == owner)):
                        bad.append((filename, owner, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, owner)
    visit(tree)
    return bad


def test_t75_writer_map_and_negative():
    root = Path(__file__).resolve().parents[2]/"src"/"agent_crew"
    assert not [site for path in root.glob("*.py")
                for site in unmapped_writers(path.read_text(), path.name)]
    assert unmapped_writers(
        'def bypass(db):\n db.execute("INSERT INTO adr001_memory(layer,key) VALUES (?,?)", ("decision","x"))',
        "new_writer.py")


def test_t46_no_bare_revision_range_reader():
    root = Path(__file__).resolve().parents[2]/"src"/"agent_crew"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name == "_family_sql":
                continue
            for child in ast.walk(node):
                if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Add):
                    assert not (isinstance(child.right, ast.Constant)
                                and child.right.value in {"@v", "@v\uffff"}), (path, node.name)


def test_t41_progress_cancellation_releases_snapshot(tmp_path, monkeypatch):
    store = hybrid.HybridMemoryStorage(str(tmp_path/"memory.db"))
    def expensive(db, *args):
        db.execute("WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<100000000) "
                   "SELECT sum(x) FROM n").fetchone()
        return []
    monkeypatch.setattr(store, "_candidates", expensive)
    async def run():
        result = await hybrid.retrieve_ranked_bounded(
            store, SCOPE, "", "", 1, 1, deadline=time.monotonic()+.05)
        assert result["status"] == "PARTIAL"
        assert result["head"] == result["middle"] == []
        # The statement's progress handler closes the worker read connection.
        await asyncio.to_thread(lambda: None)
    asyncio.run(run())
    with sqlite3.connect(store.path, timeout=.2) as db:
        assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0


def test_t53_retry_invalidates_old_delivery(tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("retry-delivery", "implement", "fixture"))
    queue.record_attribution("retry-delivery")
    old = pending("old", "argv", b"old bytes", [{"logical_key": "task:parent:decision", "layer": "decision",
                            "canonical_scope_json": _canonical_scope_json(
                                MemoryScope(project="fixture", task_id="parent"))}], ["parent"])
    old["state"] = "delivered"
    queue.patch_context("retry-delivery", {"memory_delivery": old})
    queue.record_dispatch("retry-delivery", channel="api")
    assert "memory_delivery" not in queue.get_task_context("retry-delivery")
    credit_result(queue, "retry-delivery", "old")
    with queue._connect() as db:
        assert db.execute("SELECT required_context_recalled FROM task_attribution "
                          "WHERE task_id='retry-delivery'").fetchone()[0] is None


def test_t38_indexed_and_fallback_are_family_bound(tmp_path):
    from agent_crew.memory_runtime import build_family_index
    store = SQLiteMemoryStorage(str(tmp_path/"memory.db"))
    store.put(MemoryRecord("procedural", "standing:x@vX", {"text": "neighbor"}, SCOPE))
    for indexed in (False, True):
        if indexed:
            with sqlite3.connect(store.path) as db:
                build_family_index(db)
        assert store.retrieve(SCOPE, exact_key="standing:x") == []
        with sqlite3.connect(store.path) as db:
            assert store._family_rows(db, "standing:x", layer="procedural") == []

@pytest.mark.parametrize("scope,expected", [
    (MemoryScope(project="fixture", task_id="parent"), 1),
    (MemoryScope(project="fixture", task_id="other"), 0),
    (MemoryScope(project="fixture", task_id="parent", fleet="fleet"), 0),
    (MemoryScope(project="fixture"), 0),
])
def test_predecessor_scope_through_delivery_credit(tmp_path, tmp_db, scope, expected):
    store = SQLiteMemoryStorage(str(tmp_path / "scoped.db"))
    store.put(MemoryRecord("decision", "task:parent:decision", {"text": "decision"}, scope))
    rendered, identities = render_predecessors(
        store, "fixture", ["parent"], deadline=time.monotonic()+1)
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("scoped", "implement", "fixture"))
    queue.record_attribution("scoped")
    nonce = queue.record_dispatch("scoped", channel="api")
    payload = rendered.encode()
    observation = prove_delivery(
        pending(nonce, "argv", payload, identities, ["parent"]), 123,
        read_cmdline=lambda pid: payload + b"\0")
    queue.patch_context("scoped", {"memory_delivery": observation})
    credit_result(queue, "scoped", nonce)
    assert queue.get_attribution("scoped")["required_context_recalled"] == expected
    assert bool(identities) == bool(expected)
    assert queue.get_task_context("scoped")["memory_delivery"]["adoption"] is None

@pytest.mark.parametrize("scope", [None, MemoryScope(project="fixture", task_id="other"),
                                   MemoryScope(project="fixture", task_id="parent", fleet="fleet")])
def test_credit_rejects_invalid_scope_in_existing_receipt(tmp_db, scope):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("old-receipt", "implement", "fixture"))
    queue.record_attribution("old-receipt")
    nonce = queue.record_dispatch("old-receipt", channel="api")
    identity = {"logical_key": "task:parent:decision", "layer": "decision"}
    if scope is not None:
        identity["canonical_scope_json"] = _canonical_scope_json(scope)
    observation = prove_delivery(pending(nonce, "argv", b"bytes", [identity], ["parent"]),
                                 123, read_cmdline=lambda pid: b"bytes\0")
    queue.patch_context("old-receipt", {"memory_delivery": observation})
    credit_result(queue, "old-receipt", nonce)
    assert queue.get_attribution("old-receipt")["required_context_recalled"] == 0
