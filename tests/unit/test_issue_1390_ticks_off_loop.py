"""#1390: watchdog and anomaly ticks must not run on the event loop.

8114 (12-24): ``/health`` took 88 s with ``lock_wait_ms=0``. ``_watchdog_tick``
ran synchronously on the loop, and its ``q()`` write sat in SQLite's busy
handler while a ``/result`` transaction held the write lock, so every request
waited behind it.
"""

import json
import logging
import os
import sqlite3
import threading
import time

from fastapi.testclient import TestClient

import agent_crew.server as server_module
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


def _unstarted_claim(queue, task_id, *, age_seconds):
    queue.enqueue(TaskRequest(task_id=task_id, task_type="implement",
                              description="work", branch="main"))
    claimed_at = time.time() - age_seconds
    with sqlite3.connect(queue._db_path) as db:
        db.execute(
            "UPDATE tasks SET status='in_progress', claim_source='dispatcher', "
            "last_activity_at=?, dispatched_at=NULL, lease_owner=NULL WHERE task_id=?",
            (claimed_at, task_id))


def test_health_answers_while_watchdog_tick_waits_on_write_lock(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    queue = TaskQueue(tmp_db)
    # A row the tick must write for: an unstarted dispatcher claim to requeue.
    _unstarted_claim(queue, "unstarted", age_seconds=1000)
    app = create_app(tmp_db, pane_map={}, worktree_map={},
                     watchdog_interval=0.05, anomaly_disabled=True)
    hold_s = 3.0
    locked = threading.Event()

    def _hold_write_lock():
        conn = sqlite3.connect(tmp_db, timeout=30, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            locked.set()
            time.sleep(hold_s)
            conn.execute("COMMIT")
        finally:
            conn.close()

    with TestClient(app) as client:
        holder = threading.Thread(target=_hold_write_lock)
        holder.start()
        assert locked.wait(5)
        time.sleep(0.5)  # let at least one tick reach the blocked write
        started = time.monotonic()
        response = client.get("/health")
        elapsed = time.monotonic() - started
        holder.join()
        deadline = time.monotonic() + 15
        while (queue.get_task_status("unstarted") == "in_progress"
               and time.monotonic() < deadline):
            time.sleep(0.05)
    assert response.status_code == 200
    assert elapsed < 1.0, f"/health took {elapsed:.2f}s behind a blocked tick"
    # The tick itself still ran to completion once the lock was released.
    assert queue.get_task_status("unstarted") == "pending"


def _anomaly_app(tmp_db, tmp_path, monkeypatch, tick):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(server_module, "check_wrong_repo", tick)
    state_path = os.path.join(str(tmp_path), "state.json")
    with open(state_path, "w") as f:
        json.dump({"worktrees": {}}, f)
    return create_app(db_path=tmp_db, watchdog_disabled=True, anomaly_disabled=False,
                      anomaly_interval=0.02, state_path=state_path)


def test_slow_tick_does_not_overlap_and_warns_once(tmp_db, tmp_path, monkeypatch, caplog):
    lock = threading.Lock()
    running = {"now": 0, "max": 0, "calls": 0}
    release = threading.Event()

    def slow_tick(**_kw):
        with lock:
            running["now"] += 1
            running["calls"] += 1
            running["max"] = max(running["max"], running["now"])
        release.wait(5)
        with lock:
            running["now"] -= 1
        return {"anomalies": 0}

    app = _anomaly_app(tmp_db, tmp_path, monkeypatch, slow_tick)
    with caplog.at_level(logging.WARNING, logger="agent_crew.server"):
        with TestClient(app):
            time.sleep(0.4)  # ~20 intervals while one tick is stuck
            release.set()
            time.sleep(0.2)
    assert running["max"] == 1
    skips = [r for r in caplog.records if "anomaly tick still running" in r.getMessage()]
    # Exactly one warning for the stuck tick; later ticks may be fast enough
    # (release is set) that no further skip is ever logged.
    assert len(skips) == 1
    assert running["calls"] >= 2


def test_tick_that_raises_is_logged_and_loop_continues(tmp_db, tmp_path, monkeypatch, caplog):
    calls = []

    def boom(**_kw):
        calls.append(1)
        raise RuntimeError("tick failed")

    app = _anomaly_app(tmp_db, tmp_path, monkeypatch, boom)
    with caplog.at_level(logging.ERROR, logger="agent_crew.server"):
        with TestClient(app):
            time.sleep(0.3)
    assert len(calls) >= 2
    assert any("anomaly tick raised" in r.getMessage() for r in caplog.records)


def test_shutdown_cancels_tick_in_flight(tmp_db, tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def stuck_tick(**_kw):
        entered.set()
        release.wait(10)
        return {"anomalies": 0}

    app = _anomaly_app(tmp_db, tmp_path, monkeypatch, stuck_tick)
    try:
        client = TestClient(app)
        client.__enter__()
        assert entered.wait(5)
        started = time.monotonic()
        client.__exit__(None, None, None)
        shutdown_s = time.monotonic() - started
    finally:
        release.set()
    assert shutdown_s < 2.0, f"shutdown waited {shutdown_s:.2f}s on the tick thread"


def test_health_answers_while_dispatcher_tick_waits_on_write_lock(tmp_db, tmp_path, monkeypatch):
    """Review r0: the dispatcher tick's claim (BEGIN IMMEDIATE) ran on the loop."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.05")
    TaskQueue(tmp_db)
    worktree = tmp_path / "worker"
    worktree.mkdir()
    app = create_app(tmp_db, pane_map={}, worktree_map={"implementer": str(worktree)},
                     watchdog_disabled=True, anomaly_disabled=True)
    hold_s = 3.0
    locked = threading.Event()

    def _hold_write_lock():
        conn = sqlite3.connect(tmp_db, timeout=30, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            locked.set()
            time.sleep(hold_s)
            conn.execute("COMMIT")
        finally:
            conn.close()

    with TestClient(app) as client:
        holder = threading.Thread(target=_hold_write_lock)
        holder.start()
        assert locked.wait(5)
        time.sleep(0.5)  # let a dispatcher tick reach the blocked claim
        started = time.monotonic()
        response = client.get("/health")
        elapsed = time.monotonic() - started
        holder.join()
    assert response.status_code == 200
    assert elapsed < 1.0, f"/health took {elapsed:.2f}s behind a blocked dispatcher tick"


def test_dispatcher_claims_never_run_on_the_event_loop(tmp_db, tmp_path, monkeypatch):
    """Review r0: the timing test above can pass while a claim still runs on
    the loop (an earlier sweep may soak up the whole lock window). Pin it
    structurally: no claim or deferral write executes with a running loop."""
    import asyncio

    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    on_loop: list[str] = []
    calls: list[str] = []

    def _watch(name):
        original = getattr(TaskQueue, name)

        def wrapped(self, *args, **kwargs):
            calls.append(name)
            try:
                asyncio.get_running_loop()
                on_loop.append(name)
            except RuntimeError:
                pass
            return original(self, *args, **kwargs)

        monkeypatch.setattr(TaskQueue, name, wrapped)

    for name in ("dequeue", "dequeue_discuss_for_agent", "list_tasks"):
        _watch(name)
    TaskQueue(tmp_db)
    worktree = tmp_path / "worker"
    worktree.mkdir()
    app = create_app(tmp_db, pane_map={}, worktree_map={"implementer": str(worktree)},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        deadline = time.monotonic() + 3
        while ("dequeue" not in calls or "dequeue_discuss_for_agent" not in calls) \
                and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.1)
    assert "dequeue" in calls and "dequeue_discuss_for_agent" in calls
    assert on_loop == [], f"ran on the event loop: {sorted(set(on_loop))}"
