"""Shared harness for the alfred#405 O01 (work_priority resolver, S1) suites.

Real ``TaskQueue`` on a temp SQLite DB; the resolver is loaded from a fixture
*file path* through ``AGENT_CREW_PRIORITY_RESOLVER``, as in production. Rows are
written with one INSERT each so a 500-row stage is cheap to build: these are
the "direct-DB / legacy rows" the design's cases 13 and 36 describe, and every
selection below goes through the real ``dequeue``.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_crew import work_priority
from agent_crew.queue import TaskQueue

RESOLVER_FILE = (Path(__file__).resolve().parents[1] / "fixtures" / "alfred405_resolver"
                 / "priority_drift.py")
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)


class Harness:
    """#44 authority the fixture resolver reads, plus the clock it is read at."""

    def __init__(self, queue: TaskQueue):
        self.q = queue
        self.rows: dict = {}
        self.standing: dict = {}
        self.now = NOW
        self.as_of = NOW
        self.fail = False
        self.revision = "sha256:r1"
        self._t = 1_000.0
        #: seconds the #44 read takes; ``fetched_at`` is stamped *after* it, as
        #: alfred's ``collect_resolver_snapshot`` stamps ``now_utc()`` post-read.
        self.fetch_delay = 0.0
        #: seconds the clock moves on every read (a scan that takes time).
        self.tick = 0.0

    # ── #44 ─────────────────────────────────────────────────────────────
    def set(self, key: str, disposition: str = "ACTIVE", level: str = "UNKNOWN", **extra):
        self.rows[key] = {"disposition": disposition, "level": level, **extra}

    def fetch(self, _resolver):
        if self.fail:
            raise RuntimeError("gh: #44 read failed")
        self.advance(self.fetch_delay)
        return {"ssot": {"rows": dict(self.rows), "standing": dict(self.standing),
                         "as_of": self.as_of.isoformat()},
                "revision": self.revision, "as_of": self.as_of.isoformat(),
                "fetched_at": self.now}

    def clock(self) -> datetime:
        if self.tick:
            self.advance(self.tick)
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)

    # ── rows ────────────────────────────────────────────────────────────
    def add(self, task_id: str, *, task_type: str = "implement", priority: int = 3,
            issue=None, repo: str = "agent_crew", binding=None, created_at=None,
            status: str = "pending", **ctx) -> str:
        context = dict(ctx)
        if issue is not None:
            context.setdefault("repo", f"truhojunbot-tech/{repo}")
            context.setdefault("issue", issue)
        if binding is not None:
            context["work_priority"] = binding
        if created_at is None:
            self._t += 1.0
            created_at = self._t
        conn = sqlite3.connect(self.q._db_path)
        try:
            conn.execute(
                "INSERT INTO tasks (task_id, task_type, description, branch, priority, context,"
                " status, created_at, project, receipt_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', ?)",
                (task_id, task_type, f"task {task_id}", "b", priority, json.dumps(context),
                 status, created_at, f"r-{task_id}"))
            conn.commit()
        finally:
            conn.close()
        return task_id

    def row(self, task_id: str) -> dict:
        conn = sqlite3.connect(self.q._db_path)
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return dict(r) if r else {}
        finally:
            conn.close()

    def events(self, name: str | None = None, task_id: str | None = None) -> list:
        conn = sqlite3.connect(self.q._db_path)
        conn.row_factory = sqlite3.Row
        try:
            sql, args = "SELECT task_id, event, fields FROM task_exec_events WHERE 1=1", []
            if name:
                sql += " AND event = ?"
                args.append(name)
            if task_id:
                sql += " AND task_id = ?"
                args.append(task_id)
            return [{"task_id": r["task_id"], "event": r["event"],
                     **json.loads(r["fields"] or "{}")}
                    for r in conn.execute(sql + " ORDER BY event_id", args)]
        finally:
            conn.close()

    def snapshot_columns(self) -> list:
        """Every column except ``priority``/``status``/claim bookkeeping."""
        conn = sqlite3.connect(self.q._db_path)
        try:
            return conn.execute(
                "SELECT task_id, task_type, branch, context, created_at, project "
                "FROM tasks ORDER BY task_id").fetchall()
        finally:
            conn.close()


def binding(level: str, *, inherited_from=None, resolved_at=None) -> dict:
    return {"level": level, "reason": "OK" if level.startswith("P") else f"PRIORITY_{level}",
            "revision": "sha256:r0", "row_sha256": "x", "source": "row",
            "resolved_at": resolved_at, "inherited_from": inherited_from}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("AGENT_CREW_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(work_priority.RESOLVER_PATH_ENV, str(RESOLVER_FILE))
    monkeypatch.delenv(work_priority.MODE_ENV, raising=False)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    h = Harness(queue)
    work_priority.SNAPSHOTS.reset(fetch=h.fetch, clock=h.clock)
    yield h
    work_priority.SNAPSHOTS.reset()


def set_mode(monkeypatch, mode: str) -> None:
    monkeypatch.setenv(work_priority.MODE_ENV, mode)
