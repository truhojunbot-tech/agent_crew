"""#1404: invalidated admission reads and result provider calls stay outside writes."""
import re
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew.cea import callsites
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import finish, q, task  # noqa: F401
from tests.unit.test_issue_1194_lock_hold_r2 import events, trace  # noqa: F401
from tests.unit.test_sev0_cea_s4b_result_requires_start import _dispatched, _result


def test_refusal_after_three_invalidations_has_subsecond_write_hold(q, monkeypatch, caplog):
    q.enqueue(task("root"))
    finish(q, "root")
    monkeypatch.setenv("AGENT_CREW_SLOW_REQUEST_MS", "1")
    app = create_app(q.db_path, project="agent_crew", watchdog_disabled=True,
                     anomaly_disabled=True)
    precheck = TaskQueue._admission_precheck
    refresh = gate.refresh_project_rows
    races = []
    scans = []

    def race(self, conn, request, *args, **kwargs):
        snapshot = precheck(self, conn, request, *args, **kwargs)
        if len(races) < 3:
            with sqlite3.connect(q.db_path, timeout=0) as other:
                # The last commit turns an admission into a 409.
                other.execute("UPDATE tasks SET status=? WHERE task_id='root'",
                              ("pending" if len(races) == 2 else "completed",))
            races.append(1)
        return snapshot

    def slow_refresh(conn, *args, **kwargs):
        scans.append(conn.in_transaction)
        if len(scans) == 4:
            time.sleep(1.05)
        return refresh(conn, *args, **kwargs)

    monkeypatch.setattr(TaskQueue, "_admission_precheck", race)
    monkeypatch.setattr(gate, "refresh_project_rows", slow_refresh)
    with TestClient(app) as client:
        response = client.post("/tasks", json=task("late").__dict__,
                               headers={"X-Agent-Crew-Project": "agent_crew"})
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["error"] == "LINEAGE_SIBLING_ACTIVE"
    assert q.get_task("late") is None
    assert events(q, "late") == ["lineage_sibling_refused"]
    log, = [r.message for r in caplog.records
            if "slow request method=POST path=/tasks status=409" in r.message]
    assert float(re.search(r"lock_hold_ms=([\d.]+)", log)[1]) < 1000, log
    assert len(races) == 3 and scans == [False] * 4


def test_unrelated_writes_reuse_only_project_rows(q, monkeypatch):
    q.enqueue(task("root"))
    refresh = gate.refresh_project_rows
    sibling = gate.active_implement_sibling
    scans = []
    decisions = []

    def scan(conn, *args, **kwargs):
        scans.append(conn.in_transaction)
        return refresh(conn, *args, **kwargs)

    def racing(conn, **kwargs):
        survivor = sibling(conn, **kwargs)
        decisions.append(survivor)
        if len(decisions) <= 3:
            with sqlite3.connect(q.db_path, timeout=0) as other:
                other.execute("INSERT INTO task_exec_events (task_id,event,at,fields) "
                              "VALUES ('other','probe',0,'{}')")
        return survivor

    monkeypatch.setattr(gate, "refresh_project_rows", scan)
    monkeypatch.setattr(gate, "active_implement_sibling", racing)
    with pytest.raises(gate.LineageSiblingActiveError):
        q.enqueue(task("sibling"))
    assert scans == [False]
    assert decisions == ["root"] * 4
    assert events(q, "sibling") == ["lineage_sibling_refused"]


def test_invalidation_on_every_attempt_never_commits_stale_evidence(q, monkeypatch):
    q.enqueue(task("root"))
    read = q._read_admission_snapshot

    def racing(conn, *args, **kwargs):
        snapshot = read(conn, *args, **kwargs)
        with sqlite3.connect(q.db_path, timeout=0) as other:
            other.execute("UPDATE tasks SET status=CASE status WHEN 'pending' "
                          "THEN 'completed' ELSE 'pending' END WHERE task_id='root'")
        return snapshot

    monkeypatch.setattr(q, "_read_admission_snapshot", racing)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        q.enqueue(task("sibling"))
    assert q.get_task("sibling") is None
    assert events(q, "sibling") == []


def test_result_provider_read_rechecks_receipt_and_nonce(tmp_path, monkeypatch, trace):
    q, nonce = _dispatched(str(tmp_path / "tasks.db"), mode="test")
    current_inputs = callsites.current_inputs
    reads = []

    def start_during_read(engine, receipt, **kwargs):
        current = current_inputs(engine, receipt, **kwargs)
        if receipt["task_id"] == "t-start" and not reads:
            reads.append((receipt["state"], trace.write_open()))
            if not reads[0][1]:
                assert q.start_execution("t-start", nonce, presenter="claude")["go"]
        elif receipt["state"] == "RUNNING":
            reads.append((receipt["state"], trace.write_open()))
        return current

    monkeypatch.setattr(callsites, "current_inputs", start_during_read)
    q.submit_result("t-start", _result(), nonce=nonce, presenter="claude")
    assert reads == [("CLAIMED", False), ("RUNNING", False)]
    assert q.get_task("t-start").status == "completed"
