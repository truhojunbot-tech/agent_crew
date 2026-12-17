"""#1277: auto-merge survives SQLite lock contention.

Live case PR #1275 (12-16): the script test PASSED and ChatGPT approved, then
``_auto_merge_pr`` raised ``database is locked`` from
``external_op_reset_failed_head``. The test row stayed ``completed``, no
``crew/independent-review`` status was published, there was no record and no
notice, and the PR sat ~7h. Invariant here: a PASS + approve ends in a published
status, or in a durable ``merge_test_gate`` error plus one coordinator notice.

The two contention sources on 8105 are checked by counting write transactions:
an idle ``reroute_stale_provider_bindings`` and the tokenomics shadow sweep.
"""

import json
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance

HEAD = "a" * 40
LOCKED = "database is locked"


def _locked(*a, **k):
    raise sqlite3.OperationalError(LOCKED)


def _lock_n_times(monkeypatch, name, times):
    """Make ``TaskQueue.<name>`` raise a lock error for its first ``times`` calls."""
    real = getattr(TaskQueue, name)
    calls = {"n": 0}

    def wrapper(self, *a, **k):
        calls["n"] += 1
        if calls["n"] <= times:
            raise sqlite3.OperationalError(LOCKED)
        return real(self, *a, **k)

    monkeypatch.setattr(TaskQueue, name, wrapper)
    return calls


def _harness(tmp_path, monkeypatch):
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: (HEAD, "chatgpt", "review-1277", "ok"))
    published = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **k: published.append(a) or True)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("green", ""))
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())
    merged = threading.Event()
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: merged.set() or True)
    notices = []
    monkeypatch.setattr("agent_crew.server.coordinator_notice_once",
                        lambda q, task_id, kind, detail="", *a, **k:
                        notices.append((task_id, kind, detail)))
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest("impl-1277", "implement", "work", branch="agent/1277"))
    queue.submit_result("impl-1277", TaskResult("impl-1277", "completed", "done"))
    queue.enqueue(TaskRequest("review-1277", "review", "review", branch="agent/1277",
                              context={"prev_task_id": "impl-1277", "pr_number": 1277,
                                       "reviewed_sha": HEAD}))
    queue.submit_result("review-1277", TaskResult("review-1277", "completed", "approved",
                                                   verdict="approve", pr_number=1277))
    queue.enqueue(TaskRequest("test-1277", "test", "test", branch="agent/1277",
                              context={"prev_task_id": "review-1277", "pr_number": 1277,
                                       "reviewed_sha": HEAD, "repo": "owner/repo"}))
    app = create_app(db, pane_map={}, project="agent_crew", push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)

    def post():
        with TestClient(app) as client:
            record_dispatch_provenance(queue, "test-1277")
            return client.post("/tasks/test-1277/result", json={
                "task_id": "test-1277", "status": "completed", "summary": "passed",
                "pr_number": 1277,
                "error_info": {"script_test": {"outcome": "PASSED", "head_sha": HEAD}}})

    return queue, post, published, merged, notices


def _gate(queue):
    return queue.get_task_context("impl-1277").get("merge_test_gate")


def test_transient_lock_at_reset_failed_head_is_retried_and_publishes(tmp_path, monkeypatch):
    """(a) the exact 12-16 site, one lock: retry, publish, merge."""
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    calls = _lock_n_times(monkeypatch, "external_op_reset_failed_head", 1)
    assert post().status_code == 200
    assert calls["n"] == 2
    assert published and merged.is_set()
    assert queue.external_op_get("merge:pr:1277")["state"] == "done"
    assert _gate(queue) is None
    assert not [n for n in notices if n[1] == "merge_bookkeeping_failed"]


def test_persistent_lock_at_reset_failed_head_leaves_record_and_one_notice(
        tmp_path, monkeypatch):
    """(a)+(b): retries exhausted — never a silent completed row."""
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    monkeypatch.setattr(TaskQueue, "external_op_reset_failed_head", _locked)
    assert post().status_code == 200
    assert not published and not merged.is_set()
    impl = queue.get_task("impl-1277")
    assert impl.status == "needs_human"
    gate = _gate(queue)
    assert LOCKED in gate["error"]
    assert gate["stage"] == "external_op_reset_failed_head"
    assert gate["pr_number"] == 1277 and gate["head_sha"] == HEAD
    assert gate["test_task_id"] == "test-1277"
    crash = [n for n in notices if n[1] == "merge_bookkeeping_failed"]
    assert len(crash) == 1 and crash[0][0] == "impl-1277"
    assert "pr_number=1277" in crash[0][2] and "recorded=True" in crash[0][2]
    op = queue.external_op_get("merge:pr:1277")
    assert op["state"] == "failed" and op["attempt"] == 1
    assert op["last_error"].startswith(f"head={HEAD} auto_merge_crashed")
    # The owed merge is retained so the replay sweep re-drives the publish.
    assert queue.get_task_context("test-1277")["suppressed_merge"]["head_sha"] == HEAD
    assert gate["replay_owed"] is True


def _reserve_error(self, op_key, pr_number=None):
    return {"admitted": False, "state": "error", "reserved": False}


# CLASS SWEEP: every queue call in the auto-merge path, persistently locked.
@pytest.mark.parametrize("name, fault", [
    ("external_op_reserve", _reserve_error),
    ("external_op_reset_failed_head", _locked),
    ("external_op_mark", _locked),
    ("get_eligible_task", _locked),
])
def test_no_pass_and_approve_ends_silently(tmp_path, monkeypatch, name, fault):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    monkeypatch.setattr(TaskQueue, name, fault)
    assert post().status_code == 200
    if not published:
        gate = _gate(queue)
        assert gate is not None and gate["error"]
        assert queue.get_task("impl-1277").status == "needs_human"
        assert len([n for n in notices if n[1] == "merge_bookkeeping_failed"]) == 1
    elif not merged.is_set() or name == "external_op_mark":
        # Published, but the receipt write after it failed: still recorded.
        assert _gate(queue) is not None
        assert len([n for n in notices if n[1] == "merge_bookkeeping_failed"]) == 1


def test_transient_lock_on_every_bookkeeping_write_is_absorbed(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    for name in ("external_op_reset_failed_head", "external_op_mark", "get_eligible_task"):
        _lock_n_times(monkeypatch, name, 1)
    assert post().status_code == 200
    assert published and merged.is_set()
    assert queue.external_op_get("merge:pr:1277")["state"] == "done"
    assert _gate(queue) is None


def test_reserve_error_state_is_retried(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    real = TaskQueue.external_op_reserve
    calls = {"n": 0}

    def flaky(self, op_key, pr_number=None):
        calls["n"] += 1
        return _reserve_error(self, op_key) if calls["n"] == 1 else real(self, op_key, pr_number)

    monkeypatch.setattr(TaskQueue, "external_op_reserve", flaky)
    assert post().status_code == 200
    assert published and merged.is_set()


# ── contention sources ──────────────────────────────────────────────────

def _count_write_txns(monkeypatch, queue):
    """Count BEGIN IMMEDIATE statements issued through ``queue._connect``."""
    seen = []
    real = queue._connect

    def connect():
        conn = real()
        conn.set_trace_callback(
            lambda sql: seen.append(sql) if sql.strip().upper().startswith("BEGIN IMMEDIATE")
            else None)
        return conn

    monkeypatch.setattr(queue, "_connect", connect)
    return seen


def test_idle_reroute_takes_no_write_lock(tmp_path, monkeypatch):
    """(c) 100 idle dispatcher ticks: 0 write transactions (was 100)."""
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("impl-idle", "implement", "work", branch="agent/idle"))
    seen = _count_write_txns(monkeypatch, queue)
    for _ in range(100):
        assert queue.reroute_stale_provider_bindings("codex", ("implement",)) == []
    assert len(seen) == 0


def test_idle_reroute_does_not_wait_on_a_writer(tmp_path):
    """Another connection holding RESERVED no longer stalls an idle tick 10 s."""
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        assert queue.reroute_stale_provider_bindings("codex", ("implement",)) == []
        assert time.monotonic() - started < 2.0
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_reroute_still_moves_a_stale_binding(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("review-stale", "review", "review", branch="agent/s",
                              context={"agent_override": "codex"}))
    assert queue.reroute_stale_provider_bindings("codex", ("implement",)) == ["review-stale"]
    ctx = queue.get_task_context("review-stale")
    assert "agent_override" not in ctx and ctx["rerouted_from_provider"] == "codex"
    assert queue.reroute_stale_provider_bindings("codex", ("implement",)) == []


def test_shadow_sweep_is_one_write_transaction(tmp_path, monkeypatch):
    """The sweep batches its rows: 1 write transaction for N receipts (was N)."""
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"contract_version": "1.0", "mode": "shadow",
                                  "produced_at": "2026-12-17T00:00:00+00:00",
                                  "decisions": []}))
    monkeypatch.setenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", str(policy))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    for i in range(5):
        queue.enqueue(TaskRequest(f"test-sw{i}", "test", "run", branch=f"agent/sw{i}"))
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET created_at = created_at - 100000")
    seen = _count_write_txns(monkeypatch, queue)
    assert queue.reresolve_tokenomics_shadow_receipts() == 5
    assert len(seen) == 1
    for i in range(5):
        assert queue.get_tokenomics_shadow_receipt(f"test-sw{i}")["shadow_reason"] == \
            "UNKNOWN_NOT_IN_CONTRACT"


def test_shadow_sweep_row_failure_does_not_undo_the_batch(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"contract_version": "1.0", "mode": "shadow",
                                  "produced_at": "2026-12-17T00:00:00+00:00",
                                  "decisions": []}))
    monkeypatch.setenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", str(policy))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    for i in range(3):
        queue.enqueue(TaskRequest(f"test-bad{i}", "test", "run", branch=f"agent/b{i}"))
    with sqlite3.connect(queue._db_path) as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET created_at = created_at - 100000")
    real = TaskQueue._refresh_shadow_in_txn

    def flaky(self, conn, task_id, *a, **k):
        real(self, conn, task_id, *a, **k)
        if task_id == "test-bad1":
            raise RuntimeError("boom")

    monkeypatch.setattr(TaskQueue, "_refresh_shadow_in_txn", flaky)
    assert queue.reresolve_tokenomics_shadow_receipts() == 2
    reasons = {i: queue.get_tokenomics_shadow_receipt(f"test-bad{i}")["shadow_reason"]
               for i in range(3)}
    assert reasons[0] == reasons[2] == "UNKNOWN_NOT_IN_CONTRACT"
    assert reasons[1] != "UNKNOWN_NOT_IN_CONTRACT"
