"""#1277: auto-merge survives SQLite lock contention.

Live case PR #1275 (12-16): the script test PASSED and ChatGPT approved, then
``_auto_merge_pr`` raised ``database is locked`` from
``external_op_reset_failed_head`` (now replaced by the claim check). The test row stayed ``completed``, no
``crew/independent-review`` status was published, there was no record and no
notice, and the PR sat ~7h. Invariant here: a PASS + approve ends in a published
status, or in a durable ``merge_test_gate`` error plus one coordinator notice.

The two contention sources on 8105 are checked by counting write transactions:
an idle ``reroute_stale_provider_bindings`` and the tokenomics shadow sweep.
"""

import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester, task_state
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import MergeClaim, MergeFailure, TaskQueue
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


def _harness(tmp_path, monkeypatch, *, verdict="ALLOW", gate_calls=None):
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    # Run the real gate and receipt writers. Only its external inputs are fake.
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "test-gate")
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if cmd[:3] == ["gh", "pr", "diff"]:
            return subprocess.CompletedProcess(cmd, 0, "diff --git a/x.py b/x.py\n", "")
        if cmd[:2] == ["test-gate", "capability-conformance-check"]:
            if gate_calls is not None:
                gate_calls.append(verdict)
            Path(cmd[cmd.index("--receipt") + 1]).write_text(json.dumps({"verdict": verdict}))
            return subprocess.CompletedProcess(cmd, 10 if verdict == "BLOCK" else 0, "", "")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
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


def test_transient_lock_at_claim_check_is_retried_and_publishes(tmp_path, monkeypatch):
    """(a) the exact 12-16 site, one lock: retry, publish, merge."""
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    calls = _lock_n_times(monkeypatch, "merge_current", 1)
    assert post().status_code == 200
    assert calls["n"] >= 2
    assert published and merged.is_set()
    assert queue.external_op_get("merge:pr:1277")["state"] == "done"
    assert _gate(queue) is None
    assert not [n for n in notices if n[1] == "merge_bookkeeping_failed"]


def test_persistent_lock_at_claim_check_leaves_record_and_one_notice(
        tmp_path, monkeypatch):
    """(a)+(b): retries exhausted — never a silent completed row."""
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    monkeypatch.setattr(TaskQueue, "merge_current", _locked)
    assert post().status_code == 200
    assert not published and not merged.is_set()
    impl = queue.get_task("impl-1277")
    assert impl.status == "needs_human"
    gate = _gate(queue)
    assert LOCKED in gate["error"]
    assert gate["stage"] == "merge_current"
    assert gate["pr_number"] == 1277 and gate["head_sha"] == HEAD
    assert gate["test_task_id"] == "test-1277"
    crash = [n for n in notices if n[1] == "merge_bookkeeping_failed"]
    assert len(crash) == 1 and crash[0][0] == "impl-1277"
    assert "pr_number=1277" in crash[0][2] and "recorded=True" in crash[0][2]
    op = queue.external_op_get("merge:pr:1277")
    assert op["state"] == "reserved" and op["attempt"] == 1
    assert op["last_error"].startswith(f"head={HEAD} auto_merge_crashed")
    # The owed merge is retained so the replay sweep re-drives the publish.
    assert queue.get_task_context("test-1277")["suppressed_merge"]["head_sha"] == HEAD
    assert gate["replay_owed"] is True


def _reserve_error(self, op_key, pr_number=None, **kwargs):
    return {"admitted": False, "state": "error", "reserved": False}


# CLASS SWEEP: every queue call in the auto-merge path, persistently locked.
@pytest.mark.parametrize("name, fault", [
    ("external_op_reserve", _reserve_error),
    ("merge_current", _locked),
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
    for name in ("merge_current", "external_op_mark", "get_eligible_task"):
        _lock_n_times(monkeypatch, name, 1)
    assert post().status_code == 200
    assert published and merged.is_set()
    assert queue.external_op_get("merge:pr:1277")["state"] == "done"
    assert _gate(queue) is None


def test_locked_reserve_error_state_is_retried(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    real = TaskQueue.external_op_reserve
    calls = {"n": 0}

    def flaky(self, op_key, pr_number=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {**_reserve_error(self, op_key), "locked": True}
        return real(self, op_key, pr_number, **kwargs)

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


def _restart(queue, sweeps=0):
    app = create_app(queue._db_path, pane_map={}, project="agent_crew",
                     push_fn=lambda *a, **k: None, watchdog_disabled=True,
                     anomaly_disabled=True)
    with TestClient(app) as client:  # startup runs the first sweep
        for _ in range(sweeps):
            assert client.post("/admin/replay-suppressed").status_code == 200


def _short_timeout(monkeypatch):
    connect = TaskQueue._connect

    def fast(self):
        conn = connect(self)
        conn.execute("PRAGMA busy_timeout=1")
        return conn

    monkeypatch.setattr(TaskQueue, "_connect", fast)


def _failures(notices):
    return [n for n in notices if n[1] == "merge_bookkeeping_failed"]


def _lock_gate_write(queue, monkeypatch, method, attempts, post):
    """Hold a real second writer until the last busy write, then allow settlement."""
    _short_timeout(monkeypatch)
    holder = sqlite3.connect(queue._db_path, check_same_thread=False)
    write = getattr(TaskQueue, method)
    failures = []

    def contend(self, task_id, *args):
        if task_id != "impl-1277" or "conformance_gate" not in args[-1]:
            return write(self, task_id, *args)
        if not failures:
            holder.execute("BEGIN IMMEDIATE")
        try:
            return write(self, task_id, *args)
        except sqlite3.OperationalError as exc:
            failures.append(str(exc))
            if len(failures) == attempts:
                holder.rollback()
            raise

    try:
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, method, contend)
            assert post().status_code == 200
    finally:
        holder.close()
    assert failures == [LOCKED] * attempts


@pytest.mark.parametrize("verdict,method", [("ALLOW", "patch_context"), ("BLOCK", "mark_needs_human")])
def test_conformance_write_exhaustion_replays_after_restart(tmp_path, monkeypatch, verdict, method):
    calls = []
    queue, post, published, merged, notices = _harness(
        tmp_path, monkeypatch, verdict=verdict, gate_calls=calls)
    _lock_gate_write(queue, monkeypatch, method, 3, post)
    assert not published and not merged.is_set()
    assert "conformance_gate" not in queue.get_task_context("impl-1277")
    assert queue.outbox_get("test-1277")["state"] == "pending"
    assert queue.get_task_context("test-1277")["suppressed_merge"]["head_sha"] == HEAD
    gate = _gate(queue)
    assert gate["replay_owed"] and gate["stage"] == "conformance_gate"
    assert "OperationalError: database is locked" in gate["error"]
    assert gate["error"] in queue.external_op_get("merge:pr:1277")["last_error"]
    assert len(_failures(notices)) == 1
    assert ("impl-1277", "merge_bookkeeping_failed") in queue.retryable_coordinator_notices()

    _restart(queue, sweeps=3)
    assert calls == [verdict, verdict]
    assert len(_failures(notices)) == 1
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert "suppressed_merge" not in queue.get_task_context("test-1277")
    assert not _gate(queue)["replay_owed"]
    impl = queue.get_task("impl-1277")
    assert impl.context["conformance_gate"]["verdict"] == verdict
    if verdict == "ALLOW":
        assert len(published) == 1 and merged.is_set()
        assert impl.status == "completed" and impl.summary == "done"
    else:
        assert not published and not merged.is_set()
        assert impl.status == "needs_human" and "conformance gate BLOCK" in impl.summary


def test_one_busy_conformance_write_publishes_once(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    _lock_gate_write(queue, monkeypatch, "patch_context", 1, post)
    assert len(published) == 1 and merged.is_set()
    assert queue.get_task_context("impl-1277")["conformance_gate"]["merge_allowed"]
    assert not _failures(notices)


def test_recorded_conformance_block_parks_without_replay(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch, verdict="BLOCK")
    assert post().status_code == 200
    assert queue.get_task_status("impl-1277") == "needs_human"
    assert queue.get_task_context("impl-1277")["conformance_gate"]["verdict"] == "BLOCK"
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert not published and not merged.is_set() and not _failures(notices)


def test_writer_blocks_even_recovery_then_restart(tmp_path, monkeypatch):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    _short_timeout(monkeypatch)
    holder = sqlite3.connect(queue._db_path, check_same_thread=False)
    reserve = TaskQueue.external_op_reserve
    observed = []

    def lock_after_reserve(self, *args, **kwargs):
        res = reserve(self, *args, **kwargs)
        holder.execute("BEGIN IMMEDIATE")
        observed.append(queue.outbox_get("test-1277")["state"])
        return res

    try:
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "external_op_reserve", lock_after_reserve)
            assert post().status_code == 200
            assert not published and not merged.is_set()
    finally:
        holder.close()
    with sqlite3.connect(queue._db_path) as db:
        db.execute("UPDATE cascade_outbox SET lease_expires_at=0 WHERE parent_task_id='test-1277'")
    _restart(queue, sweeps=2)
    assert observed == ["replaying"]
    assert len(published) == 1 and merged.is_set()
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert not _failures(notices)


def test_busy_begin_in_defer_retries(tmp_path, monkeypatch):
    from agent_crew.queue import retry_on_sqlite_lock
    queue, post, *_ = _harness(tmp_path, monkeypatch)
    assert post().status_code == 200
    _short_timeout(monkeypatch)
    holder = sqlite3.connect(queue._db_path)
    holder.execute("BEGIN IMMEDIATE")
    calls = []

    def defer():
        calls.append(1)
        try:
            return queue.defer_test_merge("test-1277", {"pr_number": 1277})
        finally:
            holder.rollback()

    try:
        assert retry_on_sqlite_lock(defer)
        assert len(calls) == 2
    finally:
        holder.close()


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize("fault", [_locked, lambda *a, **k: False])
def test_failed_defer_is_recorded(tmp_path, monkeypatch, stop, fault):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    reads = []
    if stop:
        monkeypatch.setattr(TaskQueue, "external_op_reserve",
                            lambda *a, **k: {"admitted": False, "state": "stop_blocked"})
        monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: reads.append(1) or HEAD)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "unknown")
    monkeypatch.setattr(TaskQueue, "defer_test_merge", fault)
    assert post().status_code == 200
    assert not published and not merged.is_set()
    if not stop:
        # Unknown PR state now requeues atomically with the merge transition.
        assert queue.outbox_get("test-1277")["state"] == "pending"
        assert queue.external_op_get("merge:pr:1277")["state"] == "reserved"
        assert not notices
        return
    assert _gate(queue) and _gate(queue)["error"]
    assert len(_failures(notices)) == 1
    assert not reads
    assert _gate(queue)["replay_owed"] == (queue.outbox_get("test-1277")["state"] == "pending")


@pytest.mark.parametrize("step", ["publish_independent_review_status",
                                  "independent_review_succeeded"])
def test_publication_failure_has_durable_notice(tmp_path, monkeypatch, step):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    monkeypatch.setattr(github, step, lambda *a, **k: False)
    assert post().status_code == 200
    assert not merged.is_set()
    assert _gate(queue) and _gate(queue)["stage"] == step
    assert not _gate(queue)["replay_owed"]
    assert len(_failures(notices)) == 1
    # Delivery was stubbed out. The next watchdog must still find the obligation.
    assert ("impl-1277", "merge_bookkeeping_failed") in queue.retryable_coordinator_notices()


@pytest.mark.parametrize("prior", [None, "done", "CI red: unit", "capped"])
def test_unadmitted_failure_preserves_receipt(tmp_path, monkeypatch, prior):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    key = "merge:pr:1277"
    if prior:
        queue.external_op_reserve(key, 1277)
        for _ in range(3 if prior == "capped" else 1):
            queue.external_op_mark(key, "done" if prior == "done" else "failed",
                                   last_error=f"head={HEAD} {prior}", inc_attempt=True)
    before = queue.external_op_get(key)
    monkeypatch.setattr(TaskQueue, "external_op_reserve", _reserve_error)
    assert post().status_code == 200
    assert queue.external_op_get(key) == before
    assert not _gate(queue)["replay_owed"]  # no evidence of SQLITE_BUSY
    assert _gate(queue)["head_sha"] == HEAD
    assert not published and not merged.is_set()


@pytest.mark.parametrize("step", ["merge_current", "external_op_reserve"])
def test_repeated_failure_is_bounded_even_before_receipt(tmp_path, monkeypatch, step):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    calls = _lock_n_times(monkeypatch, step, 100)
    assert post().status_code == 200
    _restart(queue, sweeps=4)
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert calls["n"] == 3 * 3
    assert not _gate(queue)["replay_owed"]
    assert len(_failures(notices)) == 1
    op = queue.external_op_get("merge:pr:1277")
    if step == "external_op_reserve":
        assert op is None
    else:
        assert op["attempt"] == 3
    assert not published and not merged.is_set()


@pytest.mark.parametrize("recovering", [False, True])
def test_refused_gate_transition_rolls_back_merge_settlement(tmp_path, monkeypatch, recovering):
    queue, *_ = _harness(tmp_path, monkeypatch)
    queue.submit_result("test-1277", TaskResult("test-1277", "completed", "passed"),
                        merge_owner="live")
    failure = {"stage": "reserve", "error": LOCKED}
    pid = queue.get_test_pass("test-1277")["pass_id"]
    if recovering:
        queue.finish_test_merge("test-1277", "live", outcome="failed", cap=3,
                                failure=failure, disposition=MergeFailure.RETRYABLE, implement_id="impl-1277",
                                claim=MergeClaim("test-1277", pid, "live", "live"))
        assert queue.outbox_claim("test-1277", "replay")
    lease = queue.outbox_get("test-1277")
    gate = _gate(queue)
    monkeypatch.setattr(task_state, "transition", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="merge gate transition refused"):
        queue.finish_test_merge("test-1277", lease["lease_owner"], cap=3,
                                claim=MergeClaim("test-1277", pid, lease["lease_owner"], lease["attempt_id"]),
                                outcome="merged" if recovering else "failed",
                                failure=None if recovering else failure, implement_id="impl-1277")
    assert queue.outbox_get("test-1277") == lease
    assert _gate(queue) == gate
    assert queue.get_task("impl-1277").status == ("needs_human" if recovering else "completed")


@pytest.mark.parametrize("state", ["merged", "open", "closed", "manual"])
def test_recovery_closes_only_its_own_hold(tmp_path, monkeypatch, state):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "merge_current", _locked)
        assert post().status_code == 200
    assert _gate(queue)["replay_owed"]
    if state == "manual":
        queue.mark_needs_human("impl-1277", "separate hold", {"manual": True})
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "merged" if state == "manual" else state)
    _restart(queue, sweeps=1)
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert _gate(queue)["error"] and not _gate(queue)["replay_owed"]
    assert "suppressed_merge" not in queue.get_task_context("test-1277")
    impl = queue.get_task("impl-1277")
    if state == "manual":
        assert impl.status == "needs_human" and impl.summary == "separate hold"
    else:
        assert impl.status == "completed" and impl.summary == "done"
    assert len(_failures(notices)) == 1


@pytest.mark.parametrize("start,end", [("claude", "gemini"), ("gemini", "claude")])
def test_reroute_rechecks_implementer_under_write_lock(tmp_path, monkeypatch, start, end):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("review-race", "review", "work", branch="agent/race",
                              context={"agent_override": "codex", "implementer_agent": start}))
    connect = queue._connect

    def before_begin(sql):
        if sql == "BEGIN IMMEDIATE":
            with sqlite3.connect(queue._db_path) as db:
                db.execute("UPDATE tasks SET context=json_set(context, '$.implementer_agent', ?)",
                           (end,))

    def traced():
        conn = connect()
        conn.set_trace_callback(before_begin)
        return conn

    monkeypatch.setattr(queue, "_connect", traced)
    moved = queue.reroute_stale_provider_bindings("codex", ("implement",), "gemini")
    ctx = queue.get_task_context("review-race")
    assert ctx["implementer_agent"] == end
    if end == "gemini":
        assert not moved and ctx["agent_override"] == "codex" and ctx["reroute_held_reason"]
    else:
        assert moved == ["review-race"] and "reroute_held_reason" not in ctx


def test_pending_notice_survives_restart_and_is_delivered_once(tmp_path, monkeypatch):
    from agent_crew.server import coordinator_notice_once as deliver

    queue, post, _, _, notices = _harness(tmp_path, monkeypatch)
    monkeypatch.setattr(github, "publish_independent_review_status", lambda *a, **k: False)
    assert post().status_code == 200
    assert len(notices) == 1
    key = ("impl-1277", "merge_bookkeeping_failed")
    reopened = TaskQueue(queue._db_path)
    assert key in reopened.retryable_coordinator_notices()
    delivered = []
    for _ in range(2):
        deliver(reopened, *key, "delivery retry", lambda msg: delivered.append(msg) or True)
    assert len(delivered) == 1 and "stage=publish_independent_review_status" in delivered[0]
    assert key not in reopened.retryable_coordinator_notices()


@pytest.mark.parametrize("prior", ["done", "CI red: unit", "capped"])
def test_reserve_lock_does_not_reopen_terminal_receipt(tmp_path, monkeypatch, prior):
    queue, post, published, merged, notices = _harness(tmp_path, monkeypatch)
    key = "merge:pr:1277"
    queue.external_op_reserve(key, 1277)
    if prior == "capped":
        for _ in range(2):
            assert queue.external_op_mark(key, "reserved", inc_attempt=True)
    assert queue.external_op_mark(key, "done" if prior == "done" else "failed",
                                  last_error=f"head={HEAD} {prior}", inc_attempt=True)
    before = queue.external_op_get(key)
    monkeypatch.setattr(TaskQueue, "external_op_reserve", _locked)
    assert post().status_code == 200
    assert queue.external_op_get(key) == before
    assert queue.outbox_get("test-1277")["state"] == "applied"
    assert not _gate(queue)["replay_owed"]
    assert not published and not merged.is_set()
