"""The cascade's refusal write is durable or held, never neither (#1363).

Ruling c7988025405: no out-of-band re-derivation. The cascade's own refusal
write waits out lock holds of the observed size; if it still cannot commit,
the row gets a typed retryable HOLD REFUSAL_WRITE_UNCONFIRMED for the human
gate. A hold is never cap proof. The one refusal lost before the fix gets a
single audited human-gate record, for that named row only.
"""
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_crew import pipeline
from agent_crew.lineage_human_gate import durable_cap_refusal
from agent_crew.queue import TaskQueue, TaskRequest, TaskResult, retry_on_sqlite_lock
from tests.unit.test_issue_1081cr_lineage_admission import (
    q, denied, extra, review, task, REPO,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "lineage" / "human_gate_1363.py"
HOLD = "REFUSAL_WRITE_UNCONFIRMED"
CAP = "fix_grant_exhausted"  # what exhausted() makes the cascade refuse
BUDGET = 0.3  # stands in for REFUSAL_WRITE_LOCK_BUDGET_S, per write


@pytest.fixture
def short_locks(q, monkeypatch):
    """Real SQLite locking with test-sized waits: 20 ms busy_timeout, 0.3 s budgets."""
    connect = q._connect

    def quick():
        conn = connect()
        conn.execute("PRAGMA busy_timeout=20")
        return conn

    monkeypatch.setattr(q, "_connect", quick)
    monkeypatch.setattr(pipeline, "REFUSAL_WRITE_LOCK_BUDGET_S", BUDGET)
    return q


def hold_lock_on_refusal(q, monkeypatch, release):
    """A second writer takes the lock as the refusal write starts.

    It lets go deterministically, not on a timer: on the refusal write's
    first retry (``"retry"``), once the refusal budget is spent and the hold
    write starts (``"hold"``), or only when the test calls the returned
    function after the cascade (``"never"``).
    """
    writer = sqlite3.connect(q.db_path, isolation_level=None, check_same_thread=False)
    calls = []

    def let_go():
        if writer.in_transaction:
            writer.rollback()

    def wrap(name, releases_on):
        original = getattr(q, name)

        def contended(*args, **kwargs):
            calls.append(name)
            if name == "record_successor_refusal" and calls.count(name) == 1:
                writer.execute("BEGIN IMMEDIATE")
            elif release == releases_on(calls.count(name)):
                let_go()
            return original(*args, **kwargs)

        monkeypatch.setattr(q, name, contended)

    wrap("record_successor_refusal", lambda n: "retry" if n == 2 else None)
    wrap("record_refusal_write_hold", lambda n: "hold")
    return let_go


def cascade(q, name="review", sent=None):
    return pipeline.auto_enqueue_fix(
        q, name, repo=REPO, pr_state_fn=lambda _: "open", suppress_side_effects=True,
        coordinator_notify_fn=lambda m: (sent if sent is not None else []).append(m) or True)


def exhausted(q, **context):
    q.enqueue(task("root", fix_round_grant=1))
    review(q, "root", fix_round_grant=1, fix_round=1, **context)


def events(q, name, event):
    return [e for e in q.get_exec_state(name)["events"] if e["event"] == event]


def cap_proof(q, name):
    with sqlite3.connect(q.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return durable_cap_refusal(conn, name)


def successors(q, name):
    with sqlite3.connect(q.db_path) as conn:
        return conn.execute(
            "SELECT count(*) FROM tasks WHERE json_extract(context, '$.prev_task_id')=?",
            (name,)).fetchone()[0]


# ── (a) a second writer holds the lock through the retry budgets ─────────

@pytest.mark.parametrize("release, outcome", [
    ("retry", "refusal"),  # released inside the refusal write's budget
    ("hold", "hold"),      # held through the refusal budget, released inside the hold's
])
def test_held_lock_yields_one_refusal_or_one_hold(short_locks, monkeypatch, release, outcome):
    q = short_locks
    exhausted(q)
    let_go = hold_lock_on_refusal(q, monkeypatch, release)
    sent = []
    assert cascade(q, sent=sent) is None
    let_go()

    refusals = [e for e in events(q, "review", "successor_refused")
                if e.get("terminal_reason") == f"successor_refused: {CAP}"]
    holds = events(q, "review", "refusal_write_unconfirmed")
    assert (len(refusals), len(holds)) == ((1, 0) if outcome == "refusal" else (0, 1))
    assert successors(q, "review") == 0
    ctx = q.get_task("review").context
    if outcome == "refusal":
        assert cap_proof(q, "review") == f"successor_refused: {CAP}"
        assert ctx["cascade_outcome"] == f"successor_refused: {CAP}"
    else:
        info = q.get_task("review").error_info
        assert info["reason"] == HOLD and info["retryable"] is True
        assert info["refusal_reason"] == CAP
        assert ctx["cascade_outcome"] == f"hold:{HOLD}"
        assert cap_proof(q, "review") is None
        assert "lineage_terminal_reason" not in ctx
        assert len(sent) == 1 and HOLD in sent[0]
        # Unconfirmed is not proof: an extra round is still refused.
        denied(q, extra("extra1", fix_round_grant=1), "durable_refusal_required")


def test_hold_beyond_both_budgets_reaches_the_human_gate_directly(short_locks, monkeypatch):
    q = short_locks
    exhausted(q)
    let_go = hold_lock_on_refusal(q, monkeypatch, "never")
    sent = []
    assert cascade(q, sent=sent) is None
    let_go()
    assert events(q, "review", "successor_refused") == []
    assert events(q, "review", "refusal_write_unconfirmed") == []
    assert cap_proof(q, "review") is None and successors(q, "review") == 0
    assert len(sent) == 1 and f"kind=hold:{HOLD}" in sent[0] and "not persisted" in sent[0]


def test_hold_writer_is_idempotent_and_yields_to_a_committed_refusal(q):
    exhausted(q)
    notice = (f"hold:{HOLD}", "detail")
    assert q.record_refusal_write_hold("review", CAP, "OperationalError",
                                       notice=notice) == HOLD
    assert q.record_refusal_write_hold("review", CAP, "OperationalError",
                                       notice=notice) == HOLD
    assert len(events(q, "review", "refusal_write_unconfirmed")) == 1
    assert len(events(q, "review", "coordinator_notice_pending")) == 1

    q.enqueue(task("root2", fix_round_grant=1))
    review(q, "root2", "review2", fix_round_grant=1, fix_round=1)
    assert cascade(q, "review2") is None
    assert q.record_refusal_write_hold("review2", CAP, "OperationalError",
                                       notice=notice) == "REFUSAL_RECORDED"
    assert events(q, "review2", "refusal_write_unconfirmed") == []


def test_non_lock_write_failure_keeps_the_generic_failure(q, monkeypatch):
    exhausted(q)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(q, "record_successor_refusal", broken)
    assert cascade(q) is None
    assert q.get_task("review").error_info["reason"] == "cascade_enqueue_failed"
    assert events(q, "review", "refusal_write_unconfirmed") == []


def test_budget_retry_outlasts_attempt_count_and_still_ends():
    calls = []

    def locked():
        calls.append(time.monotonic())
        raise sqlite3.OperationalError("database is locked")

    began = time.monotonic()
    with pytest.raises(sqlite3.OperationalError):
        retry_on_sqlite_lock(locked, budget_s=0.4)
    assert len(calls) > 3 and 0.4 <= time.monotonic() - began < 1.5

    def other():
        calls.append(None)
        raise sqlite3.OperationalError("no such table")

    calls.clear()
    with pytest.raises(sqlite3.OperationalError):
        retry_on_sqlite_lock(other, budget_s=5)
    assert calls == [None]
    assert pipeline.REFUSAL_WRITE_LOCK_BUDGET_S >= 10  # the observed hold size


def test_no_rerecord_path_remains():
    import agent_crew.server as server
    assert not hasattr(pipeline, "rerecord_lost_fix_refusal")
    assert not hasattr(TaskQueue, "rerecord_lost_refusal")
    assert "rerecord" not in Path(server.__file__).read_text()


# ── (b) a non-cap stop leaves no cap proof ───────────────────────────────

def _stop(q):
    q.set_stop_epoch(True)
    with pytest.raises(Exception):
        cascade(q)
    return "owner_gate:runtime_STOP"


def _abandoned(q):
    assert cascade(q) is None
    return "integration_wait_expired"


def _pending_canary(q):
    # The cascade's own writer, with the reason its pending-canary branch passes.
    pipeline._record_successor_refused(q, "review", "canary_pending_reresolve",
                                       "canary continuation held")
    return "canary_pending_reresolve"


@pytest.mark.parametrize("stop, context", [
    (_stop, {}),
    (_abandoned, {"auto_batch_abandoned": True}),
    (_pending_canary, {}),
])
@pytest.mark.parametrize("contended", [False, True])
def test_non_cap_stop_leaves_no_cap_proof(short_locks, monkeypatch, stop, context, contended):
    q = short_locks
    q.enqueue(task("root", fix_round_grant=1))
    review(q, "root", fix_round_grant=1, **context)
    let_go = hold_lock_on_refusal(q, monkeypatch, "hold") if contended else (lambda: None)
    reason = stop(q)
    let_go()
    if contended:
        assert len(events(q, "review", "refusal_write_unconfirmed")) == 1
    else:
        assert q.get_task("review").context["lineage_terminal_reason"] == (
            f"successor_refused: {reason}")
    assert cap_proof(q, "review") is None
    assert successors(q, "review") == 0


# ── (c) the named-row human-gate record ──────────────────────────────────

LOST = "review-fix-1328-xr2-cl-r0"


def lost_row(q, task_id=LOST):
    """The row as the live lock left it: request_changes, refusal write failed."""
    q.enqueue(TaskRequest(task_id="fix-1328-xr2-cl", task_type="implement",
                          description="x", project="agent_crew", branch="agent/1328",
                          context={"repo": REPO, "issue": 1328, "pr_number": 1362}))
    q.submit_result("fix-1328-xr2-cl", TaskResult(task_id="fix-1328-xr2-cl",
                                                   status="completed", summary="s",
                                                   pr_number=1362))
    q.enqueue(TaskRequest(task_id=task_id, task_type="review", description="r",
                          project="agent_crew", branch="agent/1328",
                          context={"repo": REPO, "issue": 1328, "pr_number": 1362,
                                   "prev_task_id": "fix-1328-xr2-cl"}))
    q.submit_result(task_id, TaskResult(task_id=task_id, status="completed", summary="s",
                                        pr_number=1362, verdict="request_changes",
                                        findings=["P1 x"]))
    q.annotate_error_info(task_id, {"kind": "transient", "reason": "cascade_enqueue_failed",
                                    "cascade_step": "refusal",
                                    "cascade_error_type": "OperationalError"},
                          cascade_outcome="cascade_enqueue_failed:refusal:OperationalError")
    with sqlite3.connect(q.db_path) as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            (task_id, "coordinator_notice", time.time(), json.dumps(
                {"kind": "lineage_end:cascade_enqueue_failed:refusal:OperationalError",
                 "detail": "reason_code=cascade_enqueue_failed"})))


def run_script(db, task_id):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, str(SCRIPT), str(db), task_id],
                          capture_output=True, text=True, env=env, timeout=120)


def test_script_records_the_named_row_once(q):
    lost_row(q)
    first = run_script(q.db_path, LOST)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["refusal_state"] == "PROVEN_REFUSAL"
    refusals = events(q, LOST, "successor_refused")
    assert len(refusals) == 1
    record = refusals[0]
    assert record["terminal_reason"] == "successor_refused: fix_rounds_exhausted"
    assert record["human_gate"] is True and record["backfill"] is True
    assert record["authority"].endswith("#issuecomment-7988025405")
    assert record["evidence_refs"] == [
        "https://github.com/truhojunbot-tech/agent_crew/pull/1362#issuecomment-7895426844"]
    assert record["evidence_event_ids"] == [
        e["event_id"] for e in events(q, LOST, "coordinator_notice")]
    assert cap_proof(q, LOST) == "successor_refused: fix_rounds_exhausted"
    assert q.get_task(LOST).context["lineage_terminal_reason"] == record["terminal_reason"]

    with sqlite3.connect(q.db_path) as conn:
        snapshot = conn.execute("SELECT count(*), max(event_id) FROM task_exec_events").fetchone()
        ctx = conn.execute("SELECT context FROM tasks WHERE task_id=?", (LOST,)).fetchone()
    second = run_script(q.db_path, LOST)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["refusal_state"] == "PROVEN_REFUSAL"
    with sqlite3.connect(q.db_path) as conn:
        assert conn.execute("SELECT count(*), max(event_id) FROM task_exec_events").fetchone() == snapshot
        assert conn.execute("SELECT context FROM tasks WHERE task_id=?", (LOST,)).fetchone() == ctx


@pytest.mark.parametrize("other", ["review-fix-1328-xr1-cx-r0", "review", "x" + LOST])
def test_script_refuses_any_other_task_id(q, other):
    lost_row(q, other)
    result = run_script(q.db_path, other)
    assert result.returncode == 2
    assert events(q, other, "successor_refused") == []
    assert cap_proof(q, other) is None


def test_writer_allow_list_is_the_named_row_and_project_only(q):
    lost_row(q, "review-fix-1328-xr1-cx-r0")
    with pytest.raises(ValueError):
        q.record_successor_refusal("review-fix-1328-xr1-cx-r0", backfill=True)
    assert cap_proof(q, "review-fix-1328-xr1-cx-r0") is None


def test_writer_refuses_the_named_row_without_the_lost_write_evidence(q):
    lost_row(q)
    with sqlite3.connect(q.db_path) as conn:
        conn.execute("DELETE FROM task_exec_events WHERE task_id=? AND event='coordinator_notice'",
                     (LOST,))
    assert q.record_successor_refusal(LOST, backfill=True) == "INFRA_RETRY"
    assert cap_proof(q, LOST) is None
