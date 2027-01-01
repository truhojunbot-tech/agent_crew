"""#1381 build PR 1 of 2: split ``enqueue_with_receipt`` into prepare, ``admit_on`` and post-commit.

Covers all eight failure cases required by the build specification without
changing any behaviour on ``origin/main``:
  1. Caller transaction rollback vs commit atomicity across task, receipt, event, work intent.
  2. Duplicate review and active lineage sibling refusals on ``admit_on`` and ``enqueue_with_receipt``.
  3. ``admit_on`` isolation: no second connection, no BEGIN/COMMIT/full ROLLBACK, no subprocess/socket/network.
  4. ``sqlite3.OperationalError`` (database locked) at task INSERT, receipt transition, and refusal event.
  5. Repeatability of ``admit_on`` with the same ``PreparedAdmission`` after rollback (clean context copy).
  6. STOP set after prepare and before BEGIN blocks both ``admit_on`` and ``enqueue_with_receipt``.
  7. ``_after_admission_commit`` runs once after commit in today's order, never on refusal/rollback, and exceptions never lose the row.
  8. Row, context JSON, receipt lifecycle and events parity with ``origin/main`` for implement, review, test, discuss, parked OWNER_CONFLICT and Gemini-held rows.
"""
from __future__ import annotations

import json
import logging
import re
import socket
import sqlite3
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_crew import github, queue as queue_mod, union_tests
from agent_crew.cea import store as receipt_store
from agent_crew.cea.engine import EngineConfig
from agent_crew.cea.providers import CapabilityLookup, PolicySnapshotRef, SignatureStatus
from agent_crew.cea.receipt import (
    BudgetClass, DecisionRev, HumanGate, HumanGateState, MatchedCapability,
    ProviderBudget, RegistryRef,
)
from agent_crew.cea.runtime_state import RuntimeState, RuntimeStateSnapshot
from agent_crew.lineage_human_gate import LineageSiblingActiveError
from agent_crew.protocol import TaskRequest
from agent_crew.queue import (
    AdmissionRefusal, AdmittedTask, DuplicateReviewError, PausedError,
    PreparedAdmission, TaskAlreadyExistsError, TaskQueue, _AdmissionSnapshot,
)

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40

DECISION = DecisionRev(decision_id="T0-1234", body_hash="b" * 32)
OWNER_MATCH = MatchedCapability(
    id="shared.owner-capability", owner="other_project", repo="example/other_project",
)


class _Snapshot:
    def current(self, intent=None) -> PolicySnapshotRef:
        return PolicySnapshotRef(
            generation=7, hash="h" * 16, produced_at=None,
            decisions=(DECISION,), in_scope=(DECISION,),
            signature=SignatureStatus.VALID, available=True, tier="T0",
        )


class _Registry:
    def __init__(self, matches=()):
        self._matches = matches

    def lookup(self, intent) -> CapabilityLookup:
        return CapabilityLookup(
            registry=RegistryRef(generation="2026-09-23.1", hash="r" * 16),
            matches=self._matches, anchor_matches=(), available=True, stale=False,
        )


class _Runtime:
    def current(self):
        return RuntimeStateSnapshot(state=RuntimeState.ACTIVE, epoch=3, read_failed=False)


class _Budget:
    def budget(self, provider):
        return ProviderBudget(provider=provider, state=BudgetClass.OK, observed_at=None)


class _Gate:
    def state(self, intent, snapshot):
        return HumanGate(HumanGateState.NOT_REQUIRED)


def _wired(matches=()):
    return {
        "snapshots": _Snapshot(),
        "capabilities": _Registry(matches),
        "runtime": _Runtime(),
        "budgets": _Budget(),
        "gates": _Gate(),
    }


def _queue(tmp_path: Path, *, name: str = "tasks.db", mode: str = "test",
           wired: bool = True, matches=(), project_dir: str | None = None) -> TaskQueue:
    if project_dir:
        d = tmp_path / project_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps({"project": "agent_crew"}))
        db_path = str(d / name)
    else:
        tmp_path.mkdir(parents=True, exist_ok=True)
        db_path = str(tmp_path / name)
    return TaskQueue(
        db_path,
        cea_config=EngineConfig(mode=mode),
        cea_providers=_wired(matches) if wired else None,
    )


def _admitted_ctx(**extra) -> dict:
    ctx = {
        "authority_decision_ids": ["T0-1234"],
        "repo": "example/agent_crew",
        "issue": 1381,
        "issue_number": 1381,
        "risk_tier": 2,
    }
    ctx.update(extra)
    return ctx


def _req(task_id: str, *, task_type: str = "implement", branch: str = "agent/test-branch",
         priority: int = 2, context: dict | None = None, project: str = "agent_crew",
         pr_number: int | None = None, description: str | None = None) -> TaskRequest:
    return TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description=description or f"run {task_type} task",
        branch=branch,
        priority=priority,
        context=dict(context or {}),
        project=project,
        pr_number=pr_number,
    )


def _write_gemini_hold_signal(path: Path) -> Path:
    now_dt = datetime.now(timezone.utc)
    iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps({
        "generated_at": iso(now_dt),
        "pools": {
            "gemini": {
                "state": "AVAILABLE",
                "remaining_fraction": 0.25,
                "reset_at": iso(now_dt + timedelta(hours=3)),
            },
            "agy_buckets": {
                "state": "OK",
                "fetched_at": iso(now_dt),
                "buckets": [{
                    "family": "gemini",
                    "state": "AVAILABLE",
                    "model_ids": ["gemini-4-neon-xhigh"],
                    "display_names": ["Gemini 4 Neon (XHigh)"],
                    "remaining_fraction": 0.25,
                    "reset_at": iso(now_dt + timedelta(hours=3)),
                    "fetched_at": iso(now_dt),
                }],
            },
        },
    }))
    return path


def _prepare_and_snapshot(q: TaskQueue, req: TaskRequest, receipt: dict, *,
                          context: dict | None = None, _work_intent: dict | None = None,
                          _intent_from: str = "", conn=None) -> tuple[PreparedAdmission, _AdmissionSnapshot, dict]:
    prepared = q._prepare_admission(
        req, receipt, context=context, _work_intent=_work_intent,
        _intent_from=_intent_from, conn=conn,
    )
    pr_states: dict = {}
    own_conn = conn is None
    c = q._connect() if own_conn else conn
    try:
        snapshot = q._read_admission_snapshot(
            c, req, prepared.context,
            scope=prepared.scope or "",
            verified_owner=prepared.verified_owner,
            resolved_review_sha=prepared.resolved_review_sha,
            capacity_predecessor=prepared.capacity_predecessor,
            work_intent=prepared.work_intent,
            admitted_receipt=prepared.receipt,
            comment_records=prepared.comment_records,
            pr_states=pr_states,
            design_prs={},
            current_pr_head=prepared.resolved_implement_head,
            rebuild_facts=prepared.rebuild_facts,
        )
    finally:
        if own_conn:
            c.close()
    assert snapshot is not None
    return prepared, snapshot, pr_states


class _StrictCallerConn:
    """Connection wrapper that forbids BEGIN, COMMIT, full ROLLBACK, and close."""

    def __init__(self, inner: sqlite3.Connection):
        self._inner = inner
        self.statements: list[str] = []

    @property
    def in_transaction(self) -> bool:
        return self._inner.in_transaction

    def execute(self, sql: str, params=()):
        head = sql.strip().upper()
        self.statements.append(sql.strip())
        if head.startswith("BEGIN"):
            raise AssertionError(f"admit_on must not call BEGIN: {sql!r}")
        if head.startswith("COMMIT"):
            raise AssertionError(f"admit_on must not call COMMIT: {sql!r}")
        if head.startswith("ROLLBACK") and not head.startswith("ROLLBACK TO SAVEPOINT"):
            raise AssertionError(f"admit_on must not call full ROLLBACK: {sql!r}")
        return self._inner.execute(sql, params)

    def commit(self):
        raise AssertionError("admit_on must not call conn.commit()")

    def rollback(self):
        raise AssertionError("admit_on must not call conn.rollback()")

    def close(self):
        raise AssertionError("admit_on must not call conn.close()")

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class _FaultConn:
    """Connection wrapper that injects sqlite3.OperationalError on a matching statement."""

    def __init__(self, inner: sqlite3.Connection, predicate, *, once: bool = True):
        self._inner = inner
        self._predicate = predicate
        self._once = once
        self.tripped = 0

    @property
    def in_transaction(self) -> bool:
        return self._inner.in_transaction

    def execute(self, sql: str, params=()):
        if (not self._once or self.tripped == 0) and self._predicate(sql, params):
            self.tripped += 1
            raise sqlite3.OperationalError("database is locked")
        return self._inner.execute(sql, params)

    def commit(self):
        return self._inner.commit()

    def rollback(self):
        return self._inner.rollback()

    def close(self):
        return self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Failure Case (1): caller transaction rollback vs commit atomicity
# ---------------------------------------------------------------------------

def test_fc1_caller_txn_rollback_and_commit_atomicity(tmp_path):
    q = _queue(tmp_path)
    # Create a caller-owned table to prove both caller writes and admit_on writes
    # share the caller's single transaction boundary.
    with q._connect() as setup_conn:
        setup_conn.execute("CREATE TABLE caller_marker (id TEXT PRIMARY KEY)")
        setup_conn.commit()

    work_intent = {
        "external_operation_id": "op-fc1",
        "project": "agent_crew",
        "repo": "example/agent_crew",
        "issue": 1381,
        "coordinator_identity": "coord",
        "coordinator_session": "sess-1",
        "priority": 2,
        "risk_tier": 2,
        "execution_slo_s": 60,
    }
    # Omit risk_tier/risk_declaration so missing_risk_metadata exec event is also written.
    ctx = {
        "authority_decision_ids": ["T0-1234"],
        "repo": "example/agent_crew",
        "issue": 1381,
        "issue_number": 1381,
        "scope_anchors": ["src/agent_crew/queue.py"],
    }
    req = _req("impl-fc1", context=ctx)
    auth = q.authorize_task(req, context=ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(
        q, req, auth.receipt, context=ctx, _work_intent=work_intent,
    )

    # Phase A: caller writes its own row, calls admit_on, then rolls back.
    conn = q._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_marker (id) VALUES ('m-rollback')")
        outcome = q.admit_on(conn, prepared, snapshot, pr_states=pr_states)
        assert isinstance(outcome, AdmittedTask)
        assert outcome.task_id == "impl-fc1"
        assert conn.in_transaction is True
        conn.rollback()
    finally:
        conn.close()

    with q._connect() as check:
        assert check.execute("SELECT id FROM caller_marker").fetchall() == []
        assert check.execute("SELECT 1 FROM tasks WHERE task_id='impl-fc1'").fetchone() is None
        assert [h["state"] for h in receipt_store.receipt_history(check, auth.receipt["receipt_id"])] == ["ISSUED"]
        assert check.execute(
            "SELECT event FROM task_exec_events WHERE task_id='impl-fc1'"
        ).fetchall() == []
        assert check.execute(
            "SELECT * FROM work_intents WHERE external_operation_id='op-fc1'"
        ).fetchone() is None

    # Phase B: caller writes its own row, calls admit_on, then commits.
    conn = q._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_marker (id) VALUES ('m-commit')")
        outcome = q.admit_on(conn, prepared, snapshot, pr_states=pr_states)
        assert isinstance(outcome, AdmittedTask)
        assert conn.in_transaction is True
        conn.commit()
    finally:
        conn.close()

    with q._connect() as check:
        assert [r["id"] for r in check.execute("SELECT id FROM caller_marker").fetchall()] == ["m-commit"]
        row = check.execute("SELECT status, receipt_id FROM tasks WHERE task_id='impl-fc1'").fetchone()
        assert row is not None and row["status"] == "pending"
        assert [h["state"] for h in receipt_store.receipt_history(check, row["receipt_id"])] == [
            "ISSUED", "QUEUED",
        ]
        events = [
            r["event"]
            for r in check.execute(
                "SELECT event FROM task_exec_events WHERE task_id='impl-fc1' ORDER BY event_id"
            ).fetchall()
        ]
        assert events == ["missing_risk_metadata"]
        wi = check.execute(
            "SELECT state, task_ids FROM work_intents WHERE external_operation_id='op-fc1'"
        ).fetchone()
        assert wi is not None and wi["state"] == "BOUND"
        assert json.loads(wi["task_ids"]) == ["impl-fc1"]


# ---------------------------------------------------------------------------
# Failure Case (2): duplicate review and active lineage sibling refusals
# ---------------------------------------------------------------------------

def test_fc2_duplicate_review_refusal_on_admit_on_and_enqueue_with_receipt(tmp_path):
    # Direct admit_on path
    q1 = _queue(tmp_path, name="dup_admit.db", mode="off", wired=False)
    with q1._connect() as setup_conn:
        setup_conn.execute("CREATE TABLE caller_marker (id TEXT PRIMARY KEY)")
        setup_conn.commit()
    survivor = _req(
        "rev-existing", task_type="review", branch="main", pr_number=42,
        context={"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew", "risk_tier": 1},
    )
    q1.enqueue(survivor)

    dup_ctx = {
        "pr_number": 42,
        "reviewed_sha": SHA_A,
        "repo": "example/agent_crew",
        "prev_task_id": "impl-42",
        "issue": 42,
        "issue_number": 42,
        "fix_round": 1,
        "risk_tier": 2,
    }
    dup = _req("rev-dup", task_type="review", branch="agent/feat-42", pr_number=42, context=dup_ctx)
    auth = q1.authorize_task(dup, context=dup_ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(q1, dup, auth.receipt, context=dup_ctx)

    conn = q1._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_marker (id) VALUES ('caller-survived')")
        res = q1.admit_on(conn, prepared, snapshot, pr_states=pr_states)
        assert isinstance(res, AdmissionRefusal)
        assert res.code == DuplicateReviewError.code
        assert res.event == "duplicate_review_refused"
        assert res.existing_task_id == "rev-existing"
        assert isinstance(res.exception, DuplicateReviewError)
        assert res.exception.existing_task_id == "rev-existing"
        # Still inside the caller's uncommitted transaction on the same connection.
        assert conn.in_transaction is True
        assert [r["id"] for r in conn.execute("SELECT id FROM caller_marker").fetchall()] == [
            "caller-survived",
        ]
        assert conn.execute("SELECT 1 FROM tasks WHERE task_id='rev-dup'").fetchone() is None
        assert conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted'"
        ).fetchone() is None
        ev = conn.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='rev-dup'"
        ).fetchone()
        assert ev is not None and ev["event"] == "duplicate_review_refused"
        assert json.loads(ev["fields"]) == {
            "code": DuplicateReviewError.code,
            "existing_task_id": "rev-existing",
        }
        adopted = json.loads(
            conn.execute("SELECT context FROM tasks WHERE task_id='rev-existing'").fetchone()["context"]
        )
        assert adopted["duplicate_review_lineage_from"] == "rev-dup"
        assert adopted["prev_task_id"] == "impl-42"
        assert adopted["issue"] == 42
        assert adopted["fix_round"] == 1
        assert adopted["risk_tier"] == 2
        assert adopted["cascade_branch"] == "agent/feat-42"
        assert [h["state"] for h in receipt_store.receipt_history(conn, auth.receipt["receipt_id"])] == [
            "ISSUED",
        ]
        conn.commit()
    finally:
        conn.close()

    # Wrapper enqueue_with_receipt path: same exception, code, event, adopted lineage as origin/main.
    q2 = _queue(tmp_path, name="dup_wrapper.db", mode="off", wired=False)
    q2.enqueue(survivor)
    auth2 = q2.authorize_task(dup, context=dup_ctx)
    with pytest.raises(DuplicateReviewError) as exc_info:
        q2.enqueue_with_receipt(dup, auth2.receipt, context=dup_ctx)
    assert exc_info.value.code == "DUPLICATE_REVIEW"
    assert exc_info.value.existing_task_id == "rev-existing"
    assert q2.get_task("rev-dup") is None
    with q2._connect() as check:
        ev2 = check.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='rev-dup'"
        ).fetchone()
        assert ev2 is not None and ev2["event"] == "duplicate_review_refused"
        assert json.loads(ev2["fields"]) == {
            "code": "DUPLICATE_REVIEW",
            "existing_task_id": "rev-existing",
        }
        adopted2 = json.loads(
            check.execute("SELECT context FROM tasks WHERE task_id='rev-existing'").fetchone()["context"]
        )
        assert adopted2["duplicate_review_lineage_from"] == "rev-dup"
        assert adopted2["prev_task_id"] == "impl-42"
        assert adopted2["cascade_branch"] == "agent/feat-42"


def test_fc2_active_lineage_sibling_refusal_on_admit_on_and_enqueue_with_receipt(tmp_path):
    q1 = _queue(tmp_path, name="sib_admit.db", mode="off", wired=False)
    with q1._connect() as setup_conn:
        setup_conn.execute("CREATE TABLE caller_marker (id TEXT PRIMARY KEY)")
        setup_conn.commit()

    active_ctx = {"pr_number": 77, "repo": "example/agent_crew", "issue": 77, "risk_tier": 2}
    q1.enqueue(_req("impl-active", pr_number=77, context=active_ctx))

    sib_ctx = {"pr_number": 77, "repo": "example/agent_crew", "issue": 77, "risk_tier": 2}
    sib = _req("impl-sib", pr_number=77, context=sib_ctx)
    auth = q1.authorize_task(sib, context=sib_ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(q1, sib, auth.receipt, context=sib_ctx)
    assert snapshot.survivor == "impl-active"
    # Even if a grant tuple is attached on the snapshot, sibling refusal leaves no grant event.
    snapshot.grant = ("impl-active", {"grant_kind": "technical_extra_round", "review_task_id": "r1"})

    conn = q1._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_marker (id) VALUES ('caller-survived')")
        res = q1.admit_on(conn, prepared, snapshot, pr_states=pr_states)
        assert isinstance(res, AdmissionRefusal)
        assert res.code == LineageSiblingActiveError.code
        assert res.event == "lineage_sibling_refused"
        assert res.existing_task_id == "impl-active"
        assert isinstance(res.exception, LineageSiblingActiveError)
        assert res.exception.reason == "sibling_active:impl-active"
        assert conn.in_transaction is True
        assert [r["id"] for r in conn.execute("SELECT id FROM caller_marker").fetchall()] == [
            "caller-survived",
        ]
        assert conn.execute("SELECT 1 FROM tasks WHERE task_id='impl-sib'").fetchone() is None
        assert conn.execute(
            "SELECT 1 FROM task_exec_events WHERE event='lineage_extra_round_admitted'"
        ).fetchone() is None
        ev = conn.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='impl-sib'"
        ).fetchone()
        assert ev is not None and ev["event"] == "lineage_sibling_refused"
        assert json.loads(ev["fields"]) == {
            "code": LineageSiblingActiveError.code,
            "existing_task_id": "impl-active",
        }
        assert [h["state"] for h in receipt_store.receipt_history(conn, auth.receipt["receipt_id"])] == [
            "ISSUED",
        ]
        conn.commit()
    finally:
        conn.close()

    # Wrapper enqueue_with_receipt path: same exception, code, and committed event as origin/main.
    q2 = _queue(tmp_path, name="sib_wrapper.db", mode="off", wired=False)
    q2.enqueue(_req("impl-active", pr_number=77, context=active_ctx))
    auth2 = q2.authorize_task(sib, context=sib_ctx)
    with pytest.raises(LineageSiblingActiveError) as exc_info:
        q2.enqueue_with_receipt(sib, auth2.receipt, context=sib_ctx)
    assert exc_info.value.code == "LINEAGE_SIBLING_ACTIVE"
    assert exc_info.value.reason == "sibling_active:impl-active"
    assert q2.get_task("impl-sib") is None
    with q2._connect() as check:
        ev2 = check.execute(
            "SELECT event, fields FROM task_exec_events WHERE task_id='impl-sib'"
        ).fetchone()
        assert ev2 is not None and ev2["event"] == "lineage_sibling_refused"
        assert json.loads(ev2["fields"]) == {
            "code": "LINEAGE_SIBLING_ACTIVE",
            "existing_task_id": "impl-active",
        }


# ---------------------------------------------------------------------------
# Failure Case (3): admit_on never connects, commits, begins, or uses subprocess/socket/network
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [
    "implement",
    "review_unpinned",
    "test",
    "discuss",
    "duplicate_review_refusal",
    "lineage_sibling_refusal",
])
def test_fc3_admit_on_isolated_no_connect_commit_begin_subprocess_socket(
    tmp_path, monkeypatch, case
):
    mode = "off" if case in ("discuss", "duplicate_review_refusal", "lineage_sibling_refusal") else "test"
    q = _queue(tmp_path, name=f"fc3_{case}.db", mode=mode, wired=(mode == "test"))

    if case == "implement":
        monkeypatch.setattr(q, "_resolve_implement_head", lambda t, c: SHA_C)
        ctx = _admitted_ctx(prev_task_id="prev-0", scope_anchors=["src/agent_crew/queue.py"])
        req = _req("t-impl", context=ctx)
    elif case == "review_unpinned":
        monkeypatch.setattr(github, "pr_head_sha", lambda pr, repo=None, timeout=5.0: SHA_A)
        ctx = _admitted_ctx(pr_number=1513)
        req = _req("t-rev", task_type="review", pr_number=1513, context=ctx)
    elif case == "test":
        ctx = _admitted_ctx(pr_number=1513, expected_head_sha=SHA_B)
        req = _req("t-test", task_type="test", pr_number=1513, context=ctx)
    elif case == "discuss":
        ctx = _admitted_ctx(agent="codex")
        req = _req("t-discuss", task_type="discuss", context=ctx)
    elif case == "duplicate_review_refusal":
        q.enqueue(_req(
            "rev-1", task_type="review", pr_number=42,
            context={"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew"},
        ))
        ctx = {"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew", "prev_task_id": "i1"}
        req = _req("rev-2", task_type="review", pr_number=42, context=ctx)
    else:
        q.enqueue(_req("impl-1", pr_number=88, context={"pr_number": 88, "repo": "example/agent_crew"}))
        ctx = {"pr_number": 88, "repo": "example/agent_crew"}
        req = _req("impl-2", pr_number=88, context=ctx)

    auth = q.authorize_task(req, context=ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(q, req, auth.receipt, context=ctx)

    conn = q._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        strict = _StrictCallerConn(conn)

        def forbid(name):
            def _boom(*args, **kwargs):
                raise AssertionError(f"admit_on must not call {name}")
            return _boom

        monkeypatch.setattr(q, "_connect", forbid("TaskQueue._connect"))
        monkeypatch.setattr(sqlite3, "connect", forbid("sqlite3.connect"))
        monkeypatch.setattr(subprocess, "run", forbid("subprocess.run"))
        monkeypatch.setattr(subprocess, "Popen", forbid("subprocess.Popen"))
        monkeypatch.setattr(subprocess, "check_output", forbid("subprocess.check_output"))
        monkeypatch.setattr(socket, "socket", forbid("socket.socket"))
        monkeypatch.setattr(socket, "create_connection", forbid("socket.create_connection"))
        monkeypatch.setattr(urllib.request, "urlopen", forbid("urllib.request.urlopen"))
        monkeypatch.setattr(q, "_resolve_review_head", forbid("_resolve_review_head"))
        monkeypatch.setattr(q, "_resolve_implement_head", forbid("_resolve_implement_head"))
        monkeypatch.setattr(
            "agent_crew.lineage_human_gate.read_comment_design_records",
            forbid("read_comment_design_records"),
        )
        monkeypatch.setattr(
            "agent_crew.lineage_human_gate.read_design_rebuild_facts",
            forbid("read_design_rebuild_facts"),
        )
        monkeypatch.setattr(union_tests, "validate", forbid("union_tests.validate"))

        result = q.admit_on(strict, prepared, snapshot, pr_states=pr_states)
        if case.endswith("_refusal"):
            assert isinstance(result, AdmissionRefusal)
        else:
            assert isinstance(result, AdmittedTask)
        assert conn.in_transaction is True
        conn.commit()
    finally:
        conn.close()


def test_fc3_prepare_admission_handles_rebuild_facts_with_own_or_caller_conn(tmp_path, monkeypatch):
    q = _queue(tmp_path, mode="off", wired=False)
    seen = []

    def fake_rebuild(conn, *, project, context, branch):
        assert not conn.in_transaction
        seen.append(conn)
        return {"design_state": "merged", "branch": branch}

    monkeypatch.setattr("agent_crew.lineage_human_gate.read_design_rebuild_facts", fake_rebuild)
    ctx = {"issue": 1381, "risk_tier": 2}
    req = _req("impl-rebuild-prep", context=ctx)
    auth = q.authorize_task(req, context=ctx)

    # 1) Without caller conn: opens a short connection and closes it before returning.
    prep_own = q._prepare_admission(req, auth.receipt, context=ctx)
    assert isinstance(prep_own, PreparedAdmission)
    assert prep_own.rebuild_facts == {"design_state": "merged", "branch": "agent/test-branch"}
    assert len(seen) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        seen[0].execute("SELECT 1")

    # 2) With caller conn before BEGIN: reuses caller conn and does not open or close it.
    caller_conn = q._connect()
    try:
        monkeypatch.setattr(
            q, "_connect",
            lambda: (_ for _ in ()).throw(AssertionError("should reuse caller conn")),
        )
        prep_caller = q._prepare_admission(req, auth.receipt, context=ctx, conn=caller_conn)
        assert prep_caller.rebuild_facts == {"design_state": "merged", "branch": "agent/test-branch"}
        assert seen[1] is caller_conn
        assert caller_conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        caller_conn.close()


# ---------------------------------------------------------------------------
# Failure Case (4): locked DB at task INSERT, receipt transition, refusal event
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fault_point", [
    "task_insert",
    "receipt_transition",
    "refusal_event_duplicate_review",
    "refusal_event_lineage_sibling",
])
def test_fc4_database_locked_propagates_never_refusal(tmp_path, monkeypatch, fault_point):
    mode = "test" if fault_point in ("task_insert", "receipt_transition") else "off"
    q = _queue(tmp_path, name=f"fc4_{fault_point}.db", mode=mode, wired=(mode == "test"))
    with q._connect() as setup_conn:
        setup_conn.execute("CREATE TABLE caller_marker (id TEXT PRIMARY KEY)")
        setup_conn.commit()

    if fault_point in ("task_insert", "receipt_transition"):
        ctx = _admitted_ctx(scope_anchors=["src/agent_crew/queue.py"])
        req = _req(f"t-{fault_point}", context=ctx)
        if fault_point == "task_insert":
            pred = lambda sql, params: "INSERT INTO TASKS" in sql.upper()
        else:
            pred = lambda sql, params: "INSERT INTO AUTHORIZATION_RECEIPTS" in sql.upper()
    elif fault_point == "refusal_event_duplicate_review":
        q.enqueue(_req(
            "rev-1", task_type="review", pr_number=42,
            context={"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew"},
        ))
        ctx = {"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew", "prev_task_id": "impl-1"}
        req = _req("rev-2", task_type="review", pr_number=42, context=ctx)
        pred = lambda sql, params: (
            "INSERT INTO TASK_EXEC_EVENTS" in sql.upper()
            and "duplicate_review_refused" in params
        )
    else:
        q.enqueue(_req("impl-1", pr_number=99, context={"pr_number": 99, "repo": "example/agent_crew"}))
        ctx = {"pr_number": 99, "repo": "example/agent_crew"}
        req = _req("impl-2", pr_number=99, context=ctx)
        pred = lambda sql, params: (
            "INSERT INTO TASK_EXEC_EVENTS" in sql.upper()
            and "lineage_sibling_refused" in params
        )

    auth = q.authorize_task(req, context=ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(q, req, auth.receipt, context=ctx)

    # 1) Direct admit_on: raises sqlite3.OperationalError, never returns AdmissionRefusal;
    #    after caller rollback, nothing of the admission remains.
    conn = q._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO caller_marker (id) VALUES ('m-locked')")
        fault = _FaultConn(conn, pred)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            q.admit_on(fault, prepared, snapshot, pr_states=pr_states)
        assert fault.tripped == 1
        conn.rollback()
    finally:
        conn.close()

    with q._connect() as check:
        assert check.execute("SELECT id FROM caller_marker").fetchall() == []
        assert check.execute("SELECT 1 FROM tasks WHERE task_id=?", (req.task_id,)).fetchone() is None
        assert [h["state"] for h in receipt_store.receipt_history(check, auth.receipt["receipt_id"])] == [
            "ISSUED",
        ]
        assert check.execute(
            "SELECT event FROM task_exec_events WHERE task_id=?", (req.task_id,)
        ).fetchall() == []
        if fault_point == "refusal_event_duplicate_review":
            surv_ctx = json.loads(
                check.execute("SELECT context FROM tasks WHERE task_id='rev-1'").fetchone()["context"]
            )
            assert "duplicate_review_lineage_from" not in surv_ctx

    # 2) Through enqueue_with_receipt: OperationalError propagates, never mapped to a refusal.
    real_connect = q._connect

    def connect_with_fault():
        return _FaultConn(real_connect(), pred)

    monkeypatch.setattr(q, "_connect", connect_with_fault)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        q.enqueue_with_receipt(req, auth.receipt, context=ctx)
    monkeypatch.undo()

    with q._connect() as check:
        assert check.execute("SELECT 1 FROM tasks WHERE task_id=?", (req.task_id,)).fetchone() is None
        assert [h["state"] for h in receipt_store.receipt_history(check, auth.receipt["receipt_id"])] == [
            "ISSUED",
        ]
        assert check.execute(
            "SELECT event FROM task_exec_events WHERE task_id=?", (req.task_id,)
        ).fetchall() == []


# ---------------------------------------------------------------------------
# Failure Case (5): admit_on called twice with same prepared facts after rollback
# ---------------------------------------------------------------------------

def test_fc5_admit_on_repeatable_after_rollback_with_clean_context(tmp_path, monkeypatch):
    q = _queue(tmp_path, mode="off", wired=False)
    # Create a predecessor bound to a work intent so _intent_from stamps external_operation_id.
    q.admit_work_intent({
        "external_operation_id": "op-fc5",
        "project": "agent_crew",
        "repo": "example/agent_crew",
        "issue": 1381,
        "coordinator_identity": "coord",
        "coordinator_session": "sess-1",
        "priority": 2,
        "risk_tier": 2,
        "execution_slo_s": 60,
        "task": {
            "task_id": "pred-fc5",
            "task_type": "implement",
            "description": "predecessor",
            "branch": "agent/pred",
            "project": "agent_crew",
            "context": {"issue": 1381, "risk_tier": 2},
        },
    })
    q.cancel("pred-fc5")

    monkeypatch.setattr(q, "_resolve_implement_head", lambda t, c: SHA_C)
    base_ctx = {
        "prev_task_id": "pred-fc5",
        "repo": "example/agent_crew",
        "issue": 1381,
        "risk_tier": 2,
    }
    req = _req("impl-fc5", branch="agent/fc5", context=base_ctx)
    auth = q.authorize_task(req, context=base_ctx)
    prepared = q._prepare_admission(req, auth.receipt, context=base_ctx, _intent_from="pred-fc5")

    for stamped_key in ("lineage_root_task_id", "cap_inherited_from",
                        "admission_head_sha", "external_operation_id"):
        assert stamped_key not in prepared.context

    inherit = {
        "lineage_root_task_id": "root-old",
        "cap_inherited_from": {"pr_numbers": [1406], "fix_rounds": 4},
    }
    snapshot = _AdmissionSnapshot(
        grant=("root-old", {"grant_kind": "design_rebuild_round", "review_task_id": "rev-design"}),
        inherit=inherit,
    )

    # First call: stamps all four keys, then rolls back.
    conn1 = q._connect()
    try:
        conn1.execute("BEGIN IMMEDIATE")
        first = q.admit_on(conn1, prepared, snapshot)
        assert isinstance(first, AdmittedTask)
        assert first.context["lineage_root_task_id"] == "impl-fc5"
        assert first.context["cap_inherited_from"]["pr_numbers"] == [1406]
        assert isinstance(first.context["cap_inherited_from"]["design_rebuild_event_id"], int)
        assert first.context["admission_head_sha"] == SHA_C
        assert first.context["external_operation_id"] == "op-fc5"
        conn1.rollback()
    finally:
        conn1.close()

    # Neither prepared.context nor snapshot.inherit was mutated by the rolled-back call.
    for stamped_key in ("lineage_root_task_id", "cap_inherited_from",
                        "admission_head_sha", "external_operation_id"):
        assert stamped_key not in prepared.context
    assert snapshot.inherit == {
        "lineage_root_task_id": "root-old",
        "cap_inherited_from": {"pr_numbers": [1406], "fix_rounds": 4},
    }

    # Second call with the exact same prepared facts and snapshot: equal result.
    conn2 = q._connect()
    try:
        conn2.execute("BEGIN IMMEDIATE")
        second = q.admit_on(conn2, prepared, snapshot)
        assert isinstance(second, AdmittedTask)
        conn2.commit()
    finally:
        conn2.close()

    assert second.task_id == first.task_id
    assert second.parked == first.parked
    # event_id is AUTOINCREMENT so compare cap_inherited_from with event_id normalized.
    first_ctx = json.loads(json.dumps(first.context))
    second_ctx = json.loads(json.dumps(second.context))
    first_ctx["cap_inherited_from"]["design_rebuild_event_id"] = "<EID>"
    second_ctx["cap_inherited_from"]["design_rebuild_event_id"] = "<EID>"
    assert second_ctx == first_ctx

    # Also prove that calling admit_on with the same prepared facts and an empty snapshot
    # (no inherit, no intent) leaves no key over from the first call.
    q2 = _queue(tmp_path, name="fc5_clean.db", mode="off", wired=False)
    q2.enqueue(_req("pred-clean", context={"issue": 1381, "risk_tier": 2}))
    q2.cancel("pred-clean")
    monkeypatch.setattr(q2, "_resolve_implement_head", lambda t, c: "")
    req2 = _req("impl-fc5-clean", context={"prev_task_id": "pred-clean", "issue": 1381, "risk_tier": 2})
    auth2 = q2.authorize_task(req2, context=req2.context)
    prep2 = q2._prepare_admission(req2, auth2.receipt, context=req2.context, _intent_from="pred-clean")

    c_a = q2._connect()
    try:
        c_a.execute("BEGIN IMMEDIATE")
        out_a = q2.admit_on(c_a, prep2, _AdmissionSnapshot(inherit=inherit))
        assert "lineage_root_task_id" in out_a.context and "cap_inherited_from" in out_a.context
        c_a.rollback()
    finally:
        c_a.close()

    c_b = q2._connect()
    try:
        c_b.execute("BEGIN IMMEDIATE")
        out_b = q2.admit_on(c_b, prep2, _AdmissionSnapshot())
        c_b.commit()
    finally:
        c_b.close()

    for key in ("lineage_root_task_id", "cap_inherited_from",
                "admission_head_sha", "external_operation_id"):
        assert key not in out_b.context
        assert key not in prep2.context


# ---------------------------------------------------------------------------
# Failure Case (6): STOP set after prepare and before BEGIN
# ---------------------------------------------------------------------------

def test_fc6_stop_after_prepare_before_begin_blocks_both_entries(tmp_path, monkeypatch):
    # Entry A: admit_on directly
    q1 = _queue(tmp_path, name="stop_admit_on.db")
    ctx = _admitted_ctx(scope_anchors=["src/agent_crew/queue.py"])
    req1 = _req("impl-stop-1", context=ctx)
    auth1 = q1.authorize_task(req1, context=ctx)
    prepared, snapshot, pr_states = _prepare_and_snapshot(q1, req1, auth1.receipt, context=ctx)

    q1.set_stop_epoch(True, incident="test-1381-stop")
    conn = q1._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(PausedError):
            q1.admit_on(conn, prepared, snapshot, pr_states=pr_states)
        conn.rollback()
    finally:
        conn.close()

    assert q1.get_task("impl-stop-1") is None
    with q1._connect() as check:
        assert [h["state"] for h in receipt_store.receipt_history(check, auth1.receipt["receipt_id"])] == [
            "ISSUED",
        ]

    # Entry B: enqueue_with_receipt when STOP is armed right after _prepare_admission
    q2 = _queue(tmp_path, name="stop_wrapper_after_prepare.db")
    req2 = _req("impl-stop-2", context=ctx)
    auth2 = q2.authorize_task(req2, context=ctx)
    real_prepare = q2._prepare_admission

    def prepare_then_stop(*args, **kwargs):
        out = real_prepare(*args, **kwargs)
        q2.set_stop_epoch(True, incident="test-1381-stop")
        return out

    monkeypatch.setattr(q2, "_prepare_admission", prepare_then_stop)
    with pytest.raises(PausedError):
        q2.enqueue_with_receipt(req2, auth2.receipt, context=ctx)
    assert q2.get_task("impl-stop-2") is None
    with q2._connect() as check:
        assert [h["state"] for h in receipt_store.receipt_history(check, auth2.receipt["receipt_id"])] == [
            "ISSUED",
        ]

    # Entry C: enqueue_with_receipt when STOP is armed AFTER snapshot precheck and before BEGIN
    q3 = _queue(tmp_path, name="stop_wrapper_before_begin.db")
    req3 = _req("impl-stop-3", context=ctx)
    auth3 = q3.authorize_task(req3, context=ctx)
    real_precheck = q3._admission_precheck
    armed = {"done": False}

    def precheck_then_stop(*args, **kwargs):
        snap = real_precheck(*args, **kwargs)
        if not armed["done"]:
            armed["done"] = True
            q3.set_stop_epoch(True, incident="test-1381-stop")
        return snap

    monkeypatch.setattr(q3, "_admission_precheck", precheck_then_stop)
    with pytest.raises(PausedError):
        q3.enqueue_with_receipt(req3, auth3.receipt, context=ctx)
    assert q3.get_task("impl-stop-3") is None


# ---------------------------------------------------------------------------
# Failure Case (7): _after_admission_commit order, once-only, never on refusal/rollback, exception safety
# ---------------------------------------------------------------------------

def test_fc7_after_admission_commit_order_once_and_exception_safety(tmp_path, monkeypatch, caplog):
    # Subtest A: exact order on a Gemini-parked implement root missing risk & issue with prev_task_id
    sig = _write_gemini_hold_signal(tmp_path / "pace_signal.json")
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(sig))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "gemini-4-neon-xhigh")
    q = _queue(tmp_path, project_dir="proj_order", mode="off", wired=False)

    order: list[str] = []

    class _OrderHandler(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "missing risk_tier and risk_declaration" in msg:
                order.append("warn_missing_risk")
            elif "enqueued without issue_number" in msg:
                order.append("warn_missing_issue")

    handler = _OrderHandler()
    queue_mod.logger.addHandler(handler)
    try:
        real_risk = queue_mod.risk_declaration
        real_shadow = queue_mod.shadow_recommendation
        real_reroute = q.reroute_stale_provider_bindings

        def spy_risk(desc, ctx):
            order.append("risk_declaration")
            return real_risk(desc, ctx)

        def spy_shadow(t):
            order.append("shadow_receipt")
            return real_shadow(t)

        def spy_cited(tid):
            order.append("shadow_refresh_check")
            return {"decision_id": "d1"}

        def spy_refresh(tid):
            order.append("shadow_refresh")
            return None

        def spy_reroute(*args, **kwargs):
            order.append("gemini_reroute")
            return real_reroute(*args, **kwargs)

        monkeypatch.setattr(queue_mod, "risk_declaration", spy_risk)
        monkeypatch.setattr(queue_mod, "shadow_recommendation", spy_shadow)
        monkeypatch.setattr(q, "_cited_shadow_decision", spy_cited)
        monkeypatch.setattr(q, "_refresh_shadow_after_commit", spy_refresh)
        monkeypatch.setattr(q, "reroute_stale_provider_bindings", spy_reroute)
        monkeypatch.setattr(q, "_resolve_implement_head", lambda t, c: "")

        # Craft a root-classified implement task missing risk & issue, plus prev_task_id
        # (non-successor provenance makes _is_root_task True even with prev_task_id absent;
        # we check both orders cleanly: root warnings + risk + shadow + reroute here, and
        # prev_task_id shadow refresh + owner approval + union supersede below).
        req = _req(
            "impl-order",
            context={"agent_override": "gemini", "implementer_agent": "gemini"},
        )
        auth = q.authorize_task(req, context=req.context)
        q.enqueue_with_receipt(req, auth.receipt, context=req.context)
        assert order == [
            "warn_missing_risk",
            "warn_missing_issue",
            "risk_declaration",
            "shadow_receipt",
            "gemini_reroute",
        ]

        # Now verify shadow refresh + owner approval order on OWNER_CONFLICT with prev_task_id.
        order.clear()
        q_oc = _queue(tmp_path, name="oc_order.db", mode="test", wired=True, matches=(OWNER_MATCH,))
        monkeypatch.setattr(q_oc, "_cited_shadow_decision", spy_cited)
        monkeypatch.setattr(q_oc, "_refresh_shadow_after_commit", spy_refresh)
        monkeypatch.setattr(q_oc, "_resolve_implement_head", lambda t, c: "")
        monkeypatch.setattr(
            q_oc, "_request_owner_approval",
            lambda *a, **k: order.append("owner_approval"),
        )
        oc_ctx = {
            "authority_decision_ids": ["T0-1234"],
            "repo": OWNER_MATCH.repo,
            "pr_number": 594,
            "issue": 594,
            "risk_tier": 2,
            "prev_task_id": "prev-oc",
        }
        req_oc = _req("impl-oc-order", context=oc_ctx)
        auth_oc = q_oc.authorize_task(req_oc, context=oc_ctx)
        q_oc.enqueue_with_receipt(req_oc, auth_oc.receipt, context=oc_ctx)
        assert order == [
            "risk_declaration",
            "shadow_receipt",
            "shadow_refresh_check",
            "shadow_refresh",
            "owner_approval",
        ]

        # Now verify union supersession runs last after shadow refresh on union test.
        order.clear()
        q_u = _queue(tmp_path, project_dir="proj_union", mode="off", wired=False)
        monkeypatch.setattr(q_u, "_cited_shadow_decision", spy_cited)
        monkeypatch.setattr(q_u, "_refresh_shadow_after_commit", spy_refresh)
        monkeypatch.setattr(
            union_tests, "supersede", lambda *a, **k: order.append("union_supersede"),
        )
        u_ctx = {
            "pr_number": 900,
            "expected_head_sha": SHA_A,
            "prev_task_id": "rev-u",
            "risk_tier": 2,
            "constituent_prs": [{"pr": 901, "head_sha": SHA_B}],
        }
        req_u = _req("test-union-order", task_type="test", pr_number=900, context=u_ctx)
        auth_u = q_u.authorize_task(req_u, context=u_ctx)
        q_u.enqueue_with_receipt(req_u, auth_u.receipt, context=u_ctx)
        assert order == [
            "risk_declaration",
            "shadow_receipt",
            "shadow_refresh_check",
            "shadow_refresh",
            "union_supersede",
        ]
    finally:
        queue_mod.logger.removeHandler(handler)


def test_fc7_after_admission_commit_never_runs_on_refusal_or_rollback(tmp_path, monkeypatch):
    q = _queue(tmp_path, mode="off", wired=False)
    calls = []
    real_after = q._after_admission_commit

    def spy_after(prepared, admitted):
        calls.append(admitted.task_id)
        return real_after(prepared, admitted)

    monkeypatch.setattr(q, "_after_admission_commit", spy_after)

    # 1. Seed tasks so we can trigger duplicate review, sibling refusal, duplicate task_id.
    q.enqueue(_req("rev-1", task_type="review", pr_number=42,
                   context={"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew"}))
    q.enqueue(_req("impl-1", pr_number=77,
                   context={"pr_number": 77, "repo": "example/agent_crew"}))
    assert calls == ["rev-1", "impl-1"]
    calls.clear()

    # Duplicate review refusal
    dup = _req("rev-2", task_type="review", pr_number=42,
               context={"pr_number": 42, "reviewed_sha": SHA_A, "repo": "example/agent_crew"})
    auth_dup = q.authorize_task(dup, context=dup.context)
    with pytest.raises(DuplicateReviewError):
        q.enqueue_with_receipt(dup, auth_dup.receipt, context=dup.context)
    assert calls == []

    # Active lineage sibling refusal
    sib = _req("impl-2", pr_number=77, context={"pr_number": 77, "repo": "example/agent_crew"})
    auth_sib = q.authorize_task(sib, context=sib.context)
    with pytest.raises(LineageSiblingActiveError):
        q.enqueue_with_receipt(sib, auth_sib.receipt, context=sib.context)
    assert calls == []

    # Duplicate task_id error
    dup_id = _req("impl-1", context={"issue": 1, "risk_tier": 2})
    auth_id = q.authorize_task(dup_id, context=dup_id.context)
    with pytest.raises(TaskAlreadyExistsError):
        q.enqueue_with_receipt(dup_id, auth_id.receipt, context=dup_id.context)
    assert calls == []

    # Database lock rollback
    locked_req = _req("impl-locked", context={"issue": 2, "risk_tier": 2})
    auth_lock = q.authorize_task(locked_req, context=locked_req.context)
    real_connect = q._connect
    monkeypatch.setattr(
        q, "_connect",
        lambda: _FaultConn(real_connect(), lambda sql, _: "INSERT INTO TASKS" in sql.upper()),
    )
    with pytest.raises(sqlite3.OperationalError):
        q.enqueue_with_receipt(locked_req, auth_lock.receipt, context=locked_req.context)
    monkeypatch.setattr(q, "_connect", real_connect)
    assert calls == []

    # STOP rollback
    q.set_stop_epoch(True, incident="fc7-stop")
    stop_req = _req("impl-stop", context={"issue": 3, "risk_tier": 2})
    auth_stop = q.authorize_task(stop_req, context=stop_req.context)
    with pytest.raises(PausedError):
        q.enqueue_with_receipt(stop_req, auth_stop.receipt, context=stop_req.context)
    assert calls == []


def test_fc7_after_admission_commit_exception_never_loses_row(tmp_path, monkeypatch):
    # 1) Caught post-commit failures (risk_declaration, shadow_recommendation,
    #    _cited_shadow_decision, _request_owner_approval, union_tests.supersede)
    q = _queue(tmp_path, project_dir="proj_exc", mode="off", wired=False)
    monkeypatch.setattr(queue_mod, "risk_declaration", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("risk boom")))
    monkeypatch.setattr(queue_mod, "shadow_recommendation", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("shadow boom")))
    monkeypatch.setattr(q, "_cited_shadow_decision", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cited boom")))
    monkeypatch.setattr(union_tests, "supersede", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("union boom")))

    u_ctx = {
        "pr_number": 900,
        "expected_head_sha": SHA_A,
        "prev_task_id": "rev-prev",
        "constituent_prs": [{"pr": 901, "head_sha": SHA_B}],
    }
    req = _req("test-exc", task_type="test", pr_number=900, context=u_ctx)
    auth = q.authorize_task(req, context=u_ctx)
    assert q.enqueue_with_receipt(req, auth.receipt, context=u_ctx) == "test-exc"
    assert q.get_task("test-exc") is not None
    with q._connect() as check:
        assert [h["state"] for h in receipt_store.receipt_history(check, auth.receipt["receipt_id"])] == [
            "ISSUED", "QUEUED",
        ]

    # 2) Uncaught post-commit failure in reroute_stale_provider_bindings still keeps the committed row
    sig = _write_gemini_hold_signal(tmp_path / "pace_signal_exc.json")
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(sig))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "gemini-4-neon-xhigh")
    monkeypatch.setattr(
        q, "reroute_stale_provider_bindings",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reroute boom")),
    )
    gm_req = _req("impl-gm-exc", context={"agent_override": "gemini", "implementer_agent": "gemini"})
    auth_gm = q.authorize_task(gm_req, context=gm_req.context)
    with pytest.raises(RuntimeError, match="reroute boom"):
        q.enqueue_with_receipt(gm_req, auth_gm.receipt, context=gm_req.context)
    row = q.get_task("impl-gm-exc")
    assert row is not None and row.status == "waiting_pool"
    with q._connect() as check:
        assert [h["state"] for h in receipt_store.receipt_history(check, auth_gm.receipt["receipt_id"])] == [
            "ISSUED", "QUEUED",
        ]


# ---------------------------------------------------------------------------
# Failure Case (8): exact parity with origin/main for 6 admission shapes
# ---------------------------------------------------------------------------

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _normalize_receipt(rec: dict) -> dict:
    out = json.loads(json.dumps(rec))
    if isinstance(out.get("receipt_id"), str) and _UUID_RE.match(out["receipt_id"]):
        out["receipt_id"] = "<UUID>"
    for k in ("issued_at", "expires_at"):
        if isinstance(out.get(k), str) and _RFC3339_RE.match(out[k]):
            out[k] = "<TS>"
    sig = out.get("signature")
    if isinstance(sig, dict):
        if sig.get("value"):
            sig["value"] = "<SIG>"
        if sig.get("key_id"):
            sig["key_id"] = "<KEY_ID>"
    return out


def _dump_normalized_task(db_path: str, task_id: str) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = dict(conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone())
        raw_rid = row["receipt_id"]
        ctx = json.loads(row["context"] or "{}")
        if isinstance(ctx.get("cea_enqueue"), dict) and _UUID_RE.match(
            str(ctx["cea_enqueue"].get("receipt_id", ""))
        ):
            ctx["cea_enqueue"]["receipt_id"] = "<UUID>"
        row["context"] = ctx
        if isinstance(row.get("receipt_id"), str) and _UUID_RE.match(row["receipt_id"]):
            row["receipt_id"] = "<UUID>"
        for tcol in ("created_at", "updated_at", "claimed_at", "dispatched_at",
                     "last_activity_at", "status_changed_at", "result_posted_at"):
            if tcol in row and isinstance(row[tcol], (int, float)) and row[tcol] > 1_000_000_000:
                row[tcol] = "<TIME>"

        history = [
            {
                "seq": h["seq"],
                "state": h["state"],
                "recorded_by": h["recorded_by"],
                "note": h["note"],
                "receipt": _normalize_receipt(h["receipt"]),
            }
            for h in receipt_store.receipt_history(conn, raw_rid)
        ]
        events = [
            {
                "task_id": ev["task_id"],
                "event": ev["event"],
                "fields": json.loads(ev["fields"]),
            }
            for ev in conn.execute(
                "SELECT task_id, event, fields FROM task_exec_events WHERE task_id = ? ORDER BY event_id",
                (task_id,),
            ).fetchall()
        ]
        return {"row": row, "context": ctx, "receipt_lifecycle": history, "events": events}
    finally:
        conn.close()


def _run_six_scenarios(tmp_path: Path, monkeypatch, *, via_split: bool) -> dict:
    monkeypatch.setenv("AGENT_CREW_CEA_OWNER_REQUEST_CMD", "")
    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "0")
    out = {}

    def admit(q: TaskQueue, req: TaskRequest):
        ctx = q._enqueue_context(req)
        auth = q.authorize_task(req, context=ctx)
        if not via_split:
            q.enqueue_with_receipt(req, auth.receipt, context=ctx)
            return
        prepared, snapshot, pr_states = _prepare_and_snapshot(q, req, auth.receipt, context=ctx)
        conn = q._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            admitted = q.admit_on(conn, prepared, snapshot, pr_states=pr_states)
            assert isinstance(admitted, AdmittedTask)
            conn.commit()
        finally:
            conn.close()
        q._after_admission_commit(prepared, admitted)

    base_ctx = _admitted_ctx()
    for kind, extra in (
        ("implement", {"scope_anchors": ["src/agent_crew/queue.py"]}),
        ("review", {"pr_number": 1513, "reviewed_sha": SHA_A}),
        ("test", {"pr_number": 1513, "expected_head_sha": SHA_B}),
        ("discuss", {"agent": "codex", "topic": "admit_on split"}),
    ):
        mode = "off" if kind == "discuss" else "test"
        q = _queue(tmp_path, name=f"{kind}_{via_split}.db", mode=mode, wired=True)
        req = _req(f"t-{kind}", task_type=kind, context={**base_ctx, **extra})
        admit(q, req)
        out[kind] = _dump_normalized_task(q.db_path, f"t-{kind}")

    # Parked OWNER_CONFLICT
    q_oc = _queue(tmp_path, name=f"oc_{via_split}.db", mode="test", wired=True, matches=(OWNER_MATCH,))
    req_oc = _req(
        "t-owner-conflict",
        task_type="implement",
        description="touch shared capability",
        branch="agent/owner-branch",
        context={
            "authority_decision_ids": ["T0-1234"],
            "repo": OWNER_MATCH.repo,
            "pr_number": 594,
            "issue": 594,
            "risk_tier": 2,
        },
    )
    admit(q_oc, req_oc)
    out["owner_conflict"] = _dump_normalized_task(q_oc.db_path, "t-owner-conflict")

    # Gemini-held row
    sig = _write_gemini_hold_signal(tmp_path / f"pace_signal_{via_split}.json")
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(sig))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "gemini-4-neon-xhigh")
    q_gm = _queue(tmp_path, project_dir=f"gm_{via_split}", mode="test", wired=True)
    req_gm = _req(
        "t-gemini-held",
        task_type="implement",
        description="implement with gemini",
        branch="agent/gemini-branch",
        context={
            **base_ctx,
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "scope_anchors": ["src/agent_crew/queue.py"],
        },
    )
    admit(q_gm, req_gm)
    out["gemini_held"] = _dump_normalized_task(q_gm.db_path, "t-gemini-held")

    return out


# Key invariants pinned directly from unmodified origin/main (7166eb44) capture.
_ORIGIN_MAIN_SUMMARY = {
    "implement": {
        "status": "pending",
        "pr_number": None,
        "priority": 2,
        "receipt_states": ["ISSUED", "QUEUED"],
        "receipt_notes": [None, "enqueue: PROCEED"],
        "decision": "REVIEW",
        "cea_enqueue_outcome": "PROCEED",
        "cea_enqueue_enforced": True,
        "events": [],
    },
    "review": {
        "status": "pending",
        "pr_number": 1513,
        "priority": 2,
        "receipt_states": ["ISSUED", "QUEUED"],
        "receipt_notes": [None, "enqueue: PROCEED"],
        "decision": "ALLOW",
        "cea_enqueue_outcome": "PROCEED",
        "cea_enqueue_enforced": True,
        "events": [],
    },
    "test": {
        "status": "pending",
        "pr_number": 1513,
        "priority": 2,
        "receipt_states": ["ISSUED", "QUEUED"],
        "receipt_notes": [None, "enqueue: PROCEED"],
        "decision": "ALLOW",
        "cea_enqueue_outcome": "PROCEED",
        "cea_enqueue_enforced": True,
        "events": [],
    },
    "discuss": {
        "status": "pending",
        "pr_number": None,
        "priority": 2,
        "receipt_states": ["ISSUED", "QUEUED"],
        "receipt_notes": ["CEA_MODE_OFF", "enqueue: PROCEED"],
        "decision": "ALLOW",
        "cea_enqueue_outcome": "PROCEED",
        "cea_enqueue_enforced": False,
        "events": [],
    },
    "owner_conflict": {
        "status": "needs_human",
        "pr_number": 594,
        "priority": 2,
        "receipt_states": ["ISSUED", "HELD"],
        "receipt_notes": [None, "enqueue: HUMAN_GATE"],
        "decision": "HUMAN_GATE",
        "cea_enqueue_outcome": "HUMAN_GATE",
        "cea_enqueue_enforced": True,
        "events": [],
    },
    "gemini_held": {
        "status": "waiting_pool",
        "pr_number": None,
        "priority": 2,
        "receipt_states": ["ISSUED", "QUEUED"],
        "receipt_notes": [None, "enqueue: PROCEED"],
        "decision": "REVIEW",
        "cea_enqueue_outcome": "PROCEED",
        "cea_enqueue_enforced": True,
        "events": [
            {
                "task_id": "t-gemini-held",
                "event": "pool_hold_parked",
                "fields": {
                    "code": "gemini_window_share_hold",
                    "pool": "gemini",
                    "reason": "gemini_window_share_hold: Gemini (gemini-4-neon-xhigh) remaining_fraction=0.25, reserve=0.6",
                    "rule": "hold",
                },
            },
        ],
    },
}


def test_fc8_six_admission_shapes_match_origin_main_and_split_path(tmp_path, monkeypatch):
    via_wrapper = _run_six_scenarios(tmp_path / "wrapper", monkeypatch, via_split=False)
    via_direct = _run_six_scenarios(tmp_path / "direct", monkeypatch, via_split=True)

    # Direct prepare + admit_on + _after_admission_commit produces the exact same
    # stored row, context JSON, receipt lifecycle, and events as enqueue_with_receipt.
    assert via_direct == via_wrapper

    for name, expected in _ORIGIN_MAIN_SUMMARY.items():
        actual = via_wrapper[name]
        row = actual["row"]
        ctx = actual["context"]
        history = actual["receipt_lifecycle"]
        assert row["status"] == expected["status"], name
        assert row["pr_number"] == expected["pr_number"], name
        assert row["priority"] == expected["priority"], name
        assert [h["state"] for h in history] == expected["receipt_states"], name
        assert [h["note"] for h in history] == expected["receipt_notes"], name
        assert history[0]["receipt"]["decision"] == expected["decision"], name
        assert ctx["cea_enqueue"]["outcome"] == expected["cea_enqueue_outcome"], name
        assert ctx["cea_enqueue"]["enforced"] is expected["cea_enqueue_enforced"], name
        assert actual["events"] == expected["events"], name
        assert "risk_declaration" in ctx and "cea_cascade" in ctx, name
        if name == "owner_conflict":
            assert ctx["owner_conflict"] == {
                "intent_hash": history[0]["receipt"]["intent_hash"],
                "generation": 7,
                "last_attempt_generation": 7,
            }
