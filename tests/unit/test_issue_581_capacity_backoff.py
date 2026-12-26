"""#581: a provider capacity refusal (codex "Selected model is at capacity")
cools down and requeues instead of retrying at once or failing.

- Classified as ``provider_capacity``: cooldown 2 → 4 → 8 min, capped at
  15 min, ±20% jitter, via ``push_not_before``.
- Never spends the generic transient budget and never ends the task: it is
  re-dispatched automatically whenever the cooldown expires.
- Every claim path (dispatcher, tmux push, MCP, HTTP poll) honours the
  cooldown (review r0 of PR #585).
- After 60 min of continuous refusals: ERROR log + one
  ``provider_capacity_blocked`` exec event; retries continue.
- Each capacity requeue is recorded with ``waste_reason=provider_capacity``.
- No account rotation, no Claude failover, no model change.
"""
import json
import logging
import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
pytestmark = [pytest.mark.usefixtures("legacy_gemini_tester_policy"),
              pytest.mark.usefixtures("pinned_task_transport")]
from fastapi.testclient import TestClient

from agent_crew.failure_kind import provider_failure_from_log
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import PROVIDER_CAPACITY, TaskQueue
from agent_crew.server import (
    _capacity_cooldown_s,
    create_app,
)

_CAPACITY_LOG = b'{"type":"turn.failed","error":{"message":"Selected model is at capacity. Please try a different model."}}\n'


def _state(tmp_path) -> str:
    wts = {}
    for name in ("claude", "codex", "gemini"):
        wt = tmp_path / name
        wt.mkdir()
        (wt / ".git").mkdir()
        wts[name] = str(wt)
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "gemini"}, "worktrees": wts}))
    return str(state_file)


def _events(db, task_id, name):
    return [e for e in TaskQueue(db).get_exec_state(task_id)["events"] if e["event"] == name]


# ── classification and cooldown schedule ─────────────────────────────────

def test_u_581_codex_capacity_is_provider_capacity_not_transient(tmp_path):
    log = tmp_path / "log"
    log.write_bytes(_CAPACITY_LOG)
    failure = provider_failure_from_log(str(log), agent="codex")
    assert failure["kind"] == "capacity"
    assert failure["retry_after"] == 120


def test_u_581_capacity_words_outside_provider_error_do_not_classify(tmp_path):
    log = tmp_path / "log"
    log.write_text("Selected model is at capacity\n" + json.dumps({
        "type": "item.completed", "item": {"type": "command_execution",
                                            "aggregated_output": "Selected model is at capacity"}}) + "\n")
    assert provider_failure_from_log(str(log), agent="codex") is None


def test_u_581_cooldown_doubles_caps_at_15_min_with_jitter(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CAPACITY_JITTER", "0")
    assert [_capacity_cooldown_s(n) for n in range(1, 7)] == [120, 240, 480, 900, 900, 900]
    monkeypatch.setenv("AGENT_CREW_CAPACITY_JITTER", "0.2")
    first = [_capacity_cooldown_s(1) for _ in range(200)]
    assert all(96 <= d <= 144 for d in first) and len(set(first)) > 1
    assert all(d <= 900 for d in (_capacity_cooldown_s(40) for _ in range(200)))


# ── dispatcher end to end ────────────────────────────────────────────────

def _run(tmp_db, tmp_path, port, *, env: dict, succeed_on: int, task_id: str,
         timeout: float = 60.0):
    """Dispatch one task whose first ``succeed_on - 1`` runs hit capacity."""
    spawn_times: list[float] = []
    completed = threading.Event()

    async def fake_subprocess(*args, **kwargs):
        spawn_times.append(time.time())
        stdout = kwargs.get("stdout")
        proc = MagicMock()
        proc.kill = MagicMock()
        if len(spawn_times) < succeed_on:
            if stdout is not None:
                stdout.write(_CAPACITY_LOG)
                stdout.flush()
            proc.returncode = 1
        else:
            TaskQueue(tmp_db).submit_result(task_id, TaskResult(
                task_id=task_id, status="completed", summary="done"))
            completed.set()
            proc.returncode = 0
        from tests.dispatch_stdin import CapturedStdin
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=proc.returncode)
        return proc

    with patch.dict(os.environ, {
        "AGENT_CREW_DISPATCHER": "1",
        "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
        "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1",
        "AGENT_CREW_CAPACITY_JITTER": "0",
        **env,
    }):
        with patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess):
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
                app = create_app(db_path=tmp_db, pane_map={}, port=port,
                                 state_path=_state(tmp_path),
                                 watchdog_disabled=True, anomaly_disabled=True)
                with TestClient(app) as client:
                    resp = client.post("/tasks", json={
                        "task_id": task_id, "task_type": "implement",
                        "description": "Test PR #1", "branch": "main",
                        "priority": 3, "context": {}, "project": "test_project"})
                    assert resp.status_code == 201
                    completed.wait(timeout)
                    status = TaskQueue(tmp_db).get_task_status(task_id)
    return status, spawn_times


def test_u_581_capacity_n_times_then_success_completes_without_transient_budget(
        tmp_db, tmp_path, caplog, *, unused_tcp_port):
    """Capacity 5x with the transient budget at 1: never fails, completes on
    the 6th run, each retry waits out its (capped) cooldown, and the 60-min
    blocked event fires exactly once (threshold shrunk for the test)."""
    caplog.set_level(logging.WARNING, logger="agent_crew.server")
    status, spawns = _run(tmp_db, tmp_path, unused_tcp_port, env={
        "AGENT_CREW_TRANSIENT_RETRY_MAX": "1",
        "AGENT_CREW_CAPACITY_BACKOFF_S": "0.1",
        "AGENT_CREW_CAPACITY_BACKOFF_CAP_S": "0.3",
        "AGENT_CREW_CAPACITY_BLOCKED_AFTER_S": "0.5",
    }, succeed_on=6, task_id="t-581-ok")
    assert status == "completed", f"status={status!r} spawns={len(spawns)}"
    assert len(spawns) == 6
    requeues = _events(tmp_db, "t-581-ok", "requeued")
    assert len(requeues) == 5
    claims = _events(tmp_db, "t-581-ok", "claimed")
    assert len(claims) == 6
    # The persisted schedule and claim times prove every cooldown was honoured.
    # Process spawn timestamps include unrelated scheduler delays under load.
    for requeue, claim, want in zip(requeues, claims[1:], (0.1, 0.2, 0.3, 0.3, 0.3)):
        assert requeue["not_before"] - requeue["at"] == pytest.approx(want, abs=0.001)
        assert claim["at"] >= requeue["not_before"]
    assert all(e["waste_reason"] == PROVIDER_CAPACITY and e["waste_class"] == "infra"
               for e in requeues)
    assert [e["capacity_refusals"] for e in requeues] == [1, 2, 3, 4, 5]
    blocked = _events(tmp_db, "t-581-ok", "provider_capacity_blocked")
    assert len(blocked) == 1 and blocked[0]["blocked_for_s"] >= 0.5
    assert any(r.levelno == logging.ERROR and "provider_capacity" in r.getMessage()
               for r in caplog.records)


def test_u_581_transient_budget_still_applies_to_other_tags(tmp_db, tmp_path, *, unused_tcp_port):
    """Control: the generic budget is untouched, not removed."""
    spawns = []

    async def fake_subprocess(*args, **kwargs):
        spawns.append(1)
        kwargs["stdout"].write(b'{"event":"result","result":{"status":"ERROR","reason":"TIMEOUT"}}\n')
        kwargs["stdout"].flush()
        proc = MagicMock(returncode=1, kill=MagicMock())
        from tests.dispatch_stdin import CapturedStdin
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=1)
        return proc

    def fake_run(args, **kwargs):
        stdout = "main\n" if args[:3] == ["gh", "pr", "view"] else ""
        return MagicMock(returncode=0, stdout=stdout, stderr="")

    with patch.dict(os.environ, {"AGENT_CREW_DISPATCHER": "1", "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
                                 "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1",
                                 "AGENT_CREW_TRANSIENT_RETRY_MAX": "1"}), \
            patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess), \
            patch("subprocess.run", side_effect=fake_run):
        app = create_app(db_path=tmp_db, pane_map={}, port=unused_tcp_port,
                         state_path=_state(tmp_path), watchdog_disabled=True,
                         anomaly_disabled=True)
        with TestClient(app) as client:
            client.post("/tasks", json={"task_id": "t-581-agy", "task_type": "test",
                                        "description": "d", "branch": "main", "priority": 3,
                                        "context": {}, "project": "test_project"})
            deadline = time.time() + 5
            while time.time() < deadline:
                if TaskQueue(tmp_db).get_task_status("t-581-agy") == "failed":
                    break
                time.sleep(0.05)
    assert TaskQueue(tmp_db).get_task_status("t-581-agy") == "failed"
    assert len(spawns) == 2


# ── every claim path honours the cooldown ────────────────────────────────

def _deferred(q: TaskQueue, task_id: str, *, task_type="implement", context=None):
    q.enqueue(TaskRequest(task_id=task_id, task_type=task_type, description="d",
                          branch=f"b-{task_id}", context=dict(context or {})))
    assert q.dequeue(role={"implement": "implementer", "test": "tester"}[task_type]).task_id == task_id
    q.defer_provider_capacity(task_id, delay_s=600, blocked_after_s=3600,
                              provider_tag="codex_capacity")
    assert q.get_task_status(task_id) == "pending"


@pytest.mark.parametrize("kwargs", [
    dict(agent="codex", role="implementer", claimed_via="dispatcher", claim_source="dispatcher"),
    dict(role="implementer", claimed_via="tmux_push", skip_deferred=True),
    dict(agent="codex", role="implementer", claimed_via="mcp"),
    dict(role="implementer", claimed_via="http_poll"),
    dict(claimed_via="http_poll"),
], ids=["dispatcher", "tmux_push", "mcp", "http_poll", "any"])
def test_u_581_dequeue_honours_capacity_on_every_path(tmp_db, kwargs):
    q = TaskQueue(tmp_db)
    _deferred(q, "cap")
    assert q.dequeue(**kwargs) is None
    q.patch_context("cap", {"push_not_before": time.time() - 1})   # cooldown over
    assert q.dequeue(**kwargs).task_id == "cap"                     # re-dispatched


def test_u_581_agent_override_stage_honours_capacity(tmp_db):
    q = TaskQueue(tmp_db)
    _deferred(q, "ovr", context={"agent_override": "codex"})
    assert q.dequeue(agent="codex", claimed_via="dispatcher") is None




def test_u_581_http_poll_and_mcp_endpoints_honour_capacity(tmp_db):
    q = TaskQueue(tmp_db)
    _deferred(q, "ep")
    with patch.dict(os.environ, {"AGENT_CREW_DELIVERY": "both"}):
        app = create_app(db_path=tmp_db, pane_map=None, watchdog_disabled=True)
        with TestClient(app) as client:
            assert client.get("/tasks/next?role=implementer&agent=codex").json() is None
    from agent_crew.mcp_server import build_mcp_server
    fn = build_mcp_server(tmp_db)._tool_manager._tools["get_next_task"].fn
    assert fn(agent="codex") is None
    assert q.get_task_status("ep") == "pending"




# ── reviewed in b12c174 / 5dcefef (r0 finding): kept as-is ─────────────

def test_u_581_dispatcher_dequeue_honours_only_capacity_backoff(tmp_db):
    q = TaskQueue(tmp_db)
    future = time.time() + 600
    q.enqueue(TaskRequest(task_id="cap", task_type="test", description="d", branch="b-cap",
                          context={"push_not_before": future,
                                   "push_refusal_reason": "codex_capacity"}))
    q.enqueue(TaskRequest(task_id="pane", task_type="test", description="d", branch="b-pane",
                          context={"push_not_before": future,
                                   "push_refusal_reason": "pane_not_agent_shell"}))
    got = q.dequeue(role="tester", claimed_via="dispatcher")
    # The pane-refusal backoff is not the dispatcher's concern; capacity is.
    assert got is not None and got.task_id == "pane"
    assert q.dequeue(role="tester", claimed_via="dispatcher") is None


def test_u_581_mcp_and_http_poll_cannot_claim_capacity_deferred_task(tmp_db):
    q = TaskQueue(tmp_db)
    future = time.time() + 600
    q.enqueue(TaskRequest(task_id="cap", task_type="implement", description="d",
                          branch="b-cap", context={
                              "push_not_before": future,
                              "push_refusal_reason": "codex_capacity"}))
    q.enqueue(TaskRequest(task_id="pane", task_type="implement", description="d",
                          branch="b-pane", context={
                              "push_not_before": future,
                              "push_refusal_reason": "pane_not_agent_shell"}))
    # The pane's refusal is not a provider delay, so an independent consumer
    # may take it. The capacity task remains unavailable to both poll paths.
    got = q.dequeue(agent="codex", role="implementer", claimed_via="mcp")
    assert got is not None and got.task_id == "pane"
    assert q.dequeue(agent="codex", role="implementer", claimed_via="http_poll") is None


def test_u_581_discuss_claims_honor_capacity_but_not_pane_backoff(tmp_db):
    q = TaskQueue(tmp_db)
    future = time.time() + 600
    q.enqueue(TaskRequest(task_id="discuss-cap", task_type="discuss", description="d",
                          branch="b-cap", context={
                              "agent": "codex", "push_not_before": future,
                              "push_refusal_reason": "codex_capacity"}))
    q.enqueue(TaskRequest(task_id="discuss-pane", task_type="discuss", description="d",
                          branch="b-pane", context={
                              "agent": "codex", "push_not_before": future,
                              "push_refusal_reason": "pane_not_agent_shell"}))
    got = q.dequeue_discuss_for_agent("codex", claimed_via="dispatcher")
    assert got is not None and got.task_id == "discuss-pane"
    assert q.dequeue_discuss_for_agent("codex", claimed_via="mcp") is None


# ── 60-minute blocked event ──────────────────────────────────────────────

def test_u_581_blocked_event_fires_once_after_60_min_and_keeps_retrying(tmp_db):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="blk", task_type="implement", description="d", branch="b-blk"))

    def refuse():
        q.patch_context("blk", {"push_not_before": 0})
        assert q.dequeue(role="implementer").task_id == "blk"
        return q.defer_provider_capacity("blk", delay_s=0, blocked_after_s=3600,
                                         provider_tag="codex_capacity")

    first = refuse()
    assert first["count"] == 1 and not first["blocked"]
    assert _events(tmp_db, "blk", "provider_capacity_blocked") == []
    # 61 minutes of continuous refusals later…
    q.patch_context("blk", {"provider_capacity_since": time.time() - 3660})
    second = refuse()
    assert second["blocked"] and second["count"] == 2
    third = refuse()
    assert not third["blocked"] and third["count"] == 3     # once, not every time
    blocked = _events(tmp_db, "blk", "provider_capacity_blocked")
    assert len(blocked) == 1
    assert blocked[0]["waste_reason"] == PROVIDER_CAPACITY and blocked[0]["blocked_for_s"] >= 3600
    assert q.get_task_status("blk") == "pending"                  # still retrying


def test_u_581_capacity_keys_do_not_change_the_receipt_payload_hash():
    from agent_crew.cea.signed_receipt import payload_hash
    base = dict(task_type="implement", branch="b", description="d")
    assert payload_hash(**base, context={"x": 1}) == payload_hash(**base, context={
        "x": 1, "push_not_before": 1.0, "push_refusal_reason": "codex_capacity",
        "provider_capacity_count": 3, "provider_capacity_since": 1.0,
        "provider_capacity_blocked_at": 2.0})


# ── CEA enforcement: re-dispatch after a spent receipt (codex r1 of 1210a4a) ──

@pytest.fixture
def enforcing_codex_queues(monkeypatch):
    """s4b's ``enforcing_queues`` harness (every queue, the server's included,
    runs ``mode=test`` on wired providers and reads no production input), with
    codex as the bound implementer like this crew, and the default
    one-attempt receipt budget."""
    import types

    from agent_crew.cea import wiring as cea_wiring
    from agent_crew.cea.engine import DEFAULT_ROLE_AGENTS, EngineConfig
    from tests.unit.test_sev0_cea_s2c_writer_callsites import WIRED

    original = TaskQueue.__init__
    agents = {**DEFAULT_ROLE_AGENTS, "implementer": "codex"}

    def patched(self, db_path, **kw):
        kw["cea_config"] = EngineConfig(mode="test", role_agents=agents)
        kw["cea_providers"] = dict(WIRED)
        original(self, db_path, **kw)

    monkeypatch.setattr(TaskQueue, "__init__", patched)
    monkeypatch.setattr(cea_wiring, "install_from_env", lambda *a, **k: types.SimpleNamespace(
        providers=dict(WIRED), authority=None, mode="test", statuses=()))


def test_u_581_capacity_redispatches_under_cea_enforcement(tmp_path, enforcing_codex_queues):
    """Under ``mode=test`` the default one-attempt receipt is spent by the
    first capacity refusal and §8 supersedes it. The work must still come back
    — through admission, as a successor with its own receipt — and complete
    with every gate (claim, dispatch nonce, /start, result) verifying it."""
    import sqlite3

    from agent_crew.cea import store as receipt_store
    from tests.unit.test_sev0_cea_s2c_writer_callsites import admitted

    db = str(tmp_path / "enf.db")
    TaskQueue(db)
    spawned: list[str] = []
    started: list[dict] = []

    def _in_flight():
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT task_id, receipt_id FROM tasks "
                               "WHERE status = 'in_progress'").fetchone()
            nonce = conn.execute(
                "SELECT nonce FROM dispatch_nonces WHERE receipt_id = ? AND used_at IS NULL "
                "ORDER BY issued_at DESC LIMIT 1", (row["receipt_id"],)).fetchone()
            return row["task_id"], nonce["nonce"]
        finally:
            conn.close()

    async def fake_subprocess(*args, **kwargs):
        task_id, nonce = _in_flight()
        spawned.append(task_id)
        proc = MagicMock(kill=MagicMock())
        if len(spawned) < 3:
            kwargs["stdout"].write(_CAPACITY_LOG)
            kwargs["stdout"].flush()
            proc.returncode = 1
        else:
            q = TaskQueue(db)
            started.append(q.start_execution(task_id, nonce, presenter="codex"))
            q.submit_result(task_id, TaskResult(task_id=task_id, status="completed",
                                                summary="done"),
                            nonce=nonce, presenter="codex")
            proc.returncode = 0
        from tests.dispatch_stdin import CapturedStdin
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=proc.returncode)
        return proc

    with patch.dict(os.environ, {"AGENT_CREW_DISPATCHER": "1",
                                 "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
                                 "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1",
                                 "AGENT_CREW_CAPACITY_BACKOFF_S": "0.1",
                                 "AGENT_CREW_CAPACITY_JITTER": "0"}), \
            patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess), \
            patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
        app = create_app(db_path=db, pane_map={}, port=8106, state_path=_state(tmp_path),
                         watchdog_disabled=True, anomaly_disabled=True)
        with TestClient(app) as client:
            r = client.post("/tasks", json={
                "task_id": "t-enf", "task_type": "implement", "description": "add a --json flag",
                "branch": "main", "priority": 3, "project": "agent_crew",
                "context": admitted()})
            assert r.status_code in (200, 201), r.text
            deadline = time.time() + 15
            while time.time() < deadline and not started:
                time.sleep(0.05)
            time.sleep(0.2)

    q = TaskQueue(db)
    assert spawned == ["t-enf", "retry-t-enf-a1", "retry-t-enf-a2"], spawned   # flat ids
    assert started and started[0]["go"] is True, started
    assert q.get_task_status("retry-t-enf-a2") == "completed"
    # the spent rows are cancelled, never failed, and never re-claimed
    assert q.get_task_status("t-enf") == "cancelled"
    assert q.get_task_status("retry-t-enf-a1") == "cancelled"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        states = {}
        for tid in spawned:
            rid = conn.execute("SELECT receipt_id FROM tasks WHERE task_id = ?",
                               (tid,)).fetchone()["receipt_id"]
            states[tid] = receipt_store.current_receipt(conn, rid)["state"]
    finally:
        conn.close()
    # one receipt per admission, none re-entered: SUPERSEDED, then CONSUMED
    assert states == {"t-enf": "SUPERSEDED", "retry-t-enf-a1": "SUPERSEDED",
                      "retry-t-enf-a2": "CONSUMED"}, states
    # each spent row says why (infra waste), the streak carries across admissions
    for tid, n in (("t-enf", 1), ("retry-t-enf-a1", 2)):
        ev = _events(db, tid, "provider_capacity_readmit")
        assert len(ev) == 1 and ev[0]["waste_reason"] == PROVIDER_CAPACITY
        assert ev[0]["capacity_refusals"] == n
    ctx = q.get_task_context("retry-t-enf-a2")
    assert ctx["original_task_id"] == "retry-t-enf-a1" and "retry_attempt" not in ctx
    assert ctx["provider_capacity_root"] == "t-enf"
    # same work (P4): every admission in the streak anchors on the root
    from agent_crew.queue import _cea_lineage_root_task_id
    assert _cea_lineage_root_task_id("retry-t-enf-a2", ctx) == "t-enf"


@pytest.mark.parametrize("task_type", ["review", "test"])
def test_u_581_capacity_successor_can_replace_its_active_review_target(
        tmp_path, enforcing_codex_queues, task_type):
    """The duplicate-target guard must ignore only the trusted active parent."""
    from agent_crew.queue import (AdmissionRefused,
                                  _CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    from agent_crew.pipeline import successor_context
    from tests.unit.test_sev0_cea_s2c_writer_callsites import admitted

    q = TaskQueue(str(tmp_path / "capacity-review.db"))
    parent = TaskRequest(
        task_id="review-parent", task_type=task_type, description="Review PR #581",
        branch="feature/581", project="agent_crew",
        context=admitted({"pr_number": 581, "reviewed_sha": "a" * 40}),
    )
    q.enqueue(parent)
    claimed = q.dequeue(agent="codex" if task_type == "review" else "script",
                        role="reviewer" if task_type == "review" else "tester")
    assert claimed is not None and claimed.task_id == parent.task_id
    ctx = successor_context(q.get_task_context(parent.task_id))
    ctx.update({"original_task_id": parent.task_id, "retry_of": parent.task_id,
                "provider_capacity_root": parent.task_id,
                "push_refusal_reason": "codex_capacity",
                "provider_capacity_count": 1})
    successor = TaskRequest(
        task_id="retry-review-parent-a1", task_type=task_type,
        description=parent.description, branch=parent.branch,
        project=parent.project, context=ctx,
    )
    # Caller-provided lineage does not grant a duplicate-target exemption.
    with pytest.raises(AdmissionRefused):
        q.enqueue(successor, ingress="retry.failed_task")
    cap = q.defer_provider_capacity(parent.task_id, delay_s=0, blocked_after_s=3600)
    assert cap and cap["readmit"]
    successor.context["provider_capacity_since"] = cap["since"]
    assert q.enqueue(successor, ingress="retry.failed_task", _source_parent_task_id=parent.task_id,
                     _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE) == successor.task_id
    assert q.get_task_status(parent.task_id) == "in_progress"
    assert q.get_task_status(successor.task_id) == "pending"


@pytest.mark.parametrize("task_type,agent,role", [
    ("review", "codex", "reviewer"), ("test", "gemini", "tester"),
])
def test_u_581_capacity_review_readmission_claims_with_signed_receipt(
        tmp_path, monkeypatch, task_type, agent, role):
    """A replacement review/test passes real admission and signed claim gates."""
    import sqlite3
    from types import SimpleNamespace

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from agent_crew.cea import signed_receipt, store as receipt_store
    from agent_crew.cea.auth import AdapterIdentity, StaticTokenAuthenticator
    from agent_crew.cea.broker import Broker, BROKER_TREE_USER_WRITABLE
    from agent_crew.cea.engine import AuthorizationEngine, EngineConfig
    from agent_crew.cea.intent import CallerProvenance
    from agent_crew.cea.service import encode_intent
    from agent_crew.pipeline import successor_context
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE, intent_for_task
    from tests.unit.test_sev0_cea_s2c_writer_callsites import WIRED, admitted

    key = Ed25519PrivateKey.generate()
    private_path = tmp_path / "signing.key"
    private_path.write_bytes(key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
        serialization.NoEncryption()))
    build_path = tmp_path / "SRC_COMMIT"
    build_path.write_text("test-build")
    monkeypatch.setenv("AGENT_CREW_CEA_RECEIPT_SIGNING_KEY_FILE", str(private_path))
    monkeypatch.setenv("AGENT_CREW_AUTHZ_SRC_COMMIT_PATH", str(build_path))
    monkeypatch.setattr(signed_receipt, "load_public", lambda path: key.public_key())
    config = EngineConfig(mode="enforce",
                          enforce_codes=frozenset({"RUNTIME_STATE_FORBIDS"}))
    q = TaskQueue(str(tmp_path / "signed-capacity.db"),
                  cea_config=config, cea_providers=dict(WIRED))
    def resign_lifecycle(receipt):
        binding = receipt["provenance"]["signed_dispatch"]
        return signed_receipt.sign(
            receipt, key, payload=binding["payload_hash"], build_commit="test-build")

    # In production the broker owns lifecycle signing. The local test engine
    # otherwise replaces the broker signature with its own HMAC on transition.
    monkeypatch.setattr(q.cea_engine(), "_resign", resign_lifecycle)
    monkeypatch.setattr(q.cea_engine("agent_crew"), "_resign", resign_lifecycle)
    broker = Broker(str(tmp_path / "socket"), degraded=True,
                    client_uids=(os.geteuid(),), integrity_paths=(str(tmp_path),),
                    decision_engine=AuthorizationEngine(
                        config=EngineConfig(mode="enforce",
                                            fallback_reason=BROKER_TREE_USER_WRITABLE),
                        **WIRED), connect=q._connect,
                    authenticator=StaticTokenAuthenticator({"test-token": AdapterIdentity(
                        "test", CallerProvenance.DIRECT)}))

    def authorize(item, *, context=None, retry=False, **kwargs):
        reply = broker._authorize(encode_intent(
            intent_for_task(item, context=context), "test-token", retry=retry))
        assert "receipt" in reply, reply
        return SimpleNamespace(receipt=reply["receipt"])

    monkeypatch.setattr(q, "authorize_task", authorize)
    parent = TaskRequest(
        task_id="signed-parent", task_type=task_type,
        description="Review PR #581", branch="feature/581", project="agent_crew",
        context=admitted({"pr_number": 581, "reviewed_sha": "a" * 40}),
    )
    q.enqueue(parent)
    with sqlite3.connect(q.db_path) as conn:
        conn.row_factory = sqlite3.Row
        initial_row = conn.execute("SELECT * FROM tasks WHERE task_id=?",
                                   (parent.task_id,)).fetchone()
        initial_receipt = receipt_store.current_receipt(conn, initial_row["receipt_id"])
    initial_payload = signed_receipt.payload_hash(
        task_type=initial_row["task_type"], branch=initial_row["branch"],
        description=initial_row["description"], context=json.loads(initial_row["context"]))
    assert signed_receipt.verify_signature(initial_receipt, key.public_key())
    assert initial_receipt["provenance"]["signed_dispatch"]["payload_hash"] == initial_payload
    assert q.dequeue(agent=agent, role=role).task_id == parent.task_id
    cap = q.defer_provider_capacity(parent.task_id, delay_s=0,
                                    blocked_after_s=3600)
    assert cap is not None and cap["readmit"] is True
    ctx = successor_context(q.get_task_context(parent.task_id))
    ctx.update({"original_task_id": parent.task_id, "retry_of": parent.task_id,
                "provider_capacity_root": parent.task_id,
                "push_refusal_reason": "codex_capacity",
                "push_not_before": 0,
                "provider_capacity_count": cap["count"],
                "provider_capacity_since": cap["since"]})
    successor = TaskRequest(
        task_id="retry-signed-parent-a1", task_type=task_type,
        description=parent.description, branch=parent.branch,
        project=parent.project, context=ctx)
    q.enqueue(successor, ingress="retry.failed_task", _source_parent_task_id=parent.task_id,
              _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    q.cancel(parent.task_id, reason="capacity readmitted", expected_status="in_progress")
    with sqlite3.connect(q.db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM tasks WHERE task_id=?",
                           (successor.task_id,)).fetchone()
        receipt = receipt_store.current_receipt(conn, row["receipt_id"])
    verified, _nonce = signed_receipt.verify(
        receipt, key.public_key(), task_id=successor.task_id,
        receipt_id=row["receipt_id"], enforce_codes=config.enforce_codes,
        payload=signed_receipt.payload_hash(
            task_type=row["task_type"], branch=row["branch"],
            description=row["description"], context=json.loads(row["context"])))
    assert verified and _nonce
    assert q.dequeue(agent=agent, role=role).task_id == successor.task_id
    assert q.record_prepared_review_base(
        successor.task_id, {"reviewed_sha": "a" * 40}) is True
