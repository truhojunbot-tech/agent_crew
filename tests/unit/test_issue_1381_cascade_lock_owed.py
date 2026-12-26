"""#1381: a successor lost to a SQLite lock stays owed until it exists."""

import sqlite3

from fastapi.testclient import TestClient
import pytest

from agent_crew import pause
from agent_crew.pipeline import MISSING_IMPLEMENT_REF_DETAIL, _record_successor_refused
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_816_cascade_lock import _cascade, _parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "global-pause.json"))
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **k: True)
    monkeypatch.setattr("agent_crew.github.post_pr_comment", lambda *a, **k: True)
    monkeypatch.setattr("agent_crew.notify.notify_telegram", lambda message: True)
    project_dir = tmp_path / "agent_crew"
    project_dir.mkdir()
    return TaskQueue(str(project_dir / "tasks.db"))


def _locked_cascade(queue, monkeypatch, stage):
    parent = _parent(queue, stage)
    assert queue.outbox_get(parent)["state"] == "applied"

    def locked(task, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue", locked)
        assert _cascade(queue, stage, parent, coordinator_notify_fn=lambda m: True) is None
    return parent, queue.get_task(parent).context["cascade_enqueue_failure"]


def _replay(queue):
    app = create_app(queue._db_path, project="agent_crew", pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
                     coordinator_notify_fn=lambda m: True)
    with TestClient(app) as client:  # startup also drains the outbox once
        return client.post("/admin/replay-suppressed").json()


def _others(queue, parent):
    return [task.task_id for task in queue.list_tasks() if task.task_id != parent]


@pytest.mark.parametrize("stage", ["review", "fix", "test"])
def test_locked_successor_is_created_once_after_lock_clears(env, monkeypatch, stage):
    queue = env
    parent, failure = _locked_cascade(queue, monkeypatch, stage)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "pending"  # still owed

    _replay(queue)
    assert _others(queue, parent) == [failure["successor_task_id"]]
    assert queue.outbox_get(parent)["state"] == "applied"
    _replay(queue)
    assert _others(queue, parent) == [failure["successor_task_id"]]


def test_lock_still_held_on_replay_keeps_successor_owed(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "review")
    monkeypatch.setattr(TaskQueue, "enqueue", lambda self, task, *a, **k: (_ for _ in ()).throw(
        sqlite3.OperationalError("database is locked")))
    _replay(queue)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "pending"


@pytest.mark.parametrize("stage", ["review", "fix", "test"])
def test_hand_created_successor_is_not_duplicated(env, monkeypatch, stage):
    queue = env
    parent, failure = _locked_cascade(queue, monkeypatch, stage)
    successor = failure["successor_task_id"]
    queue.enqueue(TaskRequest(task_id=successor, task_type="review", description="by hand",
                              branch="agent/816-cascade-lock", project="agent_crew"))
    calls = []
    real = TaskQueue.enqueue
    monkeypatch.setattr(TaskQueue, "enqueue",
                        lambda self, task, *a, **k: calls.append(task.task_id) or real(self, task, *a, **k))
    _replay(queue)
    assert calls == []
    assert _others(queue, parent) == [successor]
    assert queue.outbox_get(parent)["state"] == "applied"


def test_cancelled_parent_is_not_redriven(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "fix")
    conn = sqlite3.connect(queue._db_path)
    conn.execute("UPDATE tasks SET status='cancelled' WHERE task_id=?", (parent,))
    conn.commit()
    conn.close()
    _replay(queue)
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] == "expired"


def test_superseded_parent_is_not_redriven(env, monkeypatch):
    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "test")
    queue.enqueue(TaskRequest(task_id="review-1381-newer", task_type="review",
                              description="newer head", branch="agent/816-cascade-lock",
                              project="agent_crew", context={"superseded_review": parent}))
    _replay(queue)
    assert _others(queue, parent) == ["review-1381-newer"]
    assert queue.outbox_get(parent)["state"] == "expired"


def test_locked_refusal_record_reopens_outbox(env, monkeypatch):
    queue = env
    parent = _parent(queue, "review")

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "record_successor_refusal", locked)
        _record_successor_refused(queue, parent, "admission:test", "detail",
                                  coordinator_notify_fn=lambda m: True)
    assert queue.outbox_get(parent)["state"] == "pending"


def test_non_lock_failure_does_not_reopen(env, monkeypatch):
    queue = env
    parent = _parent(queue, "review")

    def broken(task, *args, **kwargs):
        raise sqlite3.OperationalError("no such table: tasks")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue", broken)
        assert _cascade(queue, "review", parent, coordinator_notify_fn=lambda m: True) is None
    assert queue.outbox_get(parent)["state"] == "applied"


def _impl_result(task_id, **extra):
    return {"task_id": task_id, "status": "completed", "summary": "implemented the change",
            "branch": "feature", "commit": "b" * 40, "pr_number": 1381, **extra}


def test_real_writer_lock_through_every_write_keeps_successor_owed(
        env, tmp_path, monkeypatch):
    """Review finding 1: a lock held across the whole cascade loses no successor."""
    import time

    from agent_crew import server
    from tests.dispatch_provenance import record_dispatch_provenance

    queue = env
    db = queue._db_path
    queue.enqueue(TaskRequest(task_id="impl-1381-real-lock", task_type="implement",
                              description="change", branch="feature", project="agent_crew",
                              context={"repo": "owner/repo", "risk_tier": 1}))
    record_dispatch_provenance(queue, "impl-1381-real-lock")
    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (True, "verified"))
    monkeypatch.setattr(server, "dispatch_base_absent_hold", lambda *a, **k: None)
    real_connect = TaskQueue._connect

    def short_busy(self):  # a 25 ms busy wait, so the held lock defeats every retry
        conn = real_connect(self)
        conn.execute("PRAGMA busy_timeout=25")
        return conn

    monkeypatch.setattr(TaskQueue, "_connect", short_busy)
    holder = []
    real_review = server._pipeline_auto_enqueue_review

    def lock_then_review(*args, **kwargs):
        writer = sqlite3.connect(db, timeout=0, check_same_thread=False)
        writer.execute("BEGIN IMMEDIATE")  # held until after the POST returns
        holder.append(writer)
        return real_review(*args, **kwargs)

    monkeypatch.setattr(server, "_pipeline_auto_enqueue_review", lock_then_review)
    app = create_app(db, project="agent_crew", pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
                     coordinator_notify_fn=lambda m: True)
    with TestClient(app, raise_server_exceptions=False) as client:
        client.post("/tasks/impl-1381-real-lock/result", json=_impl_result("impl-1381-real-lock"))
    assert len(holder) == 1
    holder[0].rollback()
    holder[0].close()
    monkeypatch.setattr(server, "_pipeline_auto_enqueue_review", real_review)
    parent = "impl-1381-real-lock"
    assert _others(queue, parent) == []
    row = queue.outbox_get(parent)
    assert row["state"] in ("pending", "replaying")  # owed, never applied
    assert "cascade_enqueue_failure" not in queue.get_task(parent).context  # marker was locked out

    if row["state"] == "replaying":  # the default TTL, nowhere near expiry
        assert row["lease_expires_at"] - time.time() > TaskQueue.CASCADE_LEASE_TTL - 60
    first = _replay(queue)  # the first watchdog tick, at the default TTL
    successors = _others(queue, parent)
    assert len(successors) == 1, (first, successors)
    assert queue.get_task(successors[0]).task_type == "review"
    assert queue.outbox_get(parent)["state"] == "applied"
    _replay(queue)
    assert _others(queue, parent) == successors


def test_live_cascade_marks_its_lease_applied(env, monkeypatch):
    from agent_crew import server
    from tests.dispatch_provenance import record_dispatch_provenance

    queue = env
    queue.enqueue(TaskRequest(task_id="impl-1381-ok", task_type="implement",
                              description="change", branch="feature", project="agent_crew",
                              context={"repo": "owner/repo", "risk_tier": 1}))
    record_dispatch_provenance(queue, "impl-1381-ok")
    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (True, "verified"))
    monkeypatch.setattr(server, "dispatch_base_absent_hold", lambda *a, **k: None)
    app = create_app(queue._db_path, project="agent_crew", pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
                     coordinator_notify_fn=lambda m: True)
    with TestClient(app) as client:
        assert client.post("/tasks/impl-1381-ok/result",
                           json=_impl_result("impl-1381-ok")).status_code == 200
    assert len(_others(queue, "impl-1381-ok")) == 1
    assert queue.outbox_get("impl-1381-ok")["state"] == "applied"


from tests.unit.test_no_artifact_missing_ref import (  # noqa: E402
    BASE as _BASE, NEW as _NEW, _git, hermetic_cea)  # noqa: F401 — fixture


def test_replay_resumes_accepted_cascade_under_cea_enforce(tmp_path, monkeypatch, hermetic_cea):
    """Review finding 2: the parent's receipt is consumed; replay must not resubmit it."""
    from tests.unit.test_sev0_cea_s2c_writer_callsites import admitted

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "global-pause.json"))
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "open")
    monkeypatch.setattr("agent_crew.pipeline.subprocess.run", _git)
    monkeypatch.setattr("agent_crew.pipeline.pr_is_actionable", lambda *_a, **_k: (True, "open"))
    worktree = tmp_path / "worktree"
    (worktree / ".git").mkdir(parents=True)
    db = str(tmp_path / "tasks.db")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "test")   # admit with a verdict (#818)
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest("impl-1381-cea", "implement", "change", branch="main",
                              project="demo", context=admitted({
                                  "worktree_base_sha": _BASE, "base_branch": "main",
                                  "crew_run_branch": False})))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE__DEMO", "enforce")
    app = create_app(db, worktree_map={"implementer": str(worktree)},
                     watchdog_disabled=True, anomaly_disabled=True,
                     push_fn=lambda *_a, **_k: None, coordinator_notify_fn=lambda m: True)
    review_calls = []
    real = TaskQueue.enqueue

    def locked(self, task, *args, **kwargs):
        review_calls.append(task.task_id)
        raise sqlite3.OperationalError("database is locked")

    with TestClient(app) as client:
        claim = client.get("/tasks/next", params={"role": "implementer", "agent": "claude"})
        nonce = claim.json()["dispatch_nonce"]
        assert client.post("/tasks/impl-1381-cea/start",
                           json={"nonce": nonce, "presenter": "claude"}).json()["go"] is True
        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "enqueue", locked)
            posted = client.post("/tasks/impl-1381-cea/result", json={
                "task_id": "impl-1381-cea", "status": "completed", "summary": "done",
                "branch": "feature", "commit": _NEW, "pr_number": 5806,
                "executor_binding": {"nonce": nonce, "presenter": "claude"}})
        assert posted.status_code == 200, posted.text
        assert review_calls, "the review enqueue was never attempted"
        owed = review_calls[-1]
        assert queue.outbox_get("impl-1381-cea")["state"] == "pending"
        attempts = []
        monkeypatch.setattr(TaskQueue, "enqueue", lambda self, task, *a, **k: (
            attempts.append(task.task_id) or real(self, task, *a, **k)))
        replay = client.post("/admin/replay-suppressed").json()
    assert replay["replayed"] == ["impl-1381-cea"], replay
    assert replay["pending_remaining"] == 0
    assert owed in attempts  # resumed through the live child admission, not resubmitted
    assert queue.outbox_get("impl-1381-cea")["state"] == "applied"
    assert queue.get_task("impl-1381-cea").status == "completed"


# ── round 2: every cascade path keeps a lock-owed successor (fix-1381-xr1) ──


def _short_busy(monkeypatch):
    """A 25 ms busy wait, so a held writer defeats every retry (default TTL)."""
    real_connect = TaskQueue._connect

    def short_busy(self):
        conn = real_connect(self)
        conn.execute("PRAGMA busy_timeout=25")
        return conn

    monkeypatch.setattr(TaskQueue, "_connect", short_busy)


def _hold_writer_during(monkeypatch, target, name, db):
    """Take a real writer lock on entry to ``target.name``; held until release()."""
    holder, real = [], getattr(target, name)

    def lock_then_call(*args, **kwargs):
        if not holder:
            writer = sqlite3.connect(db, timeout=0, check_same_thread=False)
            writer.execute("BEGIN IMMEDIATE")
            holder.append(writer)
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, lock_then_call)

    def release():
        monkeypatch.setattr(target, name, real)
        for writer in holder:
            writer.rollback()
            writer.close()
        return len(holder)

    return release


def _wait_for_lease(queue, parent):
    """Wait out a test's own short pin; never the default cascade TTL."""
    import time

    deadline = time.time() + 30
    while time.time() < deadline:
        row = queue.outbox_get(parent)
        if row["state"] != "replaying" or (row["lease_expires_at"] or 0) < time.time():
            return
        time.sleep(0.2)


def _app(queue):
    return create_app(queue._db_path, project="agent_crew", pane_map={}, worktree_map={},
                      watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
                      coordinator_notify_fn=lambda m: True)


def _assert_recovers_one(queue, parent, task_type):
    first = _replay(queue)  # the first tick: no clock advance, default TTL
    successors = _others(queue, parent)
    assert len(successors) == 1, (first, successors)
    assert queue.get_task(successors[0]).task_type == task_type
    assert queue.outbox_get(parent)["state"] == "applied"
    _replay(queue)
    assert _others(queue, parent) == successors


def test_replay_under_real_writer_lock_keeps_successor_owed(env, monkeypatch):
    """Finding 1: the replay owner must read its own cascade's lock flag."""
    from agent_crew import server

    queue = env
    parent, _ = _locked_cascade(queue, monkeypatch, "review")
    assert queue.outbox_get(parent)["state"] == "pending"
    _short_busy(monkeypatch)
    # A short pin keeps the startup drain off the row, so only the replay
    # below runs, and it runs under the writer lock.
    assert queue.outbox_claim(parent, "pin", ttl=1.0)
    with TestClient(_app(queue), raise_server_exceptions=False) as client:
        _wait_for_lease(queue, parent)
        release = _hold_writer_during(monkeypatch, server, "_pipeline_auto_enqueue_review",
                                      queue._db_path)
        replay = client.post("/admin/replay-suppressed")
        assert release() == 1
    assert replay.json()["replayed"] == [], replay.text
    assert _others(queue, parent) == []
    assert queue.outbox_get(parent)["state"] in ("pending", "replaying")  # owed

    _assert_recovers_one(queue, parent, "review")


def test_resend_correction_under_real_writer_lock_keeps_review_owed(env, monkeypatch):
    """Finding 2: a corrected completion replaces the failure outbox payload."""
    from agent_crew import server
    from tests.dispatch_provenance import record_dispatch_provenance

    queue = env
    parent = "impl-1381-resend"
    queue.enqueue(TaskRequest(task_id=parent, task_type="implement", description="change",
                              branch="feature", project="agent_crew",
                              context={"repo": "owner/repo", "risk_tier": 1,
                                       "worktree_base_sha": "a" * 40}))
    record_dispatch_provenance(queue, parent)
    monkeypatch.setattr(server, "dispatch_base_absent_hold", lambda *a, **k: None)
    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (
        False, MISSING_IMPLEMENT_REF_DETAIL))
    with TestClient(_app(queue)) as client:
        held = client.post(f"/tasks/{parent}/result", json={
            "task_id": parent, "status": "completed", "summary": "implemented the change"})
        assert held.json().get("held") == "no_artifact", held.text
    assert queue.outbox_get(parent)["state"] == "applied"  # the failure, applied

    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (True, "verified"))
    _short_busy(monkeypatch)
    release = _hold_writer_during(monkeypatch, server, "_pipeline_auto_enqueue_review",
                                  queue._db_path)
    with TestClient(_app(queue), raise_server_exceptions=False) as client:
        client.post(f"/tasks/{parent}/result", json=_impl_result(parent))
        assert release() == 1
    assert queue.get_task(parent).status == "completed"
    assert _others(queue, parent) == []
    row = queue.outbox_get(parent)
    assert row["state"] in ("pending", "replaying")
    assert '"completed"' in row["result_json"]  # the correction, not the failure

    _assert_recovers_one(queue, parent, "review")


def test_mcp_review_under_real_writer_lock_keeps_fix_owed(env, monkeypatch):
    """Finding 3: MCP takes the same recoverable lease as HTTP."""
    import asyncio
    import time

    from agent_crew import mcp_server, pipeline
    from tests.dispatch_provenance import record_dispatch_provenance

    queue = env
    parent = "review-1381-mcp"
    queue.enqueue(TaskRequest(task_id=parent, task_type="review", description="review",
                              branch="agent/816-cascade-lock", project="agent_crew",
                              context={"pr_number": 999816, "repo": "owner/repo",
                                       "risk_tier": 1}))
    queue.dequeue(role="reviewer")
    record_dispatch_provenance(queue, parent)
    _short_busy(monkeypatch)
    mcp = mcp_server.build_mcp_server(queue._db_path)
    fn = mcp._tool_manager._tools["submit_result"].fn
    release = _hold_writer_during(monkeypatch, mcp_server, "auto_enqueue_fix", queue._db_path)
    kwargs = dict(task_id=parent, status="completed", verdict="request_changes",
                  summary="request_changes: the successor lease is lost under a lock",
                  findings=["high src/agent_crew/mcp_server.py:409 - lease the fix"],
                  pr_number=999816)
    monkeypatch.setattr(pipeline, "LEASE_RELEASE_RETRY_S", 0.05)
    out = asyncio.run(fn(**kwargs)) if asyncio.iscoroutinefunction(fn) else fn(**kwargs)
    # MCP is its own stdio process: the server's replay never sees its
    # in-process abandoned set, so only the background release can help.
    pipeline._ABANDONED_CASCADE_LEASES.clear()
    assert release() == 1
    assert out.get("acknowledged") is True, out
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            if queue.outbox_get(parent)["state"] == "pending":
                break
        except sqlite3.OperationalError:  # the releaser's commit vs a 25 ms busy wait
            pass
        time.sleep(0.05)
    assert queue.outbox_get(parent)["state"] == "pending"  # released, never applied
    assert _others(queue, parent) == []

    _assert_recovers_one(queue, parent, "implement")


# ── round 3: overlapping owners and the one-tick deadline (fix-1381-xr2) ──


def _pause_finish(monkeypatch, parent):
    """Block the first live finish_cascade_lease for ``parent`` until go is set."""
    import threading

    from agent_crew import server

    entered, go, real = threading.Event(), threading.Event(), server._finish_cascade_lease
    calls = []

    def paused(queue, task_id, owner, *args, **kwargs):
        calls.append(owner)
        if task_id == parent and len(calls) == 1:
            entered.set()
            assert go.wait(30)
        return real(queue, task_id, owner, *args, **kwargs)

    monkeypatch.setattr(server, "_finish_cascade_lease", paused)
    return entered, go, calls


def _impl_parent(queue, monkeypatch, parent):
    from agent_crew import server
    from tests.dispatch_provenance import record_dispatch_provenance

    queue.enqueue(TaskRequest(task_id=parent, task_type="implement", description="change",
                              branch="feature", project="agent_crew",
                              context={"repo": "owner/repo", "risk_tier": 1}))
    record_dispatch_provenance(queue, parent)
    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (True, "verified"))
    monkeypatch.setattr(server, "dispatch_base_absent_hold", lambda *a, **k: None)


def _reviews(queue, parent):
    return [t.task_id for t in queue.list_tasks()
            if t.task_id != parent and t.task_type == "review"]


def test_overlapping_correction_takes_the_lease_from_a_live_failure_owner(env, monkeypatch):
    """xr2 finding 1: a failure owner still running cannot discard the correction."""
    import threading

    from agent_crew import server

    queue = env
    parent = "impl-1381-overlap"
    _impl_parent(queue, monkeypatch, parent)
    entered, go, calls = _pause_finish(monkeypatch, parent)
    _short_busy(monkeypatch)
    responses = {}
    with TestClient(_app(queue), raise_server_exceptions=False) as client:
        failing = threading.Thread(target=lambda: responses.__setitem__(
            "failed", client.post(f"/tasks/{parent}/result", json={
                "task_id": parent, "status": "failed", "summary": "the build broke"})))
        failing.start()
        assert entered.wait(30), "the failure cascade never reached its lease finish"
        failure_owner = calls[0]
        assert queue.outbox_get(parent)["lease_owner"] == failure_owner  # live owner
        release = _hold_writer_during(monkeypatch, server, "_pipeline_auto_enqueue_review",
                                      queue._db_path)
        responses["completed"] = client.post(f"/tasks/{parent}/result",
                                             json=_impl_result(parent))
        assert release() == 1
        go.set()
        failing.join(30)
    assert responses["failed"].status_code == 200, responses["failed"].text
    assert responses["completed"].status_code == 200, responses["completed"].text
    assert queue.get_task(parent).status == "completed"
    row = queue.outbox_get(parent)
    assert '"completed"' in row["result_json"]  # the correction's payload
    assert row["lease_owner"] != failure_owner and row["state"] != "applied"
    assert _reviews(queue, parent) == []

    first = _replay(queue)  # the first tick, default TTL
    assert len(_reviews(queue, parent)) == 1, (first, queue.outbox_get(parent))
    assert queue.outbox_get(parent)["state"] == "applied"
    _replay(queue)
    assert len(_reviews(queue, parent)) == 1


def test_replay_never_steals_a_live_owners_lease(env, monkeypatch):
    """A lease whose owner is still running is not reclaimed before its TTL."""
    import threading

    queue = env
    parent = "impl-1381-live"
    _impl_parent(queue, monkeypatch, parent)
    entered, go, calls = _pause_finish(monkeypatch, parent)
    responses = {}
    with TestClient(_app(queue)) as client:
        posting = threading.Thread(target=lambda: responses.__setitem__(
            "post", client.post(f"/tasks/{parent}/result", json=_impl_result(parent))))
        posting.start()
        assert entered.wait(30)
        owner = calls[0]
        replay = client.post("/admin/replay-suppressed").json()
        assert replay["replayed"] == [], replay
        assert queue.outbox_get(parent)["lease_owner"] == owner
        assert queue.outbox_get(parent)["state"] == "replaying"
        go.set()
        posting.join(30)
    assert responses["post"].status_code == 200
    assert len(_reviews(queue, parent)) == 1
    assert queue.outbox_get(parent)["state"] == "applied"


# ── round 4: cancelled fallback must not hide a lock-owed review (#1381) ──


def test_has_successor_ignores_cancelled_fallback(env):
    """A cancelled original_task_id fallback never counts as a successor."""
    from tests.unit.test_late_result_one_chain import _prepare

    queue = _prepare(env._db_path, "pending")
    assert queue.has_successor("impl-root") is True

    assert queue.cancel("fallback-impl-root-d1") is True
    assert queue.has_successor("impl-root") is False

    queue.enqueue(TaskRequest(
        task_id="review-impl-root-r0", task_type="review",
        description="review", branch="feature",
        context={"prev_task_id": "impl-root"},
    ))
    assert queue.has_successor("impl-root") is True


def test_record_cascade_enqueue_failure_checks_intended_successor(env):
    """Only the intended successor suppresses lock recovery when named."""
    from agent_crew.pipeline import CASCADE_LOCK_OWED, record_cascade_enqueue_failure
    from agent_crew.protocol import TaskResult
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    queue = env
    parent = "impl-1381-intended"
    queue.enqueue(TaskRequest(
        task_id=parent, task_type="implement", description="change",
        branch="feature", project="agent_crew",
        context={"repo": "owner/repo", "risk_tier": 1,
                 "cascade_enqueue_failure": {
                     "reason": "database is locked",
                     "missing_step": "review",
                     "lineage_task_id": parent,
                     "lineage_root_task_id": parent,
                     "successor_task_id": f"review-{parent}-r0",
                 }},
    ))
    queue.submit_result(parent, TaskResult(
        task_id=parent, status="completed", summary="done", pr_number=1381))
    # Another original_task_id row exists (non-cancelled), but the intended
    # review successor does not.
    queue.enqueue(TaskRequest(
        task_id=f"retry-{parent}-a1", task_type="implement",
        description="earlier retry", branch="feature", project="agent_crew",
        context={"original_task_id": parent},
    ), _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)
    assert queue.has_successor(parent) is True
    assert queue.outbox_get(parent)["state"] == "applied"

    CASCADE_LOCK_OWED.set(False)
    record_cascade_enqueue_failure(
        queue, parent, "review",
        sqlite3.OperationalError("database is locked"),
        coordinator_notify_fn=lambda m: True,
    )
    assert CASCADE_LOCK_OWED.get() is True
    assert queue.outbox_get(parent)["state"] == "pending"

    # Once the intended successor exists, a later error does not reopen.
    queue.enqueue(TaskRequest(
        task_id=f"review-{parent}-r0", task_type="review",
        description="review", branch="feature", project="agent_crew",
        context={"prev_task_id": parent},
    ))
    claim = queue.outbox_claim(parent, "owner-check")
    assert claim and queue.outbox_mark_applied(parent, "owner-check")
    CASCADE_LOCK_OWED.set(False)
    record_cascade_enqueue_failure(
        queue, parent, "review",
        sqlite3.OperationalError("database is locked"),
        coordinator_notify_fn=lambda m: True,
    )
    assert CASCADE_LOCK_OWED.get() is False
    assert queue.outbox_get(parent)["state"] == "applied"


@pytest.mark.parametrize("release_point", ["after_enqueue_attempts", "before_lease_finish"])
def test_late_completion_with_cancelled_fallback_under_lock_keeps_review_owed(
        env, monkeypatch, release_point):
    """RC finding (8058795358): late completion cancelling a fallback under a
    real SQLite writer lock must keep its review owed until the first replay."""
    from agent_crew import server
    from tests.unit.test_late_result_one_chain import _prepare

    db = env._db_path
    queue = _prepare(db, "pending")
    queue.patch_context("impl-root", {"risk_tier": 1, "repo": "owner/repo"})
    monkeypatch.setattr(server, "verify_task_artifact", lambda *a, **k: (True, "verified"))
    monkeypatch.setattr(server, "dispatch_base_absent_hold", lambda *a, **k: None)
    _short_busy(monkeypatch)

    real_enqueue = TaskQueue.enqueue
    real_finish = server._finish_cascade_lease
    holder = []
    review_attempts = 0

    def release_holder():
        for writer in holder:
            writer.rollback()
            writer.close()
        holder.clear()

    def lock_review_enqueue(self, task, *args, **kwargs):
        nonlocal review_attempts
        if task.task_id == "review-impl-root-r0":
            review_attempts += 1
            if not holder:
                writer = sqlite3.connect(db, timeout=0, check_same_thread=False)
                writer.execute("BEGIN IMMEDIATE")
                holder.append(writer)
            try:
                return real_enqueue(self, task, *args, **kwargs)
            finally:
                if release_point == "after_enqueue_attempts" and review_attempts >= 3:
                    release_holder()
        return real_enqueue(self, task, *args, **kwargs)

    def finish_after_unlock(*args, **kwargs):
        if release_point == "before_lease_finish":
            release_holder()
        return real_finish(*args, **kwargs)

    monkeypatch.setattr(TaskQueue, "enqueue", lock_review_enqueue)
    monkeypatch.setattr(server, "_finish_cascade_lease", finish_after_unlock)
    app = create_app(db, watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=False, coordinator_notify_fn=lambda m: True)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/tasks/impl-root/result", json={
            "task_id": "impl-root", "status": "completed",
            "summary": "original finished", "branch": "feature",
            "commit": "b" * 40, "pr_number": 1381,
        })
    release_holder()
    monkeypatch.setattr(TaskQueue, "enqueue", real_enqueue)
    monkeypatch.setattr(server, "_finish_cascade_lease", real_finish)

    assert response.status_code == 200, response.text
    assert response.json().get("status") != "ignored_late_result", response.text
    assert review_attempts == 3
    assert queue.get_task_status("impl-root") == "completed"
    assert queue.get_task_status("fallback-impl-root-d1") == "cancelled"
    assert _reviews(queue, "impl-root") == []
    if release_point == "after_enqueue_attempts":
        marker = queue.get_task("impl-root").context.get("cascade_enqueue_failure")
        assert isinstance(marker, dict) and marker.get("successor_task_id") == "review-impl-root-r0"
    else:
        assert "cascade_enqueue_failure" not in queue.get_task("impl-root").context
    assert queue.outbox_get("impl-root")["state"] == "pending"

    replay_app = create_app(db, watchdog_disabled=True, anomaly_disabled=True,
                            identity_required=False, coordinator_notify_fn=lambda m: True)
    with TestClient(replay_app) as client:
        replay = client.post("/admin/replay-suppressed").json()
    assert replay["pending_remaining"] == 0, replay
    assert _reviews(queue, "impl-root") == ["review-impl-root-r0"]
    assert queue.outbox_get("impl-root")["state"] == "applied"
    with TestClient(replay_app) as client:
        client.post("/admin/replay-suppressed")
    assert _reviews(queue, "impl-root") == ["review-impl-root-r0"]
