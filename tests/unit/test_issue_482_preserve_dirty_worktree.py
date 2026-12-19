"""#482 — the post-task / orphan reset must not destroy uncommitted provider work.

2026-09-28 05:16Z, :8105: codex finished `impl-tok31-context-pack-shadow`
(67 tests passing) and hit its usage limit right before `git commit`. The task
failed with `exit_1`, the dispatcher's post-task reset ran `git checkout .` +
`git clean -fd`, and the change was gone — no stash, no dangling commit.

These tests use a REAL git worktree: the bug is what git does to the files,
so a mocked `subprocess.run` cannot show it.
"""

import asyncio
import json
import os
import shlex
import signal
import sqlite3
import subprocess

import pytest

from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import _stash_dirty_worktree


@pytest.fixture(autouse=True)
def _declared_base_branch(monkeypatch):
    """These #482 tests exercise WIP preservation on main."""
    monkeypatch.setenv("AGENT_CREW_MAIN_BRANCH", "main")


def _git(wt, *args) -> str:
    return subprocess.run(["git", "-C", str(wt), *args], check=True,
                          capture_output=True, text=True).stdout


def _repo(path):
    path.mkdir(exist_ok=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    (path / "app.py").write_text("x = 1\n")
    (path / "AGENTS.md").write_text("project agents\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    # Dispatcher prep now requires a fetchable declared base. These tests
    # exercise WIP preservation, so give the local repository its own origin.
    origin = path.parent / f"{path.name}-origin.git"
    _git(path.parent, "init", "-q", "--bare", str(origin))
    _git(path, "remote", "add", "origin", str(origin))
    _git(path, "push", "-q", "origin", "main")
    return path


def _dirty(wt):
    """What codex left behind: a tracked edit and a new, untracked test."""
    (wt / "app.py").write_text("x = 2  # shadow_enabled\n")
    (wt / "test_shadow.py").write_text("def test_it():\n    pass\n")


def _stashes(wt) -> list[str]:
    return [s for s in _git(wt, "stash", "list").splitlines() if s]


def _is_clean(wt) -> bool:
    return _git(wt, "status", "--porcelain", "--", ".", ":(exclude).claude/CLAUDE.md",
                ":(exclude)AGENTS.md", ":(exclude)GEMINI.md").strip() == ""


# ── the helper ────────────────────────────────────────────────────────


def test_dirty_worktree_is_stashed_with_the_task_id(tmp_path):
    wt = _repo(tmp_path / "wt")
    _dirty(wt)

    ref = _stash_dirty_worktree(str(wt), "impl-tok31")

    assert ref and ref == _git(wt, "rev-parse", "refs/stash").strip()
    assert _stashes(wt) == ["stash@{0}: On main: agent_crew wip impl-tok31"]
    assert _is_clean(wt)
    # Both the tracked edit and the untracked file are recoverable.
    _git(wt, "stash", "pop")
    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()


def test_stash_ref_wins_over_ignored_path_warning(tmp_path):
    wt = _repo(tmp_path / "wt_warning")
    (wt / ".gitignore").write_text(".claude/\n")
    _git(wt, "add", ".gitignore")
    _git(wt, "commit", "-m", "ignore protocol directory")
    _dirty(wt)
    ignored = wt / ".claude"
    ignored.mkdir()
    (ignored / "CLAUDE.md").write_text("protocol")
    ref = _stash_dirty_worktree(str(wt), "task-warning")
    assert ref and ref == _git(wt, "rev-parse", "refs/stash").strip()
    assert _is_clean(wt)
    assert (ignored / "CLAUDE.md").read_text() == "protocol"
    _git(wt, "stash", "apply", "--index", ref)
    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()


def test_clean_worktree_creates_no_stash(tmp_path):
    wt = _repo(tmp_path / "wt")
    assert _stash_dirty_worktree(str(wt), "t-clean") == ""
    assert _stashes(wt) == []


def test_protocol_files_alone_are_not_worth_a_stash(tmp_path):
    """agent_crew rewrites these every task; stashing them would put an entry
    on the stack after every single task."""
    wt = _repo(tmp_path / "wt")
    (wt / "AGENTS.md").write_text("project agents\n<!-- agent_crew block -->\n")
    (wt / ".claude").mkdir()
    (wt / ".claude" / "CLAUDE.md").write_text("protocol\n")

    assert _stash_dirty_worktree(str(wt), "t-proto") == ""
    assert _stashes(wt) == []


def test_a_non_repo_does_not_raise(tmp_path):
    assert _stash_dirty_worktree(str(tmp_path), "t-x") is None


def test_stash_failure_is_distinct_from_a_clean_tree(tmp_path):
    wt = _repo(tmp_path / "wt")
    _dirty(wt)
    (wt / ".git" / "refs" / "stash.lock").write_text("locked")

    assert _stash_dirty_worktree(str(wt), "t-fail") is None
    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()
    assert _stashes(wt) == []


def test_pre_dispatch_refuses_failed_stash_in_real_worktree(tmp_path):
    from agent_crew.server import WorktreeUnhealthy, _prepare_worktree_for_task_inner

    wt = _repo(tmp_path / "wt")
    _dirty(wt)
    (wt / ".git" / "refs" / "stash.lock").write_text("locked")

    with pytest.raises(WorktreeUnhealthy, match="manual recovery required"):
        _prepare_worktree_for_task_inner(str(wt), "t-fail", "main", "implementer")

    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()
    assert _stashes(wt) == []


# ── the real post-task reset path ─────────────────────────────────────


def _dispatch(tmp_path, monkeypatch, unused_tcp_port, *, outcome, stash_failure=False,
              before_bind=None, after_bind=None, provider_error=None, worker_events=None):
    """Drive `_dispatch_task` end to end; the fake worker dirties the worktree
    while it "runs", exactly like codex editing files before exiting."""
    from fastapi.testclient import TestClient

    from agent_crew import server as sv
    from agent_crew.server import create_app

    agent = "codex" if provider_error else "claude"
    wt = _repo(tmp_path / agent)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": agent, "reviewer": "claude" if provider_error else "codex", "tester": "script"},
        "worktrees": {agent: str(wt)}}))
    db = str(tmp_path / "t.db")

    def emit_exit(log_path):
        # A fast POST precedes the CLI's final session and usage output.
        with open(log_path, "a") as log:
            print(json.dumps({"type": "result", "session_id": "abcd1234",
                              "usage": {"output_tokens": 137}}), file=log)

    async def _fake_exec(*cmd, **kwargs):
        _dirty(wt)
        if provider_error:
            event = json.dumps({"type": "error", "code": provider_error})
            kwargs["stdout"].write((event + "\n").encode())
            kwargs["stdout"].flush()
        if stash_failure:
            (wt / ".git" / "refs" / "stash.lock").write_text("locked")
        if outcome == "completed":
            TaskQueue(db).submit_result("t-1", TaskResult(
                task_id="t-1", status="completed", summary="done"))
        prompt = kwargs["stdin"].read().decode() if before_bind or after_bind else ""
        if before_bind:
            before_bind(q, client, prompt)

        class _P:
            returncode = None if worker_events is not None else int(outcome == "exit_1")
            pid = 4242

            async def communicate(self):
                return (b"", b"")

            async def wait(self):
                if worker_events is not None:
                    worker_events.append("wait")
                    self.returncode = int(outcome == "exit_1")
                    emit_exit(kwargs["stdout"].name)
                if after_bind:
                    after_bind(q, client, prompt)
                return self.returncode

            def kill(self):
                signal_group(self.pid, signal.SIGKILL)

            def terminate(self):
                signal_group(self.pid, signal.SIGTERM)

        return _P()

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr("agent_crew.server.asyncio.create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(sv, "_dispatch_timeout_for_role", lambda role, task_context=None: 5)

    def signal_group(pid, sig):
        if worker_events is not None:
            worker_events.append((pid, sig))

    monkeypatch.setattr(sv.os, "killpg", signal_group)

    app = create_app(db_path=db, pane_map={}, port=unused_tcp_port, state_path=str(state),
                     project="p", watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        q = TaskQueue(db)
        q.enqueue(TaskRequest(task_id="t-1", task_type="implement",
                              description="do it", branch="main"))
        task = q.dequeue(role="implementer")
        asyncio.run(app.state.dispatch_task(task, "implementer"))
        row = next(t for t in q.list_tasks() if t.task_id == "t-1")
    return wt, row


def test_failed_task_leaves_a_named_stash_and_a_clean_tree(tmp_path, monkeypatch, unused_tcp_port):
    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port, outcome="exit_1")

    assert row.status == "failed"
    assert _stashes(wt) == ["stash@{0}: On (no branch): agent_crew wip t-1"]
    assert _is_clean(wt), "the reset must still run so the next task starts clean"
    assert row.error_info["reason"] == "exit_1"
    assert row.error_info["wip_stash"] == _git(wt, "rev-parse", "refs/stash").strip()
    assert row.error_info["wip_worktree"] == str(wt)


def test_failed_task_preserves_dirty_tree_when_stash_fails(tmp_path, monkeypatch, unused_tcp_port):
    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port,
                        outcome="exit_1", stash_failure=True)

    assert row.status == "failed"
    assert row.error_info["wip_stash_error"] == "manual_recovery_required"
    assert row.error_info["wip_worktree"] == str(wt)
    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()
    assert _stashes(wt) == []


def test_successful_task_is_reset_as_before_without_a_stash(tmp_path, monkeypatch, unused_tcp_port):
    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port, outcome="completed")

    assert row.status == "completed"
    assert _stashes(wt) == []
    assert _is_clean(wt)
    assert not (wt / "test_shadow.py").exists()


def _worker_result(prompt):
    # Use the actual result command handed to this worker.
    command = shlex.split(next(line for line in prompt.splitlines()
                               if line.startswith("curl ") and "/t-1/result " in line))
    headers = dict(command[i + 1].split(": ", 1)
                   for i, arg in enumerate(command) if arg == "-H")
    body = json.loads(command[command.index("-d") + 1])
    body.update(summary="done", branch="main", commit="a" * 40)
    return headers, body


def _dispatch_snapshot(db):
    with sqlite3.connect(db) as conn:
        return [conn.execute(f"SELECT * FROM {table}").fetchall() for table in (
            "tasks", "task_attribution", "task_exec_events", "cascade_outbox", "context_state")]


@pytest.mark.parametrize("race", ["completed", "failed", "reclaim", "reclaim_finished", "cancel", "storage"])
def test_live_worker_between_pid_bind_and_proof(tmp_path, monkeypatch, unused_tcp_port, race):
    from agent_crew import memory_delivery
    from agent_crew import server as sv

    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    monkeypatch.setattr(sv, "artifact_gate_applies", lambda *a: False)
    monkeypatch.setattr(sv._contract_emit, "schedule_emit", lambda *a: None)
    events, snapshots, responses = [], [], []
    db = tmp_path / "t.db"
    prove = memory_delivery.prove_delivery

    def before_bind(queue, client, prompt):
        def race_proof(*args, **kwargs):
            proof = prove(*args, **kwargs)
            assert queue.get_dispatch_target("t-1") == "pid:4242"
            if race in {"completed", "failed"}:
                headers, body = _worker_result(prompt)
                body["status"] = race
                responses.append(client.post("/tasks/t-1/result", headers=headers, json=body))
            elif race in {"reclaim", "reclaim_finished"}:
                queue.requeue("t-1")
                assert queue.dequeue(role="implementer", claim_source="dispatcher")
                if race == "reclaim_finished":
                    # Even a terminal row must be compared with the old identity.
                    queue.submit_result("t-1", TaskResult(task_id="t-1", status="completed", summary="new"))
                snapshots.append(_dispatch_snapshot(db))
            elif race == "cancel":
                assert queue.cancel("t-1")
            else:
                with sqlite3.connect(db) as conn:
                    conn.execute("""CREATE TRIGGER fail_proof BEFORE UPDATE OF context ON tasks
                        WHEN json_extract(NEW.context, '$.memory_delivery.state') = 'delivered'
                        BEGIN SELECT RAISE(ABORT, 'proof write failed'); END""")
            events.append("proof")
            return proof

        monkeypatch.setattr(memory_delivery, "prove_delivery", race_proof)

    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port, outcome="exit_0",
                        before_bind=before_bind, worker_events=events)
    queue = TaskQueue(str(db))
    if race in {"reclaim", "reclaim_finished"}:
        assert events == ["proof", (4242, signal.SIGTERM), "wait"]
        assert snapshots == [_dispatch_snapshot(db)]
        assert row.status == ("completed" if race == "reclaim_finished" else "in_progress")
        assert not _is_clean(wt) and not _stashes(wt)
        return
    assert row.context["memory_delivery"]["state"] == "pending"
    if race in {"cancel", "storage"}:
        assert events == ["proof", (4242, signal.SIGTERM), "wait"]
        assert row.status == ("cancelled" if race == "cancel" else "failed")
        assert queue.get_attribution("t-1")["output_tokens"] is None
        return

    response, = responses
    assert response.status_code == 200, response.text
    assert row.status == race
    assert events == ["proof", "wait"]
    assert queue.get_attribution("t-1")["output_tokens"] == 137
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT provider_session_id FROM context_state").fetchone() == ("abcd1234",)
    assert _is_clean(wt)
    if race == "completed":
        assert not _stashes(wt)
    else:
        assert row.error_info["wip_stash"] == _git(wt, "rev-parse", "refs/stash").strip()
        assert "shadow_enabled" in _git(wt, "show", "refs/stash:app.py")


@pytest.mark.parametrize("when,outcome", [
    ("before_bind", "exit_0"), ("after_bind", "exit_0"), ("after_bind", "exit_1"),
])
@pytest.mark.parametrize("reclaimed", [False, True])
def test_worker_result_and_cleanup_follow_the_same_dispatch(
    tmp_path, monkeypatch, unused_tcp_port, when, outcome, reclaimed,
):
    """Keep the old local slot even on reclaim, as with another dispatcher."""
    from agent_crew import server as sv

    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(sv, "artifact_gate_applies", lambda *a: False)
    monkeypatch.setattr(sv._contract_emit, "schedule_emit", lambda *a: None)
    responses = []
    rewrites = []

    def post_result(queue, client, prompt):
        headers, body = _worker_result(prompt)

        def reclaim():
            queue.requeue("t-1")
            assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == "t-1"

        if reclaimed and when == "after_bind":
            # Race the endpoint's initial status read. The transactional
            # check must still refuse the POST, even before redispatch.
            submit = TaskQueue.submit_result

            def race(self, task_id, result, **kwargs):
                if result.status == "completed":
                    reclaim()
                return submit(self, task_id, result, **kwargs)

            monkeypatch.setattr(TaskQueue, "submit_result", race)
        elif reclaimed:
            reclaim()
        (tmp_path / "port").write_text(str(unused_tcp_port))
        monkeypatch.setattr(sv.instructions, "write", lambda *a, **kw: rewrites.append(a))
        responses.append(client.post("/tasks/t-1/result", headers=headers, json=body))

    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port, outcome=outcome,
                        **{when: post_result})
    response, = responses
    assert _stashes(wt) == []
    if reclaimed:
        assert response.status_code == 409, response.text
        assert "earlier claim" in response.json()["detail"]
        assert row.status == "in_progress"
        assert TaskQueue(str(tmp_path / "t.db")).outbox_get("t-1") is None
        assert (wt / "test_shadow.py").exists()
        assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
        assert not rewrites
    else:
        assert response.status_code == 200, response.text
        assert row.status == "completed"
        assert _is_clean(wt)
        assert rewrites


@pytest.mark.parametrize("code", ["TIMEOUT", "SERVICE_UNAVAILABLE", "CODEX_CAPACITY", "QUOTA_EXHAUSTED"])
@pytest.mark.parametrize("replacement", ["claimed", "redispatched", "current"])
def test_after_bind_provider_error_owns_only_its_claim(
    tmp_path, monkeypatch, unused_tcp_port, code, replacement,
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    snapshots = []

    db = tmp_path / "t.db"

    def after_bind(queue, client, prompt):
        assert queue.get_dispatch_target("t-1") == "pid:4242"
        if replacement != "current":
            queue.requeue("t-1")
            assert queue.dequeue(role="implementer", claim_source="dispatcher")
            if replacement == "redispatched":
                queue.record_dispatch("t-1", channel="codex_exec", target="pid:456",
                                      lease_owner="codex:pid:456", lease_seconds=300)
        snapshots.append(_dispatch_snapshot(db))

    wt, row = _dispatch(tmp_path, monkeypatch, unused_tcp_port, outcome="exit_1",
                        after_bind=after_bind, provider_error=code)
    assert len(snapshots) == 1
    if replacement != "current":
        assert _dispatch_snapshot(db) == snapshots[0]
        assert row.status == "in_progress"
        assert not _is_clean(wt) and not _stashes(wt)
    else:
        assert _is_clean(wt) and _stashes(wt)
        if code == "QUOTA_EXHAUSTED":
            assert row.status == "blocked" and "codex_quota_hold" in row.error_info
        else:
            assert row.status == "pending"
            key = "provider_capacity_count" if code == "CODEX_CAPACITY" else "transient_retry_attempt"
            assert row.context[key] == 1
            assert row.error_info["provider_code"] == code.lower()


# ── the startup orphan re-queue path ──────────────────────────────────


@pytest.mark.parametrize("dirty", [True, False])
def test_orphan_requeue_stashes_only_a_dirty_worktree(tmp_db, tmp_path, monkeypatch, dirty):
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    wt = _repo(tmp_path / "wt")
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="orphan-1", task_type="implement", description="d",
                          branch="main", context={"role": "implementer"}))
    assert q.dequeue(role="implementer", claim_source="dispatcher").task_id == "orphan-1"
    if dirty:
        _dirty(wt)

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    app = create_app(db_path=tmp_db, pane_map={}, worktree_map={"implementer": str(wt)},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        body = client.get("/tasks/orphan-1").json()

    assert body["status"] == "pending"
    assert _is_clean(wt)
    if dirty:
        assert _stashes(wt) == ["stash@{0}: On main: agent_crew wip orphan-1"]
        assert body["error_info"]["wip_stash"] == _git(wt, "rev-parse", "refs/stash").strip()
    else:
        assert _stashes(wt) == []
        assert not (body.get("error_info") or {}).get("wip_stash")
    assert os.path.isdir(wt)


def test_orphan_stash_failure_requires_recovery_without_reset(tmp_db, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    wt = _repo(tmp_path / "wt")
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="orphan-1", task_type="implement", description="d",
                          branch="main", context={"role": "implementer"}))
    assert q.dequeue(role="implementer", claim_source="dispatcher").task_id == "orphan-1"
    _dirty(wt)
    (wt / ".git" / "refs" / "stash.lock").write_text("locked")

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    app = create_app(db_path=tmp_db, pane_map={}, worktree_map={"implementer": str(wt)},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        body = client.get("/tasks/orphan-1").json()

    assert body["status"] == "failed"
    assert body["error_info"]["wip_stash_error"] == "manual_recovery_required"
    assert body["error_info"]["wip_worktree"] == str(wt)
    assert (wt / "app.py").read_text() == "x = 2  # shadow_enabled\n"
    assert (wt / "test_shadow.py").exists()
    assert _stashes(wt) == []
