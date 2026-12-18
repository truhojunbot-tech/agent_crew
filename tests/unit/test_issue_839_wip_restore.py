"""#839: resume a held task with the work saved by #482."""

import asyncio
import json
import sqlite3
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE, TaskQueue


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _worktree(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    _git(wt, "init", "-q", "-b", "main")
    _git(wt, "config", "user.email", "t@example.com")
    _git(wt, "config", "user.name", "t")
    (wt / "app.py").write_text("value = 1\n")
    _git(wt, "add", "app.py")
    _git(wt, "commit", "-qm", "base")
    return wt


def _stash(wt, task_id):
    (wt / "app.py").write_text("value = 2\n")
    (wt / "new_test.py").write_text("assert True\n")
    sha = server._stash_dirty_worktree(str(wt), task_id)
    assert sha
    assert not (wt / "new_test.py").exists()
    return sha


def _dispatch_app(tmp_path, monkeypatch, wt, pushes, notices=None, *, real_prep=False):
    # These tests drive dispatch and probe scans explicitly.
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    monkeypatch.setattr(server, "_resolve_tmux_pane_target", lambda target: target)
    monkeypatch.setattr(server, "_pane_alive_for_push", lambda pane: True)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *args, **kwargs: True)

    def prepare(*args, **kwargs):
        _git(wt, "reset", "--hard", "HEAD")
        _git(wt, "clean", "-fd")
        return _git(wt, "rev-parse", "HEAD")

    if not real_prep:
        monkeypatch.setattr(server, "_prepare_worktree_for_task", prepare)
    db = str(tmp_path / "tasks.db")
    app = server.create_app(
        db_path=db, pane_map={"implementer": "%839", "codex": "%839"},
        worktree_map={"implementer": str(wt)},
        push_fn=lambda *args: pushes.append(args),
        coordinator_notify_fn=(lambda message: notices.append(message) or True)
        if notices is not None else None,
        watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
        project="demo")
    return app, TaskQueue(db)


def _task(task_id, context=None):
    return TaskRequest(task_id=task_id, task_type="implement", description="resume work",
                       branch="main", project="demo", context=context or {})


def _dispatch_one(app, queue, monkeypatch, task_id, slot=None):
    """Exercise the headless prep and restore path without launching a worker."""
    class ProviderBoundary(Exception):
        pass

    task = queue.dequeue(role="implementer", claim_source="dispatcher")
    assert task is not None and task.task_id == task_id
    with monkeypatch.context() as patcher:
        patcher.setattr(server, "_ensure_role_protocol",
                        lambda *a, **k: (_ for _ in ()).throw(ProviderBoundary()))
        try:
            asyncio.run(app.state.dispatch_task(task, "implementer", dispatch_worktree=slot))
        except ProviderBoundary:
            return True
    return False


def test_hold_resume_restores_tracked_and_untracked_before_push(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    (wt / "app.py").write_text("value = 0\n")
    _git(wt, "add", "app.py")
    sha = _stash(wt, "impl-held")
    pushes = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, pushes)
    queue.enqueue(_task("impl-held"))
    queue.annotate_error_info("impl-held", {"wip_stash": sha})

    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "impl-held")

    assert launched
    assert _git(wt, "show", ":app.py") == "value = 0"
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "new_test.py").read_text() == "assert True\n"
    assert queue.get_task("impl-held").error_info["wip_restored"] == sha
    assert _git(wt, "rev-parse", "refs/stash") == sha


def _park(queue, task_id, sha=None):
    assert queue.dequeue(role="implementer", agent="codex").task_id == task_id
    queue.record_dispatch(task_id, channel="codex_exec", agent="codex", target="pid:839")
    assert queue.park_codex_quota(task_id, failed_at=time.time() - 60,
                                  reset_at=time.time() - 1, account_fingerprint="old")
    if sha:
        queue.annotate_error_info(task_id, {"wip_stash": sha})


@pytest.mark.parametrize("pushed,advanced,branch,dirty,attached", [
    (False, False, "agent/impl-1299", True, False),
    (True, False, "agent/impl-1299", True, False),
    (True, True, "agent/impl-1299", True, False),
    (True, True, "athena-ops/1382", True, False),
    (True, True, "agent/impl-1299", False, False),
    (False, False, "agent/impl-1299", True, True),
    (False, False, "agent/impl-1299", False, True),
])
def test_resume_at_parked_merge_with_or_without_untracked_files(
        tmp_path, monkeypatch, pushed, advanced, branch, dirty, attached):
    repo = _worktree(tmp_path)
    origin = tmp_path / "origin.git"
    _git(repo, "init", "--bare", "-q", str(origin))
    _git(repo, "remote", "add", "origin", str(origin))
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", branch)
    _git(repo, "push", "origin", "main", branch)
    (repo / "app.py").write_text("value = 3\n")
    _git(repo, "commit", "-qam", "upstream")
    _git(repo, "checkout", branch)
    _git(repo, "merge", "--no-ff", "-m", "mid-attempt merge", "main")
    parked = _git(repo, "rev-parse", "HEAD")
    if pushed:
        _git(repo, "push", "origin", branch)
    task = _task("impl-held", {"worktree_base_sha": base, "base_branch": "main"})
    task.branch = branch
    if dirty:
        (repo / "new_test.py").write_text("assert value == 3\n")
    if attached and dirty:
        (repo / "app.py").write_text("staged\n")
        _git(repo, "add", "app.py")
        (repo / "app.py").write_text("unstaged\n")
    original = _snapshot(repo)
    saved = server._preserve_task_wip(str(repo), task)
    if dirty:
        assert _git(repo, "rev-parse", f"{saved['wip_stash']}^1") == parked
    else:
        assert not saved.get("wip_stash") and saved["wip_head"] == parked
    if advanced:
        (repo / "app.py").write_text("value = 4\n")
        _git(repo, "commit", "-qam", "remote moved")
        _git(repo, "push", "origin", branch)
    remote = _git(repo, "rev-parse", f"origin/{branch}")
    if not attached:
        _git(repo, "checkout", "main")
    before = _snapshot(repo)
    wt = tmp_path / "slot-2"
    _git(repo, "worktree", "add", "--detach", str(wt), base)
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    queue.enqueue(task)
    _park(queue, task.task_id)
    queue.annotate_error_info(task.task_id, saved)

    with TestClient(app):
        assert app.state.resume_codex_quota_holds() == [task.task_id]
        assert _dispatch_one(app, queue, monkeypatch, task.task_id)

    assert _git(wt, "rev-parse", "HEAD") == parked
    assert _snapshot(wt) == original
    assert _snapshot(repo) == before
    if attached:
        assert _git(repo, "branch", "--show-current") == branch
        assert not _git(wt, "branch", "--show-current")
        assert queue.get_task_status(task.task_id) == "in_progress"
    if dirty:
        assert (wt / "new_test.py").read_text() == "assert value == 3\n"
    else:
        assert _git(wt, "status", "--porcelain") == ""
    assert queue.get_task_context(task.task_id)["worktree_base_sha"] == base
    expected = saved["wip_stash"] if dirty else parked
    assert queue.get_task(task.task_id).error_info["wip_restored"] == expected
    if attached:
        assert _git(repo, "rev-parse", branch) == parked
    elif branch.startswith("agent/"):
        assert _git(wt, "branch", "--show-current") == branch
    else:
        assert _git(wt, "rev-parse", branch) == remote
    if advanced:
        result = subprocess.run(["git", "-C", str(wt), "push", "origin", f"HEAD:{branch}"],
                                check=False, capture_output=True, text=True)
        assert result.returncode != 0 and "non-fast-forward" in result.stderr


@pytest.mark.parametrize("failure", ["missing_parent", "missing_head", "checkout", "apply"])
def test_failed_restore_parks_without_result_and_replaces_probe(tmp_path, monkeypatch, failure):
    wt = _worktree(tmp_path)
    base = _git(wt, "rev-parse", "HEAD")
    _git(wt, "checkout", "--detach")
    _git(wt, "commit", "--allow-empty", "-qm", "parked")
    parent = _git(wt, "rev-parse", "HEAD")
    sha = parent if failure == "missing_head" else _stash(wt, "impl-conflict")
    _git(wt, "checkout", "main")
    if failure in ("missing_parent", "missing_head"):
        (wt / ".git" / "objects" / parent[:2] / parent[2:]).unlink()
    elif failure == "checkout":
        _git(wt, "worktree", "add", "-b", "agent/1299", str(tmp_path / "busy"), base)
    else:
        # An ignored file survives prep and prevents Git restoring the untracked file.
        (wt / ".git/info/exclude").write_text("new_test.py\n")
        (wt / "new_test.py").write_text("local\n")
    notices = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], notices, real_prep=True)
    queue.admit_work_intent({
        "external_operation_id": "op-1299", "project": "demo", "repo": "owner/demo",
        "issue": 1299, "coordinator_identity": "owner", "coordinator_session": "test",
        "priority": 1, "risk_tier": 2, "execution_slo_s": 60,
        "task": {"task_id": "impl-conflict", "project": "demo", "branch": "agent/1299",
                 "task_type": "implement", "description": "resume",
                 "context": {"worktree_base_sha": base}},
    })
    if failure == "missing_head":
        _park(queue, "impl-conflict")
        queue.annotate_error_info("impl-conflict", {"wip_head": parent})
    else:
        _park(queue, "impl-conflict", sha)
    for tid in ("impl-next", "impl-last"):
        queue.enqueue(_task(tid))
        _park(queue, tid)

    with TestClient(app):
        assert app.state.resume_codex_quota_holds() == ["impl-conflict"]
        assert not _dispatch_one(app, queue, monkeypatch, "impl-conflict")
        row = queue.get_task("impl-conflict")
        assert row.status == "needs_human"
        assert row.error_info["reason"] == "wip_restore_conflict"
        if failure == "missing_head":
            assert row.error_info["wip_head"] == parent
            assert not row.error_info.get("wip_stash")
            assert f"wip_head={parent}" in row.summary
        else:
            assert row.error_info["wip_stash"] == sha
        assert row.error_info["wip_restore_error"]
        assert row.error_info["provider_launched"] is False
        assert sha in row.summary
        assert not queue.get_task_claim_source(row.task_id)
        assert "final" not in row.error_info
        assert queue.get_work_intent("op-1299")["state"] == "BOUND"
        state = queue.get_exec_state(row.task_id)
        assert state["dispatch_attempt"] == 1
        assert state["result_posted_at"] is None
        assert not any(e["event"] == "result" for e in state["events"])
        assert len(notices) == 1 and sha in notices[0] and "lineage_end" not in notices[0]
        if failure != "missing_head":
            assert _git(wt, "rev-parse", "refs/stash") == sha
        assert _git(wt, "status", "--porcelain") == ""
        if failure == "apply":
            assert _git(wt, "rev-parse", "HEAD") == parent
            assert (wt / "new_test.py").read_text() == "local\n"
        else:
            assert _git(wt, "rev-parse", "HEAD") == base
        if failure == "checkout":
            assert _git(wt, "rev-parse", "agent/1299") == base
        assert app.state.resume_codex_quota_holds() == ["impl-next"]
        assert app.state.resume_codex_quota_holds() == []
        assert queue.dequeue(role="implementer").task_id == "impl-next"
        queue.record_dispatch("impl-next", channel="codex_exec", agent="codex", target="pid:840")
        queue.submit_result("impl-next", TaskResult(task_id="impl-next", status="completed",
                                                    summary="replacement probe succeeded"))
        assert app.state.resume_codex_quota_holds() == ["impl-last"]


@pytest.mark.parametrize("write,locks", [
    ("wip_restored", 1), ("wip_restored", 3), ("worktree_base_sha", 3),
])
def test_restore_db_lock_is_retryable(tmp_path, monkeypatch, write, locks):
    wt = _worktree(tmp_path)
    base = _git(wt, "rev-parse", "HEAD")
    _git(wt, "checkout", "--detach")
    _git(wt, "commit", "--allow-empty", "-qm", "parked")
    parked = _git(wt, "rev-parse", "HEAD")
    sha = _stash(wt, "impl-lock")
    _git(wt, "checkout", "main")
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    queue.enqueue(_task("impl-lock", {"worktree_base_sha": base}))
    queue.annotate_error_info("impl-lock", {"wip_stash": sha})
    method = "annotate_error_info" if write == "wip_restored" else "patch_context"
    original = getattr(TaskQueue, method)
    hits = 0

    def locked(self, task_id, extra, **kwargs):
        nonlocal hits
        if write in extra and hits < locks:
            hits += 1
            raise sqlite3.OperationalError("database is locked")
        return original(self, task_id, extra, **kwargs)

    monkeypatch.setattr(TaskQueue, method, locked)
    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "impl-lock")
        assert hits == locks
        if locks == 3:
            assert not launched
            assert queue.get_task_status("impl-lock") == "pending"
            info = queue.get_task("impl-lock").error_info
            assert info["wip_stash"] == sha and not info.get("wip_restored")
            assert _git(wt, "rev-parse", "HEAD") == parked
            assert (wt / "new_test.py").exists()
            launched = _dispatch_one(app, queue, monkeypatch, "impl-lock")
        assert launched
    assert _git(wt, "rev-parse", "HEAD") == parked
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "new_test.py").exists()
    assert queue.get_task("impl-lock").error_info["wip_restored"] == sha
    assert queue.get_task_context("impl-lock")["worktree_base_sha"] == base


def test_unspawned_recovery_after_prep_keeps_wip_retryable(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    sha = _stash(wt, "impl-requeue")
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [])
    queue.enqueue(_task("impl-requeue"))
    queue.annotate_error_info("impl-requeue", {"wip_stash": sha})

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with TestClient(app):
        task = queue.dequeue(role="implementer", claim_source="dispatcher")
        with monkeypatch.context() as patcher:
            patcher.setattr(TaskQueue, "record_attribution", locked)
            asyncio.run(app.state.dispatch_task(task, "implementer"))
        assert queue.get_task_status("impl-requeue") == "pending"
        assert _dispatch_one(app, queue, monkeypatch, "impl-requeue")
    assert (wt / "new_test.py").exists()
    assert queue.get_task("impl-requeue").error_info["wip_restored"] == sha


@pytest.mark.parametrize("slot", ["primary", "secondary"])
def test_clean_orphan_resumes_detached_commit_after_gc(tmp_path, monkeypatch, slot):
    wt = _worktree(tmp_path)
    base = _git(wt, "rev-parse", "HEAD")
    parked_wt = wt
    if slot == "secondary":
        parked_wt = tmp_path / "wt-2"
        _git(wt, "worktree", "add", "--detach", str(parked_wt), base)
    else:
        _git(wt, "checkout", "--detach")
    (parked_wt / "app.py").write_text("value = 42\n")
    _git(parked_wt, "commit", "-qam", "unpublished")
    parked = _git(parked_wt, "rev-parse", "HEAD")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    context = {"worktree_base_sha": base}
    queue.enqueue(_task("impl-orphan", context))
    queue.dequeue(role="implementer", claim_source="dispatcher")
    queue.record_attribution("impl-orphan", role="implementer", worktree_path=str(wt),
                             status="in_progress")
    if slot == "secondary":
        queue.record_attribution("impl-orphan", role="implementer", worktree_path=str(parked_wt),
                                 status="in_progress")

    with TestClient(app):
        assert queue.get_task_status("impl-orphan") == "pending"
        _git(parked_wt, "checkout", "--detach", base)
        _git(wt, "reflog", "expire", "--expire=now", "--all")
        _git(wt, "gc", "--prune=now")
        assert _dispatch_one(app, queue, monkeypatch, "impl-orphan")

    assert _git(wt, "rev-parse", "HEAD") == parked
    assert (wt / "app.py").read_text() == "value = 42\n"
    info = queue.get_task("impl-orphan").error_info
    assert info["wip_head"] == info["wip_restored"] == parked
    assert info["wip_worktree"] == str(parked_wt)
    assert not info.get("wip_stash")
    assert queue.get_task_context("impl-orphan")["worktree_base_sha"] == base


def test_no_stash_still_pushes(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    pushes = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, pushes)
    queue.enqueue(_task("impl-clean"))

    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "impl-clean")

    assert launched
    assert queue.get_task("impl-clean").error_info is None


def test_retry_restores_source_task_stash(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    sha = _stash(wt, "impl-source")
    pushes = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, pushes)
    queue.enqueue(_task("impl-source"))
    queue.dequeue(role="implementer")
    queue.force_fail("impl-source", "quota hold", {"wip_stash": sha})
    queue.enqueue(_task("opaque-retry-1", {
        "prev_task_id": "impl-source", "original_task_id": "impl-source",
        "retry_of": "impl-source", "retry_attempt": 1}),
        ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "opaque-retry-1")

    assert launched
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "new_test.py").exists()
    assert queue.get_task("opaque-retry-1").error_info["wip_restored"] == sha


def test_retry_does_not_reapply_source_stash_already_restored(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    sha = _stash(wt, "impl-source")
    pushes = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, pushes)
    queue.enqueue(_task("impl-source"))
    source = queue.dequeue(role="implementer")
    queue.annotate_error_info("impl-source", {"wip_stash": sha})
    server._restore_task_wip(queue, source, str(wt))
    _git(wt, "add", "app.py", "new_test.py")
    _git(wt, "commit", "-qm", "saved work")
    queue.force_fail("impl-source", "agent failed", {
        "wip_stash": sha, "wip_restored": sha,
    })
    queue.enqueue(_task("retry-impl-source-a1", {
        "prev_task_id": "impl-source", "original_task_id": "impl-source",
        "retry_of": "impl-source", "retry_attempt": 1,
    }), ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE)

    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "retry-impl-source-a1")

    assert launched
    assert queue.get_task("retry-impl-source-a1").status == "in_progress"
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "new_test.py").exists()
    assert queue.get_task("retry-impl-source-a1").error_info is None


def test_restored_stash_is_not_applied_twice(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    sha = _stash(wt, "impl-once")
    pushes = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, pushes)
    queue.enqueue(_task("impl-once"))
    queue.annotate_error_info("impl-once", {"wip_stash": sha})

    with TestClient(app):
        launched = _dispatch_one(app, queue, monkeypatch, "impl-once")
        server._restore_task_wip(queue, queue.get_task("impl-once"), str(wt))

    assert launched
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "new_test.py").exists()


@pytest.mark.parametrize("commit_before_hold", [False, True])
def test_headless_dispatch_restores_before_worker_launch(
        tmp_path, monkeypatch, free_tcp_port, commit_before_hold):
    wt = _worktree(tmp_path)
    base = _git(wt, "rev-parse", "HEAD")
    sha = _stash(wt, "impl-headless")
    parked = []
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    db = str(tmp_path / "tasks.db")
    observed = []

    def prepare(*args, **kwargs):
        _git(wt, "reset", "--hard", "HEAD")
        _git(wt, "clean", "-fd")
        return _git(wt, "rev-parse", "HEAD")

    async def worker(*args, **kwargs):
        observed.append(((wt / "app.py").read_text(), (wt / "new_test.py").exists()))
        if commit_before_hold:
            _git(wt, "add", "app.py", "new_test.py")
            _git(wt, "commit", "-qm", "finished before quota hold")
            parked.append(_git(wt, "rev-parse", "HEAD"))
            assert TaskQueue(db).park_codex_quota(
                "impl-headless", failed_at=time.time() - 60, reset_at=time.time() - 1,
                account_fingerprint="old")
        else:
            TaskQueue(db).submit_result("impl-headless", TaskResult(
                task_id="impl-headless", status="failed", summary="worker done"))

        class Process:
            returncode = 0
            pid = 839

            async def communicate(self):
                return b"", b""

            async def wait(self):
                return 0

            def kill(self):
                pass

            def terminate(self):
                pass

        return Process()

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", prepare)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *args, **kwargs: True)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", worker)
    monkeypatch.setattr(server, "_dispatch_timeout_for_role", lambda *args, **kwargs: 5)
    monkeypatch.setattr(server.os, "killpg", lambda *args, **kwargs: None)
    app = server.create_app(db_path=db, pane_map={}, port=free_tcp_port,
                            state_path=str(state), project="demo",
                            watchdog_disabled=True, anomaly_disabled=True)
    queue = TaskQueue(db)
    queue.enqueue(_task("impl-headless", {"worktree_base_sha": base}))
    queue.annotate_error_info("impl-headless", {"wip_stash": sha})

    with TestClient(app):
        task = queue.dequeue(role="implementer")
        asyncio.run(app.state.dispatch_task(task, "implementer"))

        if commit_before_hold:
            assert app.state.resume_codex_quota_holds() == ["impl-headless"]
            _git(wt, "checkout", "main")
            assert _dispatch_one(app, queue, monkeypatch, "impl-headless")
            assert _git(wt, "rev-parse", "HEAD") == parked[0]
            assert queue.get_task_context("impl-headless")["worktree_base_sha"] == base
            assert queue.get_task("impl-headless").error_info["wip_head"] == parked[0]
            assert _git(wt, "status", "--porcelain") == ""

    assert observed == [("value = 2\n", True)]


def _parked_changes(wt, branch=None):
    base = _git(wt, "rev-parse", "HEAD")
    if branch:
        _git(wt, "checkout", "-b", branch)
    else:
        _git(wt, "checkout", "--detach")
    _git(wt, "commit", "--allow-empty", "-qm", "A local")
    (wt / "app.py").write_text("staged\n")
    _git(wt, "add", "app.py")
    (wt / "app.py").write_text("unstaged\n")
    (wt / "only-A").write_text("A")
    return base, _snapshot(wt)


def _snapshot(wt):
    return (_git(wt, "rev-parse", "HEAD"), _git(wt, "write-tree"),
            (wt / "app.py").read_text(), _git(wt, "status", "--porcelain"),
            (wt / "only-A").read_text() if (wt / "only-A").exists() else None)


@pytest.mark.parametrize("same_parent", [True, False])
def test_interleaved_linked_stash_is_never_adopted(tmp_path, monkeypatch, same_parent):
    wt = _worktree(tmp_path)
    base, original = _parked_changes(wt)
    other = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(other), original[0] if same_parent else base)
    (other / "only-B").write_text("B")
    run = subprocess.run
    interleaved = []

    def interleave(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if cmd[:5] == ["git", "-C", str(wt), "stash", "push"] and not interleaved:
            interleaved.append(_git(wt, "rev-parse", "refs/stash"))
            assert server._stash_before_checkout(str(other), "B", "implementer")
        return result

    monkeypatch.setattr(subprocess, "run", interleave)
    task = _task("impl-A", {"worktree_base_sha": base})
    saved = server._preserve_task_wip(str(wt), task)
    assert interleaved == [saved["wip_stash"]]
    assert _git(wt, "rev-parse", "refs/stash") != saved["wip_stash"]
    _git(wt, "checkout", "--detach", base)
    _git(wt, "stash", "clear")
    _git(wt, "reflog", "expire", "--expire=now", "--all")
    _git(wt, "gc", "--prune=now")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(task)
    queue.annotate_error_info(task.task_id, saved)
    assert server._restore_task_wip(queue, task, str(wt)) == saved["wip_stash"]
    assert _snapshot(wt) == original
    assert not (wt / "only-B").exists()


class _Worker:
    pid = 839
    returncode = 0

    async def wait(self):
        return self.returncode

    async def communicate(self):
        return b"", b""


@pytest.mark.parametrize("gate", ["cooldown", "pool"])
@pytest.mark.parametrize("different_slot", [False, True])
@pytest.mark.parametrize("branch", [None, "agent/impl-late"])
def test_late_launch_gate_reclaim_restores_wip(tmp_path, monkeypatch, gate, different_slot, branch):
    wt = _worktree(tmp_path)
    base, original = _parked_changes(wt, branch)
    task = _task("impl-late", {"worktree_base_sha": base})
    if branch:
        task.branch = branch
    saved = server._preserve_task_wip(str(wt), task)
    if not branch:
        _git(wt, "checkout", "--detach", base)
    target = wt
    if different_slot:
        target = tmp_path / "wt-2"
        _git(wt, "worktree", "add", "--detach", str(target), base)
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    queue.enqueue(task)
    queue.annotate_error_info(task.task_id, saved)
    launches = []
    deferred = False

    def after_prep(*args, **kwargs):
        nonlocal deferred
        deferred = not queue.get_exec_state(task.task_id)["dispatch_attempt"]
        return True

    async def launch(*args, **kwargs):
        launches.append((kwargs["cwd"], _snapshot(target)))
        queue.submit_result(task.task_id, TaskResult(task_id=task.task_id, status="completed",
                                                    summary="done"))
        return _Worker()

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(server, "_ensure_role_protocol", after_prep)
    monkeypatch.setattr(server.QuotaBudgetProvider, "active_cooldown_until",
                        lambda *a: time.time() + 60 if deferred and gate == "cooldown" else None)
    monkeypatch.setattr(server._pool_signal, "read_pool_signal", lambda **k: {
        "rule": "hold" if deferred and gate == "pool" else server._pool_signal.OPEN,
        "reason": "test"})
    agent = "codex" if gate == "cooldown" else "gemini"
    with TestClient(app):
        claimed = queue.dequeue(role="implementer", claim_source="dispatcher")
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=agent))
        assert not launches and _snapshot(wt) == original
        assert _git(wt, "branch", "--show-current") == (branch or "")
        assert not queue.get_task(task.task_id).error_info.get("wip_restored")
        assert queue.get_task_status(task.task_id) == ("pending" if gate == "cooldown" else "waiting_pool")
        deferred = False
        if gate == "pool":
            assert queue.resume_pool_hold(task.task_id, rule="open")
        claimed = queue.dequeue(role="implementer", claim_source="dispatcher")
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=agent,
                                            dispatch_worktree=str(target)))
        assert launches == [(str(target), original)]
        if different_slot:
            assert not _git(target, "branch", "--show-current")
            assert _git(wt, "branch", "--show-current") == (branch or "")
            assert _snapshot(wt) == original
        # The nonce gate records both reservations. Only the second launches.
        events = queue.get_exec_state(task.task_id)["events"]
        assert len([e for e in events if e["event"] == "dispatched"]) == 2
        assert len([e for e in events if e.get("provider_launched") is False]) == 1
        assert queue.get_result(task.task_id).status == "completed"


@pytest.mark.parametrize("dirty", [False, True])
def test_orphan_reclaim_does_not_touch_previous_slot(tmp_path, monkeypatch, dirty):
    wt = _worktree(tmp_path)
    base, original = _parked_changes(wt)
    task = _task("impl-A", {"worktree_base_sha": base, "role": "implementer"})
    other = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(other), base)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    queue.enqueue(task)
    queue.dequeue(role="implementer", claim_source="dispatcher")
    queue.record_attribution(task.task_id, worktree_path=str(wt), status="in_progress")
    assert queue.park_codex_quota(task.task_id, failed_at=1, reset_at=2, account_fingerprint=None)
    parked = queue.get_task(task.task_id)
    saved = server._preserve_task_wip(str(wt), parked)
    queue.annotate_error_info(task.task_id, saved, wip_save_token=parked.error_info["wip_save_pending"])
    queue.enqueue(_task("impl-B"))
    queue.dequeue(role="implementer", claim_source="http_poll")
    queue.record_attribution("impl-B", worktree_path=str(wt), status="in_progress")
    _git(wt, "commit", "--allow-empty", "-qm", "B local")
    if dirty:
        (wt / "app.py").write_text("B changed\n")
    before = _snapshot(wt)
    assert queue.resume_codex_quota(task.task_id, probe=True, now=time.time())
    assert queue.dequeue(role="implementer", claim_source="dispatcher").task_id == task.task_id
    # Restart before A can publish attribution for its new slot.
    with TestClient(app):
        assert _snapshot(wt) == before
        assert queue.get_task_status(task.task_id) == "pending"
        assert queue.get_task(task.task_id).error_info["wip_stash"] == saved["wip_stash"]
        assert server._restore_task_wip(queue, task, str(other)) == saved["wip_stash"]
        assert _snapshot(other) == original


@pytest.mark.parametrize("failure", ["none", "interrupted", "stash", "locked"])
def test_unpublished_quota_save_holds_slot_and_skips_probe(tmp_path, monkeypatch, failure):
    wt = _worktree(tmp_path)
    notices = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], notices)
    tid = "impl-saving"
    _stash_for_next = _stash(wt, "impl-next")
    queue.enqueue(_task(tid))
    save = server._preserve_task_wip
    annotate = TaskQueue.annotate_error_info
    barrier = []
    locks = []

    async def launch(*args, **kwargs):
        _parked_changes(wt)
        if failure == "stash":
            (wt / ".git/refs/stash.lock").write_text("busy")
        kwargs["stdout"].write(b'{"type":"error","message":"You have hit your usage limit."}\n')
        return _Worker()

    def while_saving(path, task):
        barrier.append((queue.get_task_status(tid), app.state.resume_codex_quota_holds()))
        if failure == "interrupted":
            raise RuntimeError("interrupted before Git save")
        return save(path, task)

    def locked(self, task_id, extra, **kwargs):
        if failure == "locked" and task_id == tid and extra.get("wip_stash"):
            locks.append(task_id)
            raise sqlite3.OperationalError("database is locked")
        return annotate(self, task_id, extra, **kwargs)

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(server, "_preserve_task_wip", while_saving)
    monkeypatch.setattr(TaskQueue, "annotate_error_info", locked)
    monkeypatch.setattr(server, "_codex_quota_ready", lambda *a: True)
    monkeypatch.setattr(server, "provider_failure_from_log", lambda *a, **k: {
        "kind": "provider_limit", "provider_code": "codex_quota_exhausted"})
    with TestClient(app):
        claimed = queue.dequeue(role="implementer", claim_source="dispatcher")
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent="codex"))
        assert barrier == [("blocked", [])]
        assert queue.get_task_status(tid) == "blocked"
        if failure == "none":
            assert queue.get_task(tid).error_info["wip_stash"]
            assert app.state.resume_codex_quota_holds() == [tid]
            return
        if failure == "locked":
            assert locks == [tid] * 3
            token = queue.get_task(tid).error_info["wip_save_pending"]
            assert _git(wt, "show", server._wip_ref(tid, token) + "^3:only-A") == "A"
        else:
            assert (wt / "only-A").read_text() == "A"
        queue.enqueue(_task("impl-next"))
        _park(queue, "impl-next", _stash_for_next)

    other = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(other), "main")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    restarted, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], notices, real_prep=True)
    with TestClient(restarted):
        assert not queue.resume_codex_quota(tid, probe=True, now=time.time())
        assert restarted.state.resume_codex_quota_holds() == ["impl-next"]
        before = _snapshot(wt)
        assert not _dispatch_one(restarted, queue, monkeypatch, "impl-next")
        assert _snapshot(wt) == before
        assert queue.get_task_status(tid) == "blocked"
        assert queue.get_task_status("impl-next") == "pending"
        assert _dispatch_one(restarted, queue, monkeypatch, "impl-next", str(other))
        assert queue.get_exec_state(tid)["dispatch_attempt"] == 1
        assert queue.get_result(tid) is None
        assert queue.get_exec_state(tid)["result_posted_at"] is None
        assert "final" not in queue.get_task(tid).error_info
        assert not any("lineage_end" in n for n in notices)


@pytest.mark.parametrize("mismatch", ["parent", "pin"])
def test_wrong_recovery_identity_parks_before_checkout(tmp_path, monkeypatch, mismatch):
    wt = _worktree(tmp_path)
    base, _ = _parked_changes(wt)
    task = _task("impl-identity", {"worktree_base_sha": base})
    saved = server._preserve_task_wip(str(wt), task)
    _git(wt, "checkout", "--detach", base)
    if mismatch == "parent":
        saved["wip_head"] = base
    else:
        _git(wt, "update-ref", server._wip_ref(task.task_id, saved["wip_token"]), base)
    (wt / "app.py").write_text("previous occupant\n")
    before = _snapshot(wt)
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    queue.enqueue(task)
    queue.annotate_error_info(task.task_id, saved)
    with TestClient(app):
        assert not _dispatch_one(app, queue, monkeypatch, task.task_id)
    assert queue.get_task_status(task.task_id) == "needs_human"
    assert _snapshot(wt) == before
    assert queue.get_task(task.task_id).error_info["wip_stash"] == saved["wip_stash"]


def test_role_without_current_attribution_cannot_clean_a_slot(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    base, original = _parked_changes(wt)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [])
    queue.enqueue(_task("impl-unprepared", {"role": "implementer", "worktree_base_sha": base}))
    queue.dequeue(role="implementer", claim_source="dispatcher")
    with TestClient(app):
        assert queue.get_task_status("impl-unprepared") == "pending"
        assert _snapshot(wt) == original
        assert _git(wt, "stash", "list") == ""


def test_duplicate_save_token_refuses_to_choose_a_stash(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    _parked_changes(wt)
    other = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(other), "HEAD")
    (other / "only-B").write_text("B")
    run = subprocess.run

    def duplicate(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if cmd[:5] == ["git", "-C", str(wt), "stash", "push"]:
            _git(other, "stash", "push", "-u", "-m", cmd[cmd.index("-m") + 1])
        return result

    monkeypatch.setattr(subprocess, "run", duplicate)
    assert server._preserve_task_wip(str(wt), _task("impl-A")) is None
    assert _git(wt, "show", "stash@{1}^3:only-A") == "A"
    assert _git(wt, "show", "stash@{0}^3:only-B") == "B"


def test_legacy_stash_error_blocks_even_direct_resume(tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [])
    for task_id in ("impl-unresolved", "impl-probe"):
        queue.enqueue(_task(task_id))
        _park(queue, task_id)
    queue.annotate_error_info("impl-unresolved", {"wip_stash_error": "manual_recovery_required",
                                                 "wip_worktree": str(wt)})
    with TestClient(app):
        assert not queue.resume_codex_quota("impl-unresolved", probe=True, now=time.time())
        assert app.state.resume_codex_quota_holds() == ["impl-probe"]
        assert queue.held_wip_worktrees() == {str(wt)}


@pytest.mark.parametrize("occupant", ["unrelated", "attributed", "leased", "held"])
def test_occupied_task_branch_is_not_an_idle_prior_slot(tmp_path, monkeypatch, occupant):
    wt = _worktree(tmp_path)
    branch = "agent/impl-owner"
    base, _ = _parked_changes(wt, branch)
    task = _task("impl-owner", {"worktree_base_sha": base})
    task.branch = branch
    saved = server._preserve_task_wip(str(wt), task)
    target = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(target), base)
    owner = wt
    if occupant == "unrelated":
        owner = tmp_path / "unrelated"
        _git(wt, "checkout", "--detach")
        _git(wt, "worktree", "add", str(owner), branch)
    (owner / "app.py").write_text("occupied\n")
    before = _snapshot(owner)
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], real_prep=True)
    if occupant in ("attributed", "held"):
        queue.enqueue(_task("impl-other"))
        queue.dequeue(role="implementer", claim_source="http_poll")
        queue.record_attribution("impl-other", worktree_path=str(owner), status="in_progress")
        if occupant == "held":
            assert queue.park_codex_quota("impl-other", failed_at=1, reset_at=2,
                                          account_fingerprint=None)
    queue.enqueue(task)
    queue.annotate_error_info(task.task_id, saved)
    with TestClient(app):
        if occupant == "leased":
            app.state.dispatcher_active_worktrees = {str(owner)}
        assert not _dispatch_one(app, queue, monkeypatch, task.task_id, str(target))
        assert queue.get_task_status(task.task_id) == "needs_human"
    assert _snapshot(owner) == before
    assert _git(owner, "branch", "--show-current") == branch
    assert _git(target, "rev-parse", "HEAD") == base


@pytest.mark.parametrize("failure", ["stash", "publication", "interrupted", "published", "none"])
def test_resumed_orphan_save_before_launch(tmp_path, monkeypatch, failure):
    wt = _worktree(tmp_path)
    origin = tmp_path / "origin.git"
    _git(wt, "init", "--bare", "-q", str(origin))
    _git(wt, "remote", "add", "origin", str(origin))
    _git(wt, "push", "origin", "main")
    base, original = _parked_changes(wt)
    other = tmp_path / "wt-2"
    _git(wt, "worktree", "add", "--detach", str(other), base)
    tid = "impl-resumed"
    notices = []
    app, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], notices, real_prep=True)
    queue.admit_work_intent({
        "external_operation_id": "op-resumed", "project": "demo", "repo": "owner/demo",
        "issue": 1299, "coordinator_identity": "owner", "coordinator_session": "test",
        "priority": 1, "risk_tier": 2, "execution_slo_s": 60,
        "task": {"task_id": tid, "project": "demo", "branch": "agent/impl-resumed",
                 "task_type": "implement", "description": "resume",
                 "context": {"worktree_base_sha": base}},
    })
    _park(queue, tid)
    saved = server._preserve_task_wip(str(wt), queue.get_task(tid))
    queue.annotate_error_info(tid, saved)
    queue.enqueue(_task("impl-next"))
    _park(queue, "impl-next")
    with TestClient(app):
        assert app.state.resume_codex_quota_holds() == [tid]
        assert _dispatch_one(app, queue, monkeypatch, tid, str(other))
        assert _snapshot(other) == original
        queue.record_attribution(tid, worktree_path=str(other), status="in_progress")
    if failure == "stash":
        (wt / ".git/refs/stash.lock").write_text("locked")
    elif failure in ("interrupted", "published"):
        # Stop between Git save and publication, or publication and requeue.
        task = queue.get_task(tid)
        task.error_info = queue.begin_orphan_wip_save(tid, str(other), saved["wip_stash"])
        assert queue.held_wip_worktrees() == {str(other)}
        replacement = server._preserve_task_wip(str(other), task)
        if failure == "published":
            queue.annotate_error_info(tid, replacement, wip_save_token=task.error_info["wip_save_pending"])
    elif failure == "publication":
        annotate = TaskQueue.annotate_error_info

        def locked(self, task_id, extra, **kwargs):
            if task_id == tid and extra.get("wip_stash"):
                raise sqlite3.OperationalError("database is locked")
            return annotate(self, task_id, extra, **kwargs)

        monkeypatch.setattr(TaskQueue, "annotate_error_info", locked)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    restarted, queue = _dispatch_app(tmp_path, monkeypatch, wt, [], notices, real_prep=True)
    with TestClient(restarted):
        row = queue.get_task(tid)
        if failure in ("none", "published"):
            assert row.status == "pending"
            assert not queue.held_wip_worktrees()
            assert _dispatch_one(restarted, queue, monkeypatch, tid)
            assert _snapshot(wt) == original
            return
        assert row.status == "needs_human"
        info = row.error_info
        for key in ("wip_stash", "wip_head", "wip_token"):
            assert info[key] == saved[key]
        assert _git(wt, "rev-parse", server._wip_ref(tid, saved["wip_token"])) == saved["wip_stash"]
        assert info["wip_save_pending"] != saved["wip_token"]
        assert info["wip_worktree"] == str(other)
        assert info["provider_launched"] is False and "final" not in info
        assert queue.held_wip_worktrees() == {str(other)}
        assert not queue.get_task_claim_source(tid)
        assert queue.get_result(tid) is None
        assert not queue.resume_codex_quota(tid, probe=True, now=time.time())
        state = queue.get_exec_state(tid)
        assert state["dispatch_attempt"] == 1 and state["result_posted_at"] is None
        assert not any(e["event"] in ("result", "lineage_end") for e in state["events"])
        assert not any("lineage_end" in n for n in notices)
        assert queue.get_work_intent("op-resumed")["state"] == "BOUND"
        if failure == "stash":
            assert _snapshot(other) == original
        else:
            assert _git(wt, "show", server._wip_ref(tid, info["wip_save_pending"]) + "^3:only-A") == "A"
        before = _snapshot(other)
        assert restarted.state.resume_codex_quota_holds() == ["impl-next"]
        assert not _dispatch_one(restarted, queue, monkeypatch, "impl-next", str(other))
        assert _snapshot(other) == before
        assert _dispatch_one(restarted, queue, monkeypatch, "impl-next")
