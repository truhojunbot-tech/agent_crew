"""Offline git/queue fixtures for host-slot integration batches."""
import json
import subprocess
from pathlib import Path

import pytest

from agent_crew import auto_batch as batch
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.script_tester import HostLoadGate, _full_suite_slot


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv(batch.ENV, "true")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / "shared").write_text("base\n")
    git("add", ".")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    git("remote", "add", "origin", str(remote))
    git("push", "origin", "main")
    heads = []
    for i in range(3):
        git("checkout", "-b", f"pr-{i + 1}", base)
        (repo / f"file-{i}").write_text(str(i))
        git("add", ".")
        git("commit", "-m", f"PR {i + 1}")
        heads.append(git("rev-parse", "HEAD"))
    git("checkout", "main")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue._declared_project = "agent_crew"
    notices, gh_calls = [], []
    monkeypatch.setattr(batch, "notice", lambda q, task, message: notices.append(message))
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda message: notices.append(message) or True)
    monkeypatch.setattr("agent_crew.union_tests._repo_path", lambda *a: str(repo))
    real_git = batch._git

    def wrapped_git(path, *args, **kwargs):
        if args == ("remote", "get-url", "origin"):
            return subprocess.CompletedProcess(args, 0, "https://github.com/owner/repo.git\n", "")
        return real_git(path, *args, **kwargs)

    monkeypatch.setattr(batch, "_git", wrapped_git)

    def gh(repo_slug, *args):
        gh_calls.append(args)
        assert repo_slug == "owner/repo"
        if args[:2] == ("pr", "view"):
            return json.dumps({"state": "OPEN", "baseRefName": "main", "headRefOid": heads[int(args[2])-1]})
        if args[:2] == ("pr", "list"):
            return "[]"
        if args[:2] == ("pr", "create"):
            body = Path(args[args.index("--body-file") + 1]).read_text()
            gh_calls.append(("body", body))
            return "https://github.com/owner/repo/pull/100"
        if args[:2] == ("pr", "close"):
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(batch, "_gh", gh)

    def add(i, *, status="pending", repo_slug="owner/repo", project="agent_crew"):
        context = {"repo": repo_slug, "pr_number": i, "reviewed_sha": heads[i-1]}
        review = TaskRequest(task_id=f"review-{i}", task_type="review", description="Review",
                             project=project, context=context, pr_number=i)
        queue.enqueue(review)
        queue.submit_result(review.task_id, TaskResult(task_id=review.task_id, status="completed",
                            summary="approved", verdict="approve", pr_number=i))
        task = TaskRequest(task_id=f"test-{i}", task_type="test", description="Test",
                           branch=f"pr-{i}", project=project, pr_number=i, priority=1,
                           context={**context, "prev_task_id": review.task_id})
        queue.enqueue(task)
        with queue._connect() as conn:
            conn.execute("UPDATE tasks SET status=? WHERE task_id=?", (status, task.task_id))
        return queue.get_task(task.task_id)

    return queue, repo, git, heads, add, notices, gh_calls


@pytest.mark.parametrize("value,expected", [(None, False), ("true", True), ("1", True),
                                           ("false", False), ("0", False), ("maybe", False)])
def test_typed_default_off(monkeypatch, value, expected):
    monkeypatch.delenv(batch.ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(batch.ENV, value)
    assert batch.enabled() is expected


def test_moved_branch_merges_approved_object_only(setup):
    q, repo, git, heads, add, notices, calls = setup
    git("checkout", "pr-1")
    (repo / "unreviewed").write_text("must not ship")
    git("add", ".")
    git("commit", "-m", "unreviewed")
    moved = git("rev-parse", "HEAD")
    entries = [{"pr": i + 1, "head_sha": sha} for i, sha in enumerate(heads[:2])]

    def verify(worktree, head, included):
        assert included == entries
        for entry in entries:
            batch._git(worktree, "merge-base", "--is-ancestor", entry["head_sha"], head)
        assert batch._git(worktree, "merge-base", "--is-ancestor", moved, head, check=False).returncode == 1
        assert not (Path(worktree) / "unreviewed").exists()
        return head

    result, dropped = batch.build(str(repo), entries, verify)
    assert result and dropped == []


def test_conflict_is_dropped_without_resolution(setup):
    q, repo, git, heads, add, notices, calls = setup
    conflict_heads = []
    base = git("rev-parse", "main")
    for i in range(2):
        git("checkout", "-b", f"conflict-{i}", base)
        (repo / "shared").write_text(f"change {i}\n")
        git("add", ".")
        git("commit", "-m", "conflicting change")
        conflict_heads.append(git("rev-parse", "HEAD"))
    entries = [{"pr": i + 1, "head_sha": sha} for i, sha in enumerate(conflict_heads)]
    entries.append({"pr": 3, "head_sha": heads[2]})

    def verify(worktree, head, included):
        assert included == [entries[0], entries[2]]
        assert (Path(worktree) / "shared").read_text() == "change 0\n"
        assert not batch._git(worktree, "ls-files", "-u").stdout
        return head

    head, dropped = batch.build(str(repo), entries, verify)
    assert head and dropped == [entries[1]]


@pytest.mark.parametrize("case", ["repo", "project", "running", "unapproved", "head"])
def test_ineligible_rows_are_never_batched(setup, case):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    other = add(2)
    with q._connect() as conn:
        if case == "project":
            conn.execute("UPDATE tasks SET project='elsewhere' WHERE task_id=?", (other.task_id,))
        if case == "running":
            conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id=?", (other.task_id,))
        if case == "unapproved":
            conn.execute("UPDATE tasks SET verdict='request_changes' WHERE task_id='review-2'")
    if case == "repo":
        q.patch_context(other.task_id, {"repo": "other/repo"})
    if case == "head":
        q.patch_context(other.task_id, {"reviewed_sha": "f" * 40})
    assert [t.task_id for t, _ in batch.candidates(q, owner)] == [owner.task_id]
    batch.at_acquire(q, owner, str(repo))
    assert calls == []
    assert q.get_task(other.task_id).status != "cancelled"


def test_slot_handoff_creates_review_and_supersedes_only_waiting(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    running = add(3, status="in_progress")
    gate = HostLoadGate(on_acquired=lambda: batch.at_acquire(q, owner, str(repo)))
    with pytest.raises(batch.BatchHandoff):
        with _full_suite_slot(gate, {}):
            pytest.fail("constituent suite must not start after handoff")
    assert q.get_task(owner.task_id).status == "cancelled"
    assert q.get_task("test-2").status == "cancelled"
    assert q.get_task(running.task_id).status == "in_progress"
    review = next(t for t in q.list_tasks() if t.task_id.startswith("review-integration-"))
    assert review.context["agent_override"] == "chatgpt"
    assert len(review.context["constituent_prs"]) == 2
    builder = q.get_task(review.context["prev_task_id"])
    assert builder.status == "completed" and builder.task_type == "implement"
    assert q.get_attribution(builder.task_id)["agent"] == "script"
    body = next(c[1] for c in calls if c[0] == "body")
    assert body.startswith(f"Integration-of: #1@{heads[0]} #2@{heads[1]}\n")
    assert "Refs #1" in body and "Fixes" not in body
    assert any("re-enqueue" in n for n in notices)
    # The same gate invokes formation only once, even for base/rerun slots.
    assert gate.on_acquired is None


def test_union_failure_drops_once_then_notifies_all(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(constituent_prs=[{"pr": i + 1, "head_sha": sha}
                                       for i, sha in enumerate(heads)],
                        auto_batch_attempt=0, auto_batch_source_tasks=["test-1", "test-2", "test-3"])
    retries = []
    monkeypatch.setattr(batch, "publish_review", lambda q, t, p, e, **kw: retries.append((e, kw)))
    assert batch.failed(q, task, str(repo))
    assert retries == [(task.context["constituent_prs"][:-1], {"attempt": 1})]
    task.context["auto_batch_attempt"] = 1
    assert batch.failed(q, task, str(repo))
    assert len(retries) == 1
    assert any("test-1, test-2, test-3" in n and "Re-enqueue" in n for n in notices)
    assert any("not proven culpable" in n for n in notices)


def test_publication_failure_preserves_original_tests(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    monkeypatch.setattr(batch, "publish_review", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    batch.at_acquire(q, owner, str(repo))
    assert q.get_task(owner.task_id).status == "in_progress"
    assert q.get_task("test-2").status == "pending"
    assert any("offline" in n and "re-enqueue" in n for n in notices)


def test_close_skips_moved_constituents(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, constituent_prs=[{"pr": 1, "head_sha": "f" * 40}])
    batch.close_superseded(q, task)
    assert not any(c[:2] == ("pr", "close") for c in calls)
    assert any("moved after approval" in n for n in notices)


def test_review_cascade_preserves_pins_retry_budget_and_priority(setup):
    from agent_crew.pipeline import auto_enqueue_test
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_id.startswith("review-integration-"))
    q.submit_result(review.task_id, TaskResult(task_id=review.task_id, status="completed",
                    summary="union approved", verdict="approve", pr_number=100))
    test_id = auto_enqueue_test(q, review.task_id, pr_state_fn=lambda _: "open", repo_cwd=str(repo))
    assert test_id
    test = q.get_task(test_id)
    assert test.priority == 1
    for key in ("reviewed_sha", "constituent_prs", "auto_batch_attempt", "auto_batch_source_tasks"):
        assert test.context[key] == review.context[key]
    assert test.context["prev_task_id"] == review.task_id
    from agent_crew.script_tester import integration_test_task
    assert integration_test_task(test, str(repo), "agent_crew")


def test_supersession_does_not_cross_repository_even_with_same_pr_and_sha(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    q.enqueue(TaskRequest(task_id="foreign", task_type="test", description="Other repo",
        project="agent_crew", pr_number=2,
        context={"repo": "foreign/repo", "reviewed_sha": heads[1], "prev_task_id": "review-2",
                 "allow_duplicate_review": True}))
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    assert q.get_task("foreign").status == "pending"


def test_cancel_race_does_not_kill_new_executor(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    real_cancel = q.cancel

    def raced_cancel(task_id, **kwargs):
        if task_id == "test-2":
            with q._connect() as conn:
                conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id='test-2'")
        return real_cancel(task_id, **kwargs)

    monkeypatch.setattr(q, "cancel", raced_cancel)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    assert q.get_task("test-2").status == "in_progress"


def test_acquisition_callback_runs_under_lock_and_handoff_releases_it(tmp_path):
    import fcntl
    import os
    path = Path(os.environ["AGENT_CREW_HOST_SUITE_LOCK"])
    observed = []

    def acquired():
        with path.open("a+") as competing:
            with pytest.raises(BlockingIOError):
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        observed.append(True)
        raise batch.BatchHandoff("union")

    with pytest.raises(batch.BatchHandoff):
        with _full_suite_slot(HostLoadGate(on_acquired=acquired), {}):
            pytest.fail("no constituent suite")
    with path.open("a+") as competing:
        fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(competing, fcntl.LOCK_UN)
    assert observed == [True]


def test_successful_merge_closes_unchanged_constituents(setup):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, pr_number=100,
                        constituent_prs=[{"pr": 1, "head_sha": heads[0]}])
    batch.close_superseded(q, task)
    closing = next(c for c in calls if c[:2] == ("pr", "close"))
    assert closing[2] == "1" and "Refs #100" in closing[-1]
    assert "Fixes" not in closing[-1]


def test_retry_publication_failure_notifies_exact_source_tasks(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, auto_batch_source_tasks=["test-1", "test-2"],
        constituent_prs=[{"pr": i + 1, "head_sha": sha} for i, sha in enumerate(heads[:2])])
    def unavailable(*args, **kwargs):
        raise RuntimeError("publication unavailable")
    monkeypatch.setattr(batch, "publish_review", unavailable)
    assert batch.failed(q, task, str(repo))
    assert any("publication unavailable" in n and "test-1, test-2" in n for n in notices)


def test_execute_propagates_handoff_without_fabricating_result(setup, monkeypatch):
    from agent_crew import script_tester as tester
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    monkeypatch.setattr(tester, "resolve_refs", lambda *a, **k: (heads[0], heads[0]))
    monkeypatch.setattr(tester, "pr_base_branch", lambda *a: "main")
    def handoff(*args, **kwargs):
        raise batch.BatchHandoff("union")
    monkeypatch.setattr(tester, "run_script_test", handoff)
    with pytest.raises(batch.BatchHandoff):
        tester.execute_test_task(task, repo=str(repo), state={}, cache_dir=str(repo / "cache"))


def test_expected_head_cannot_override_actual_approved_sha(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    other = add(2)
    q.patch_context(other.task_id, {"expected_head_sha": heads[2]})
    q.patch_context("review-2", {"expected_head_sha": heads[2]})
    assert [row.task_id for row, _ in batch.candidates(q, owner)] == [owner.task_id]
