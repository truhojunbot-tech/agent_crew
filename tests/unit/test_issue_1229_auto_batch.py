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
    (tmp_path / "state.json").write_text(json.dumps({"project": "agent_crew", "role_agents": {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"}}))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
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

    prs = {i + 1: {"number": i + 1, "state": "open", "merged": False,
        "head": {"sha": sha, "ref": f"pr-{i+1}"},
        "base": {"ref": "main", "repo": {"full_name": "owner/repo"}}, "body": ""}
        for i, sha in enumerate(heads)}

    def gh(repo_slug, *args):
        gh_calls.append(args)
        assert repo_slug == "owner/repo"
        if args[:2] == ("pr", "list"):
            branch = args[args.index("--head") + 1]
            return json.dumps([{"number": n} for n, data in prs.items() if data["head"]["ref"] == branch])
        if args[:2] == ("pr", "create"):
            body = Path(args[args.index("--body-file") + 1]).read_text()
            branch = args[args.index("--head") + 1]
            head = git("ls-remote", "origin", f"refs/heads/{branch}").split()[0]
            pr = max(100, max(prs) + 1)
            prs[pr] = {"number": pr, "state": "open", "merged": False,
                "head": {"sha": head, "ref": branch}, "body": body,
                "base": {"ref": "main", "repo": {"full_name": "owner/repo"}}}
            gh_calls.append(("body", body))
            return f"https://github.com/owner/repo/pull/{pr}"
        if args[:2] == ("pr", "close"):
            prs[int(args[2])]["state"] = "closed"
            return ""
        if args[:2] == ("pr", "reopen"):
            prs[int(args[2])]["state"] = "open"
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(batch, "_gh", gh)
    monkeypatch.setattr(batch, "_pr", lambda slug, pr: json.loads(json.dumps(prs[pr])))
    monkeypatch.setattr("agent_crew.github.pr_state", lambda pr, **k: prs[pr]["state"])
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda pr, **k: prs[pr]["head"]["sha"])
    queue._fixture_prs = prs

    # Test double for the #1179 A06B accepted-attempt contract, which the
    # repository does not serve yet (production leaves the reader None, so
    # nothing is eligible there). In this fixture every recorded dispatch is,
    # by construction, the single attempt whose result is accepted; tests that
    # need an unproven attempt pop the entry.
    attempts = {}
    real_record_dispatch = queue.record_dispatch

    def recording_dispatch(task_id, *args, **kwargs):
        attempts[task_id] = kwargs.get("agent")
        return real_record_dispatch(task_id, *args, **kwargs)

    monkeypatch.setattr(queue, "record_dispatch", recording_dispatch)
    monkeypatch.setattr(batch, "ACCEPTED_ATTEMPT_READER", lambda q, task_id: attempts.get(task_id))
    queue._fixture_attempts = attempts

    def finish(task, result, agent):
        queue.enqueue(task)
        claimed = queue.dequeue(agent=agent, role={"implement": "implementer", "review": "reviewer"}[task.task_type],
            skip_task_ids={t.task_id for t in queue.list_tasks() if t.task_id != task.task_id})
        assert claimed and claimed.task_id == task.task_id
        nonce = queue.record_dispatch(task.task_id, channel="api", agent=agent, target="fixture")
        assert queue.start_execution(task.task_id, nonce, presenter=agent)["go"]
        queue.record_attribution(task_id=task.task_id, project=task.project, agent=agent,
            role="implementer" if task.task_type == "implement" else "reviewer", task_type=task.task_type,
            worktree_path=str(repo), git_branch=task.branch, status="in_progress", provider_session_id=None)
        queue.submit_result(task.task_id, result, nonce=nonce, presenter=agent)

    def add(i, *, status="pending", repo_slug="owner/repo", project="agent_crew", risk=2):
        common = {"repo": repo_slug, "pr_number": i, "risk_tier": risk, "issue": i,
            "risk_declaration": {"safety_or_live_change": False, "broad_architecture_change": False,
                "human_gate_required": risk == 3, "bounded_routine_fix": risk < 3,
                "declaration_source": "explicit", "confidence": "high"}}
        impl = TaskRequest(task_id=f"impl-{i}", task_type="implement", description="Implementation",
                           project=project, branch=f"pr-{i}", context=common, pr_number=i)
        finish(impl, TaskResult(task_id=impl.task_id, status="completed", summary="implemented",
            branch=f"pr-{i}", commit=heads[i-1], pr_number=i), "codex")
        context = {**common, "reviewed_sha": heads[i-1], "lineage_root_task_id": impl.task_id}
        review = TaskRequest(task_id=f"review-{i}", task_type="review", description="Review",
            project=project, branch=f"pr-{i}", context={**context, "prev_task_id": impl.task_id}, pr_number=i)
        finish(review, TaskResult(task_id=review.task_id, status="completed",
            summary="approved", verdict="approve", pr_number=i), "chatgpt")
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
    assert q.get_task(owner.task_id).status == "pending"
    assert q.get_task("test-2").status == "pending"
    assert q.get_task(running.task_id).status == "in_progress"
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    assert review.context["agent_override"] == "chatgpt"
    assert len(review.context["constituent_prs"]) == 2
    builder = q.get_task(review.context["prev_task_id"])
    assert builder.status == "completed" and builder.task_type == "implement"
    assert q.get_attribution(builder.task_id)["agent"] == "script"
    body = next(c[1] for c in calls if c[0] == "body")
    assert body.startswith(f"Integration-of: #1@{heads[0]} #2@{heads[1]}\n")
    assert "Refs #1" in body and "Fixes" not in body
    approve_union(q, review)
    assert q.get_task(owner.task_id).status == "cancelled"
    assert q.get_task("test-2").status == "cancelled"
    assert q.get_task(running.task_id).status == "in_progress"
    # The same gate invokes formation only once, even for base/rerun slots.
    assert gate.on_acquired is None


def test_union_failure_drops_once_then_notifies_all(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(constituent_prs=[{"pr": i + 1, "head_sha": sha}
                                       for i, sha in enumerate(heads)],
                        auto_batch_attempt=0, auto_batch_source_tasks=["test-1", "test-2", "test-3"])
    task.context["auto_batch_sources"] = [{"task_id": f"test-{i+1}", "pr": i+1} for i in range(3)]
    retries = []
    monkeypatch.setattr(batch, "publish_review", lambda q, t, p, e, **kw: retries.append((e, kw)))
    assert batch.failed(q, task, str(repo), failure_result(task))
    assert retries == [(task.context["constituent_prs"][:-1], {"attempt": 1})]
    task.context["auto_batch_attempt"] = 1
    assert batch.failed(q, task, str(repo), failure_result(task))
    assert len(retries) == 1
    assert any("test-1, test-2, test-3" in n and "re-enqueue" in n for n in notices)
    assert any("not causal blame" in n for n in notices)


def test_publication_failure_preserves_original_tests(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    monkeypatch.setattr(batch, "publish_review", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    batch.at_acquire(q, owner, str(repo))
    assert q.get_task(owner.task_id).status == "in_progress"
    assert q.get_task("test-2").status == "pending"
    assert any("offline" in n and "Original tests retained" in n for n in notices)


def test_close_skips_moved_constituents(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, constituent_prs=[{"pr": 1, "head_sha": "f" * 40}])
    batch.close_superseded(q, task)
    assert not any(c[:2] == ("pr", "close") for c in calls)
    assert any("closure held" in n for n in notices)


def test_review_cascade_preserves_pins_retry_budget_and_priority(setup):
    from agent_crew.pipeline import auto_enqueue_test
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    test_id = approve_union(q, review)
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
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    approve_union(q, review)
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
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    approve_union(q, review)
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
    task = merged_union(setup)
    assert batch.close_superseded(q, task, str(repo))
    closing = next(c for c in calls if c[:2] == ("pr", "close"))
    assert closing[2] == "1" and "Refs #100" in closing[-1]
    assert "Fixes" not in closing[-1]


def test_retry_publication_failure_notifies_exact_source_tasks(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, auto_batch_source_tasks=["test-1", "test-2"],
        constituent_prs=[{"pr": i + 1, "head_sha": sha} for i, sha in enumerate(heads[:2])])
    task.context["auto_batch_sources"] = [{"task_id": f"test-{i+1}", "pr": i+1} for i in range(2)]
    def unavailable(*args, **kwargs):
        raise RuntimeError("publication unavailable")
    monkeypatch.setattr(batch, "publish_review", unavailable)
    assert batch.failed(q, task, str(repo), failure_result(task))
    assert any("publication unavailable" in n and "test-1, test-2" in n for n in notices)


def test_execute_propagates_handoff_without_fabricating_result(setup, monkeypatch, unprotected_pr_destination):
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


def accept_task(q, task, result, agent):
    claimed = q.dequeue(agent=agent, role={"test": "tester", "review": "reviewer"}[task.task_type],
        skip_task_ids={t.task_id for t in q.list_tasks() if t.task_id != task.task_id})
    assert claimed and claimed.task_id == task.task_id
    nonce = q.record_dispatch(task.task_id, channel="api", agent=agent, target="fixture")
    assert q.start_execution(task.task_id, nonce, presenter=agent)["go"]
    q.record_attribution(task_id=task.task_id, project=task.project, agent=agent,
        role="reviewer" if task.task_type == "review" else "tester", task_type=task.task_type,
        worktree_path="", git_branch=task.branch, status="in_progress", provider_session_id=None)
    q.submit_result(task.task_id, result, nonce=nonce, presenter=agent)


def approve_union(q, review):
    from agent_crew.pipeline import auto_enqueue_test
    accept_task(q, review, TaskResult(task_id=review.task_id, status="completed",
        summary="approved", verdict="approve", pr_number=review.pr_number), "chatgpt")
    return auto_enqueue_test(q, review.task_id, pr_state_fn=lambda _: "open")


def failure_result(task):
    return TaskResult(task_id=task.task_id, status="failed", summary="failure", pr_number=task.pr_number,
        error_info={"kind": "test_failure", "script_test": {"outcome": "FAILED", "reason": "new_failures",
            "head_sha": task.context["reviewed_sha"], "new_failures": ["tests/test_bad.py::test_bad"],
            "head": {"exit_code": 1, "timed_out": False}}})


def formed_union(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    assert len(batch.candidates(q, owner)) == 2
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    return q.get_task(approve_union(q, review))


def merged_union(setup):
    from agent_crew.script_tester import _receipt_digest
    q, repo, git, heads, add, notices, calls = setup
    task = formed_union(setup)
    head = task.context["reviewed_sha"]
    expected = {"head_sha": head, "base_sha": git("rev-parse", "origin/main"),
                "tree_hash": git("rev-parse", f"{head}^{{tree}}"),
                "suite_command": "pytest -q", "env_fingerprint": "fixture-env"}
    receipt = {**expected, "version": 1, "outcome": "PASSED",
               "counts": {"passed": 1, "failed": 0, "new_failures": 0}}
    receipt["digest"] = _receipt_digest(receipt)
    record = {**expected, "outcome": "PASSED", "receipt": receipt}
    accept_task(q, task, TaskResult(task_id=task.task_id, status="completed", summary="pass",
        pr_number=task.pr_number, error_info={"script_test": record}), "script")
    q.patch_context(task.task_id, {"auto_batch_merge_evidence": {
        "expected": expected, "receipt_digest": receipt["digest"]}})
    git("checkout", "main")
    git("merge", "--no-ff", "--no-edit", head)
    merge = git("rev-parse", "HEAD")
    git("push", "origin", "main")
    q._fixture_prs[task.pr_number].update(merged=True, state="closed", merge_commit_sha=merge)
    return q.get_task(task.task_id)


# ── #1229 r2: attempt-bound independence, standing verdict, no stranded sources ──

def test_contract_accepted_attempts_are_eligible(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    assert batch.accepted_attempt(q, "review-2") == "chatgpt"
    assert batch.accepted_attempt(q, "impl-2") == "codex"
    assert batch.eligibility(q, q.get_task("test-2"))[1] is None
    assert [row.task_id for row, _ in batch.candidates(q, owner)] == ["test-1", "test-2"]


# ── #1229 r3: fail closed until the #1179 A06B accepted-attempt contract exists ──

def test_accepted_attempt_seam_is_unserved_by_default():
    """Production: no reader is wired, so no attempt is ever proven."""
    assert batch.ACCEPTED_ATTEMPT_READER is None
    assert batch.accepted_attempt(None, "any-task") is None


def _exec_events(q, task_id, event):
    with q._connect() as conn:
        rows = conn.execute("SELECT fields FROM task_exec_events WHERE task_id=? AND event=?",
                            (task_id, event)).fetchall()
    return [json.loads(r["fields"] or "{}") for r in rows]


def test_clean_single_dispatch_is_not_eligible_without_contract(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    monkeypatch.setattr(batch, "ACCEPTED_ATTEMPT_READER", None)
    owner = add(1, status="in_progress")
    add(2)
    # Everything the old inference keyed on is in place and clean...
    for task_id, agent in (("review-2", "chatgpt"), ("impl-2", "codex")):
        assert q.get_dispatch_attempt(task_id) == (1, agent)
        assert q.get_attribution(task_id)["agent"] == agent
        assert q.get_attribution(task_id)["outcome"] == "completed"
    # ...and it proves nothing: typed reason, no candidates, normal test path.
    assert batch.eligibility(q, q.get_task("test-2")) == (None, batch.ACCEPTED_ATTEMPT_UNPROVEN)
    assert batch.eligibility(q, q.get_task("test-1")) == (None, batch.ACCEPTED_ATTEMPT_UNPROVEN)
    assert batch.candidates(q, owner) == []
    before = {t.task_id: (t.status, t.context) for t in q.list_tasks()}
    assert batch.at_acquire(q, owner, str(repo)) is None
    assert calls == []
    assert {t.task_id: (t.status, t.context) for t in q.list_tasks()} == before
    assert q.get_task("test-1").status == "in_progress"
    assert q.get_task("test-2").status == "pending"
    assert not any(t.task_id.startswith("build-integration-") for t in q.list_tasks())
    assert _exec_events(q, "test-1", "integration_batch_ineligible") == [
        {"reason": batch.ACCEPTED_ATTEMPT_UNPROVEN}]
    assert q.dequeue(agent="script", role="tester").task_id == "test-2"


@pytest.mark.parametrize("case", ["reviewer_unproven", "author_unproven", "reviewer_in_author_family"])
def test_dispatch_and_attribution_rows_are_not_attempt_proof(setup, case):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    if case == "reviewer_unproven":
        q._fixture_attempts.pop("review-2")
    if case == "author_unproven":
        q._fixture_attempts.pop("impl-2")
    if case == "reviewer_in_author_family":
        # The accepted attempt was codex — the author's family — while the
        # task-level row still says chatgpt.
        q._fixture_attempts["review-2"] = "codex"
    # The dispatch counter and attribution rows are untouched and clean.
    assert q.get_dispatch_attempt("review-2") == (1, "chatgpt")
    assert q.get_attribution("review-2")["agent"] == "chatgpt"
    expected = (batch.REVIEWER_NOT_INDEPENDENT if case == "reviewer_in_author_family"
                else batch.ACCEPTED_ATTEMPT_UNPROVEN)
    assert batch.eligibility(q, q.get_task("test-2")) == (None, expected)
    assert [row.task_id for row, _ in batch.candidates(q, owner)] == [owner.task_id]
    batch.at_acquire(q, owner, str(repo))
    assert calls == []
    assert q.get_task("test-2").status == "pending"
    assert "auto_batch_wait" not in q.get_task("test-2").context


@pytest.mark.parametrize("case", ["contradicted", "superseded"])
def test_withdrawn_source_approval_is_not_eligible(setup, case):
    import time
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    other = add(2)
    # A later review row on the same PR (the duplicate-review gate refuses a
    # second enqueue, so copy the row the way a re-review leaves it).
    context = {**q.get_task("review-2").context,
               **({"superseded_review": "review-2"} if case == "superseded" else {})}
    with q._connect() as conn:
        conn.execute("CREATE TEMP TABLE later AS SELECT * FROM tasks WHERE task_id='review-2'")
        conn.execute("UPDATE later SET task_id='review-2-later', context=?, verdict=?, "
                     "status_changed_at=?", (json.dumps(context),
                     "request_changes" if case == "contradicted" else "approve", time.time() + 60))
        if case == "superseded":
            # Pending re-review of a newer head: not a verdict on this commit.
            conn.execute("UPDATE later SET status='pending', verdict=NULL")
        conn.execute("INSERT INTO tasks SELECT * FROM later")
    assert [row.task_id for row, _ in batch.candidates(q, owner)] == [owner.task_id]


def _invalid_union_leaves_source_waiting(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    # test-2's proof no longer holds once the union is admitted (its reviewer's
    # accepted attempt is no longer proven): #1148 must skip it, leaving a
    # live union row that does not cover the source.
    q._fixture_attempts.pop("review-2")
    union = q.get_task(approve_union(q, review))
    assert union.status == "pending"
    assert q.get_task("test-1").status == "cancelled"
    source = q.get_task("test-2")
    assert source.status == "pending" and source.context["auto_batch_wait"]["review_id"] == review.task_id
    return q, union, review


def test_noop_supersede_does_not_strand_source_test(setup):
    q, union, review = _invalid_union_leaves_source_waiting(setup)
    wait = q.get_task("test-2").context["auto_batch_wait"]
    q.patch_context("test-2", {"auto_batch_wait": {**wait, "expires_at": 0}})
    batch.recover_waits(q)
    source = q.get_task("test-2")
    assert source.status == "pending"
    assert "auto_batch_wait" not in source.context
    assert source.context.get("push_refusal_reason") != "integration_review"
    # The union keeps running for what it does cover; nothing is cancelled.
    assert q.get_task(union.task_id).status == "pending"
    assert not q.get_task(review.task_id).context.get("auto_batch_abandoned")
    # The release disposition is complete: no producer marker to rejoin through.
    assert "auto_batch_producer" not in source.context
    released = _exec_events(q, "test-2", "integration_review_released")
    assert released and released[-1]["review_id"] == review.task_id
    assert released[-1]["producer"].startswith("build-integration-")
    assert released[-1]["replacement_unusable"] is True


def _claim(q, task_id):
    """The slot owner's claim, as the script tester holds it when at_acquire runs."""
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id=?", (task_id,))
    return q.get_task(task_id)


def _unclaim(q, task_id):
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET status='pending' WHERE task_id=?", (task_id,))


def test_released_source_runs_ordinary_suite_on_repeated_real_claims(setup):
    """#1229 r3 P1 #2: no producer rejoin loop across real host-slot acquisitions."""
    q, repo, git, heads, add, notices, calls = setup
    q, union, review = _invalid_union_leaves_source_waiting(setup)
    producer_id = q.get_task("test-2").context["auto_batch_producer"]
    assert q.get_task(producer_id).status == "completed"
    wait = q.get_task("test-2").context["auto_batch_wait"]
    q.patch_context("test-2", {"auto_batch_wait": {**wait, "expires_at": 0}})
    batch.recover_waits(q)
    rows = {t.task_id for t in q.list_tasks()}
    for _ in range(3):
        owner = _claim(q, "test-2")
        # Real repo path: artifact/remote recovery would succeed here, so the
        # only thing standing between this claim and a rejoin is the fix.
        assert batch.at_acquire(q, owner, str(repo)) is None
        source = q.get_task("test-2")
        assert source.status == "in_progress"          # suite proceeds; not requeued
        assert "auto_batch_wait" not in source.context
        assert "auto_batch_producer" not in source.context
        assert source.context.get("push_refusal_reason") != "integration_review"
        _unclaim(q, "test-2")                           # slot lost; claimed again
    assert {t.task_id for t in q.list_tasks()} == rows   # no new producer, review or test
    assert not _exec_events(q, "test-2", "integration_review_wait")[1:]  # the one original deferral only
    # Other coverage is untouched: the union still runs, test-1 stays superseded.
    assert q.get_task(union.task_id).status == "pending"
    assert not q.get_task(review.task_id).context.get("auto_batch_abandoned")
    assert q.get_task("test-1").status == "cancelled"


def test_rejoin_rechecks_source_proof_before_re_adding_wait(setup):
    """A surviving producer marker alone must not rejoin an unproven source."""
    q, repo, git, heads, add, notices, calls = setup
    q, union, review = _invalid_union_leaves_source_waiting(setup)
    producer_id = q.get_task("test-2").context["auto_batch_producer"]
    wait = q.get_task("test-2").context["auto_batch_wait"]
    q.patch_context("test-2", {"auto_batch_wait": {**wait, "expires_at": 0}})
    batch.recover_waits(q)
    q.patch_context("test-2", {"auto_batch_producer": producer_id})  # marker left behind
    owner = _claim(q, "test-2")
    assert batch.at_acquire(q, owner, str(repo)) is None
    source = q.get_task("test-2")
    assert source.status == "in_progress" and "auto_batch_wait" not in source.context
    assert _exec_events(q, "test-2", "integration_rejoin_refused") == [
        {"producer": producer_id, "reason": batch.ACCEPTED_ATTEMPT_UNPROVEN}]
    assert q.get_task(union.task_id).status == "pending"


def test_proven_source_claimed_during_formation_rejoins_union(setup):
    """The legitimate rejoin path still works for a source whose proof holds."""
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    # test-2 was claimed mid-formation: its CAS deferral did not land, but the
    # producer marker did.
    ctx = q.get_task("test-2").context
    for key in ("auto_batch_wait", "push_refusal_reason", "push_not_before"):
        ctx.pop(key, None)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=?, status='in_progress' WHERE task_id='test-2'",
                     (json.dumps(ctx),))
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, q.get_task("test-2"), str(repo))
    source = q.get_task("test-2")
    assert source.status == "pending"
    assert source.context["auto_batch_wait"]["review_id"] == review.task_id
    assert source.context["auto_batch_producer"] == review.context["prev_task_id"]
    assert len([t for t in q.list_tasks() if t.task_id.startswith("build-integration-")]) == 1


def test_supersede_that_cancels_nothing_releases_wait(setup, monkeypatch):
    q, union, review = _invalid_union_leaves_source_waiting(setup)
    monkeypatch.setattr(batch.union_tests, "supersede", lambda queue, task: [])
    batch.recover_waits(q)
    assert "auto_batch_wait" not in q.get_task("test-2").context


def test_supersede_that_covers_source_keeps_wait(setup, monkeypatch):
    q, union, review = _invalid_union_leaves_source_waiting(setup)
    monkeypatch.setattr(batch.union_tests, "supersede", lambda queue, task: ["test-2"])
    batch.recover_waits(q)
    assert q.get_task("test-2").context["auto_batch_wait"]["review_id"] == review.task_id
