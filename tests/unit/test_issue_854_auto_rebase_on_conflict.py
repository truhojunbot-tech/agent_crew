"""#854: a script-test squash conflict gets one reviewed rebase round."""

import sqlite3
import subprocess

import pytest
from fastapi.testclient import TestClient

from agent_crew.pipeline import verify_rebase_artifact
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


PR = 854
HEAD_1 = "a" * 40
HEAD_2 = "b" * 40


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    import agent_crew.github as github
    import agent_crew.script_tester as script_tester
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *args, **kwargs: "main")
    monkeypatch.setattr(github, "pr_state", lambda *args, **kwargs: "open")
    head = {"sha": HEAD_1}
    monkeypatch.setattr(github, "pr_head_sha", lambda *args, **kwargs: head["sha"])
    db = str(tmp_path / "tasks.db")
    notices = []
    app = create_app(db, worktree_map={"implementer": str(tmp_path / "verifier")},
                     project="agent_crew", pane_map={},
                     watchdog_disabled=True, anomaly_disabled=True,
                     identity_required=False,
                     coordinator_notify_fn=lambda message: notices.append(message) or True)
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="test-original", task_type="test", description="Test PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"pr_number": PR, "reviewed_sha": HEAD_1,
                 "base_branch": "main", "repo": "owner/repo", "issue": 854,
                 "risk_tier": 2, "implementer_agent": "codex",
                 "reviewer_agent": "claude"}), ingress="http.tasks")
    with TestClient(app) as client:
        yield client, queue, notices, head


def _conflict(client, task_id="test-original", head=HEAD_1, reason="merge_conflict", base=HEAD_2):
    return client.post(f"/tasks/{task_id}/result", json={
        "task_id": task_id, "status": "failed",
        "summary": f"script test FAILED ({reason})", "pr_number": PR,
        "error_info": {"reason": f"script_test_{reason}", "final": True,
                       "script_test": {"outcome": "FAILED", "reason": reason,
                                       "head_sha": head, "base_sha": base}},
    })


def _rebase_rounds(queue):
    return [task for task in queue.list_tasks()
            if task.task_type == "implement"
            and isinstance(task.context, dict)
            and task.context.get("auto_rebase_of")]


def test_conflict_enqueues_one_rebase_round_without_failure_notice(harness):
    client, queue, notices, _ = harness

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    rounds = _rebase_rounds(queue)
    assert len(rounds) == 1
    task = rounds[0]
    assert task.branch == "fix/854-conflict"
    assert task.context["pr_number"] == PR
    assert task.context["prev_task_id"] == "test-original"
    assert task.context["auto_rebase_of"] == "test-original"
    assert task.context["artifact_kind"] == "commit"
    assert task.context["rebase_onto"] == "main"
    assert task.context["rebase_source_sha"] == HEAD_1
    assert task.context["rebase_onto_floor_sha"] == "b" * 40  # #908 dispatch floor
    assert task.context["issue"] == 854
    assert task.context["repo"] == "owner/repo"
    assert task.context["risk_tier"] == 2
    assert "origin/main" in task.description
    assert "push normally" in task.description
    assert notices == []

    record_dispatch_provenance(queue, "test-original")
    replay = _conflict(client)
    assert replay.status_code == 200, replay.text
    assert len(_rebase_rounds(queue)) == 1
    assert notices == []


@pytest.mark.parametrize("pr_state", ["merged", "closed", None])
def test_terminal_or_unknown_pr_does_not_enqueue_rebase(harness, monkeypatch, pr_state):
    import agent_crew.github as github

    client, queue, notices, _ = harness
    monkeypatch.setattr(github, "pr_state", lambda *args, **kwargs: pr_state)

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


@pytest.mark.parametrize("current_head", [HEAD_2, ""])
def test_moved_or_unreadable_pr_head_does_not_enqueue_rebase(harness, current_head):
    client, queue, notices, head = harness
    head["sha"] = current_head

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_second_conflict_on_rebase_lineage_notifies_without_new_round(harness):
    client, queue, notices, head = harness
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    rebase_id = _rebase_rounds(queue)[0].task_id
    queue.enqueue(TaskRequest(
        task_id="review-rebase", task_type="review", description="review rebased PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"prev_task_id": rebase_id, "pr_number": PR,
                 "repo": "owner/repo", "issue": 854, "risk_tier": 2,
                 "reviewed_sha": HEAD_2}), ingress="http.tasks")
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id='review-rebase'")
    queue.enqueue(TaskRequest(
        task_id="test-second", task_type="test", description="test rebased PR",
        branch="fix/854-conflict", project="agent_crew",
        context={"prev_task_id": "review-rebase", "pr_number": PR,
                 "repo": "owner/repo", "issue": 854, "risk_tier": 2,
                 "reviewed_sha": HEAD_2}), ingress="http.tasks")
    head["sha"] = HEAD_2

    record_dispatch_provenance(queue, "test-second")
    response = _conflict(client, "test-second", HEAD_2)

    assert response.status_code == 200, response.text
    assert len(_rebase_rounds(queue)) == 1
    assert len(notices) == 1
    assert "auto_rebase_already_attempted" in notices[0]


def test_kill_switch_preserves_old_terminal_notice(harness, monkeypatch):
    client, queue, notices, _ = harness
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_other_not_run_reason_is_unchanged(harness):
    client, queue, notices, _ = harness

    record_dispatch_provenance(queue, "test-original")
    response = _conflict(client, reason="exit_code_2")

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert len(notices) == 1 and "lineage_end" in notices[0]


def test_rebase_round_commit_passes_existing_artifact_verifier(tmp_path):
    def git(cwd, *args):
        return subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
             *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    git(work, "checkout", "-q", "-b", "main")
    (work / "base.txt").write_text("base\n")
    git(work, "add", "base.txt")
    git(work, "commit", "-q", "-m", "base")
    git(work, "push", "-q", "origin", "main")
    git(work, "checkout", "-q", "-b", "fix/854-conflict")
    (work / "feature.txt").write_text("feature\n")
    git(work, "add", "feature.txt")
    git(work, "commit", "-q", "-m", "feature")
    source = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", "origin", "fix/854-conflict")
    verifier = tmp_path / "verifier"
    git(tmp_path, "clone", "-q", str(origin), str(verifier))
    git(work, "checkout", "-q", "main")
    (work / "main.txt").write_text("main moved\n")
    git(work, "add", "main.txt")
    git(work, "commit", "-q", "-m", "main moved")
    git(work, "push", "-q", "origin", "main")
    git(work, "checkout", "-q", "fix/854-conflict")
    git(work, "rebase", "-q", "main")
    commit = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", "--force", "origin", "fix/854-conflict")
    task = TaskRequest(
        task_id="rebase-pr854", task_type="implement", description="rebase",
        branch="fix/854-conflict", context={"rebase_onto": "main",
                                            "rebase_source_sha": source})
    result = TaskResult(task_id=task.task_id, status="completed", summary="rebased",
                        branch=task.branch, commit=commit)

    passed, detail = verify_rebase_artifact(task, result, repo_cwd=str(verifier))

    assert passed, detail
    assert "origin/main" in detail


def _spent_lineage(queue, verdict="approve", reviewed_sha=HEAD_1):
    queue.enqueue(TaskRequest(
        task_id="impl-original", task_type="implement", description="feature",
        branch="fix/854-conflict", project="agent_crew",
        context={"pr_number": PR, "repo": "owner/repo", "issue": 854, "risk_tier": 2}),
        ingress="http.tasks")
    record_dispatch_provenance(queue, "impl-original", agent="codex")
    queue.record_attribution("impl-original", agent="codex")
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id='impl-original'")
    for task_id, previous, decision in [
        ("review-capped", "impl-original", "request_changes"),
        ("review-approved", "review-capped", verdict),
    ]:
        context = {"pr_number": PR, "repo": "owner/repo", "issue": 854,
                   "risk_tier": 2, "fix_round": 2,
                   "reviewed_sha": reviewed_sha if task_id == "review-approved" else "c" * 40}
        if previous:
            context["prev_task_id"] = previous
        queue.enqueue(TaskRequest(
            task_id=task_id, task_type="review", description="review",
            branch="fix/854-conflict", project="agent_crew", context=context),
            ingress="http.tasks")
        record_dispatch_provenance(queue, task_id, agent="claude")
        queue.record_attribution(task_id, agent="claude")
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute("UPDATE tasks SET status='completed', verdict=? WHERE task_id=?",
                         (decision, task_id))
    queue.record_successor_refusal("review-capped", "fix_budget_exhausted")
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET context=json_set(context, '$.prev_task_id', "
                     "'review-approved', '$.fix_round', 2) WHERE task_id='test-original'")


@pytest.mark.parametrize("verdict,sha", [("request_changes", HEAD_1), ("approve", HEAD_2)])
def test_spent_conflict_requires_matching_approval(harness, verdict, sha):
    client, queue, notices, _ = harness
    _spent_lineage(queue, verdict, sha)
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    assert not _rebase_rounds(queue)
    assert len(notices) == 1 and "auto_rebase_fix_budget_exhausted" in notices[0]


@pytest.mark.parametrize("reason,internal", [
    ("exit_code_2", False), ("exit_code_2", True), ("merge_conflict", False),
])
def test_forged_rebase_cannot_escape_cap(harness, monkeypatch, reason, internal):
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE
    from agent_crew.lineage_human_gate import LineageHumanGateError
    client, queue, _, _ = harness
    _spent_lineage(queue)
    record_dispatch_provenance(queue, "test-original")
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "0")
    assert _conflict(client, reason=reason).status_code == 200
    with pytest.raises(LineageHumanGateError, match="fix_budget_exhausted"):
        queue.enqueue(TaskRequest(
            task_id=f"rebase-pr{PR}-{HEAD_1}", task_type="implement", description="fake",
            branch="fix/854-conflict", project="agent_crew",
            context={"prev_task_id": "test-original", "auto_rebase_of": "test-original",
                     "artifact_kind": "commit", "rebase_source_sha": HEAD_1,
                     "pr_number": PR, "repo": "owner/repo", "issue": 854, "risk_tier": 2}),
            ingress="cascade.fix" if internal else "http.tasks",
            _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE if internal else None)


@pytest.mark.parametrize("verdict_time", [1, 2000000000])
def test_delayed_conflict_after_adverse_verdict(harness, verdict_time):
    client, queue, notices, _ = harness
    _spent_lineage(queue)
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET context=json_set(context, '$.reviewed_sha', ?), "
                     "status_changed_at=? WHERE task_id='review-capped'", (HEAD_1, verdict_time))
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    assert not _rebase_rounds(queue)
    assert "auto_rebase_conflicting_verdict" in notices[0]


@pytest.mark.parametrize("verdict", ["approve", "request_changes", "needs_human", "no_artifact"])
def test_real_resolution(harness, tmp_path, monkeypatch, verdict):
    from agent_crew.pipeline import auto_enqueue_fix

    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    client, queue, notices, head = harness

    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=test",
                               "-c", "user.email=test@example.invalid", *args],
                              capture_output=True, text=True, check=check)

    branch = "fix/854-conflict"
    git("init", "-q", "--bare", "origin.git")
    git("clone", "-q", "origin.git", "work")
    git("-C", "work", "checkout", "-qb", "main")
    path = tmp_path / "work" / "mode"

    def change(value):
        path.write_text(value + "\n")
        git("-C", "work", "add", "mode")
        git("-C", "work", "commit", "-qm", value)
        return git("-C", "work", "rev-parse", "HEAD").stdout.strip()

    change("base")
    git("-C", "work", "checkout", "-qb", branch)
    source = change("feature")
    git("-C", "work", "push", "origin", branch)
    git("-C", "work", "checkout", "main")
    base = change("main")
    git("-C", "work", "push", "origin", "main")
    git("clone", "-q", "origin.git", "verifier")
    git("-C", "work", "checkout", branch)
    head["sha"] = source
    _spent_lineage(queue, reviewed_sha=source)
    queue.patch_context("test-original", {"reviewed_sha": source})
    # Older dispatches may retain only their event (#1050).
    if verdict == "approve":
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute("UPDATE tasks SET dispatched_at=NULL WHERE task_id='review-approved'")
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client, head=source, base=base).status_code == 200
    task, = _rebase_rounds(queue)
    assert task.context["pr_number"] == PR
    assert task.context["artifact_kind"] == "commit"
    assert task.context["fix_round"] == 2
    queue.patch_context(task.task_id, {"worktree_base_sha": source})
    record_dispatch_provenance(queue, task.task_id, agent="codex")
    assert git("-C", "work", "merge", "origin/main", check=False).returncode == 1
    commit = change("main+feature")
    git("-C", "work", "push", "origin", branch)
    head["sha"] = commit
    if verdict == "no_artifact":
        response = client.post(f"/tasks/{task.task_id}/result", json={
            "task_id": task.task_id, "status": "completed", "summary": "stale commit",
            "branch": branch, "commit": source, "pr_number": PR})
        assert response.json()["held"] == "no_artifact"
        assert len(notices) == 1 and "auto_rebase_unreviewed_head" in notices[0]
        assert commit in notices[0] and not queue.has_successor(task.task_id)
        return
    if verdict == "needs_human":
        response = client.post(f"/tasks/{task.task_id}/result", json={
            "task_id": task.task_id, "status": "needs_human", "summary": "check merge"})
        assert response.status_code == 200
        assert len(notices) == 1 and "auto_rebase_unreviewed_head" in notices[0]
        assert commit in notices[0] and not queue.has_successor(task.task_id)
        return
    response = client.post(f"/tasks/{task.task_id}/result", json={
        "task_id": task.task_id, "status": "completed", "summary": "merged",
        "branch": branch, "commit": commit, "pr_number": PR})
    assert response.status_code == 200 and not response.json().get("held"), response.text
    review, = [t for t in queue.list_tasks() if t.context.get("prev_task_id") == task.task_id]
    assert review.task_type == "review" and review.context["reviewed_sha"] == commit
    assert review.context["fix_round"] == 2
    if verdict == "request_changes":
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute("UPDATE tasks SET status='completed', verdict='request_changes', "
                         "summary='needs changes', findings='[\"regression\"]' WHERE task_id=?",
                         (review.task_id,))
        assert auto_enqueue_fix(queue, review.task_id, pr_state_fn=lambda *a, **kw: "open",
                                head_sha_fn=lambda *a, **kw: commit, suppress_side_effects=True,
                                coordinator_notify_fn=lambda msg: notices.append(msg) or True) is None
        assert "exhausted" in queue.get_task(review.task_id).context["cascade_outcome"]
        assert not queue.has_successor(review.task_id)
        return
    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **kw: True)
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: True)
    record_dispatch_provenance(queue, review.task_id, agent="claude")
    response = client.post(f"/tasks/{review.task_id}/result", json={
        "task_id": review.task_id, "status": "completed",
        "summary": "Independent review approved the merged resolution", "findings": [],
        "verdict": "approve", "pr_number": PR})
    assert response.status_code == 200, response.text
    test, = [t for t in queue.list_tasks() if t.context.get("prev_task_id") == review.task_id]
    assert test.task_type == "test" and test.context["reviewed_sha"] == commit


@pytest.mark.parametrize("invalid", [
    "self_review", "missing_attribution", "no_dispatch", "wrong_branch", "wrong_pr",
])
def test_spent_conflict_requires_independent_same_pr_review(harness, invalid):
    client, queue, notices, _ = harness
    _spent_lineage(queue)
    with sqlite3.connect(queue.db_path) as conn:
        if invalid == "self_review":
            conn.execute("UPDATE task_attribution SET agent='codex' WHERE task_id='review-approved'")
        elif invalid == "missing_attribution":
            conn.execute("DELETE FROM task_attribution WHERE task_id='review-approved'")
        elif invalid == "no_dispatch":
            conn.execute("UPDATE tasks SET dispatched_at=NULL WHERE task_id='review-approved'")
            conn.execute("DELETE FROM task_exec_events WHERE task_id='review-approved' "
                         "AND event='dispatched'")
        elif invalid == "wrong_branch":
            conn.execute("UPDATE tasks SET branch='another' WHERE task_id='review-approved'")
        else:
            conn.execute("UPDATE tasks SET pr_number=123 WHERE task_id='review-approved'")
    record_dispatch_provenance(queue, "test-original")
    assert _conflict(client).status_code == 200
    assert not _rebase_rounds(queue)
    assert len(notices) == 1 and "auto_rebase_" in notices[0]
