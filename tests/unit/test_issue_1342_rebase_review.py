"""#1342 — exercise the conflict producer, result gate and cascade against real Git."""

import subprocess

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester
from agent_crew.pipeline import verify_rebase_artifact
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import provider_family
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_374_artifact_contracts import _commit, _run
from tests.unit.test_issue_854_auto_rebase_on_conflict import (
    PR,
    _conflict,
    _rebase_rounds,
)


@pytest.fixture
def conflict(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    _run(tmp_path, "init", "--bare", str(origin))
    _run(tmp_path, "clone", str(origin), str(work))
    _commit(work, "file", "base\n")
    _run(work, "switch", "-c", "feat")
    source = _commit(work, "file", "feature\n")
    _run(work, "switch", "main")
    _commit(work, "file", "upstream\n")
    _run(work, "push", "origin", "main", "feat")
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a, **k: "main")
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: _run(origin, "rev-parse", "feat"))
    monkeypatch.setattr(github, "post_review_comment", lambda **k: True)
    db = str(tmp_path / "tasks.db")
    notices = []
    app = create_app(db, project="agent_crew", pane_map={}, identity_required=False,
                     watchdog_disabled=True, anomaly_disabled=True,
                     worktree_map={"implementer": str(work)},
                     coordinator_notify_fn=lambda msg: notices.append(msg) or True)
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        "test-original", "test", "Test PR", branch="feat", project="agent_crew",
        context={"pr_number": PR, "reviewed_sha": source, "base_branch": "main",
                 "repo": "owner/repo", "issue": PR, "risk_tier": 2,
                 "implementer_agent": "codex", "reviewer_agent": "claude"}))
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-original")
        assert _conflict(client, head=source).status_code == 200
        task, = _rebase_rounds(queue)
        record_dispatch_provenance(queue, task.task_id, agent="codex")
        _run(work, "switch", "feat")
        assert subprocess.run(["git", "rebase", "main"], cwd=work, check=False).returncode == 1
        (work / "file").write_text("upstream and feature\n")
        _run(work, "add", "file")
        _run(work, "-c", "core.editor=true", "rebase", "--continue")
        new = _run(work, "rev-parse", "HEAD")
        _run(work, "push", "--force-with-lease", "origin", "feat")
        yield client, queue, task, source, new, work, origin, notices


def _post(client, task, status, commit):
    return client.post(f"/tasks/{task.task_id}/result", json={
        "task_id": task.task_id, "status": status, "summary": "rebase result",
        "branch": "feat", "commit": commit, "pr_number": PR})


def test_resolution_gets_independent_review_then_test_on_new_head(conflict):
    client, queue, task, source, new, _work, origin, notices = conflict
    response = _post(client, task, "completed", new)
    assert response.status_code == 200 and "held" not in response.json(), response.text
    assert queue.get_task(task.task_id).status == "completed"
    assert _run(origin, "rev-parse", "feat") == new
    assert not any(t.task_type == "test" for t in queue.list_tasks(status="pending"))
    review, = [t for t in queue.list_tasks() if t.task_type == "review"]
    assert review.context["reviewed_sha"] == new
    assert review.context["prev_task_id"] == task.task_id
    assert source in review.context["instructions"]
    assert provider_family(review.context["agent_override"]) != provider_family(
        review.context["implementer_agent"])
    assert queue.dequeue(role="reviewer", agent="codex") is None
    assert queue.dequeue(role="reviewer", agent="claude").task_id == review.task_id
    record_dispatch_provenance(queue, review.task_id, agent="claude")
    approved = client.post(f"/tasks/{review.task_id}/result", json={
        "task_id": review.task_id, "status": "completed", "pr_number": PR,
        "verdict": "approve", "summary": "Both changes preserved in the resolution."})
    assert approved.status_code == 200, approved.text
    test, = [t for t in queue.list_tasks(status="pending") if t.task_type == "test"]
    assert test.context["prev_task_id"] == review.task_id
    assert test.context["reviewed_sha"] == new
    assert notices == []
    record_dispatch_provenance(queue, test.task_id)
    assert _conflict(client, test.task_id, new).status_code == 200
    assert len(_rebase_rounds(queue)) == 1
    assert not queue.has_successor(test.task_id)
    assert "lineage_end" in notices[0]


@pytest.mark.parametrize("status", ["needs_human", "failed"])
@pytest.mark.parametrize("report_commit", [True, False])
def test_failed_rebase_restores_and_reports_replacement(conflict, status, report_commit):
    client, queue, task, source, new, _work, origin, notices = conflict
    response = _post(client, task, status, new if report_commit else "")
    assert response.status_code == 200, response.text
    assert _run(origin, "rev-parse", "feat") == source
    assert queue.get_task(task.task_id).status == status
    assert not queue.has_successor(task.task_id)
    notice, = notices
    assert "kind=lineage_end" in notice
    assert f"head_replaced={source}->{new} reviewed=false" in notice


def test_later_writer_is_never_overwritten(conflict):
    client, queue, task, _source, new, work, origin, notices = conflict
    later = _commit(work, "file", "later writer\n")
    _run(work, "push", "origin", "feat")
    response = _post(client, task, "failed", new)
    assert response.status_code == 409
    assert _run(origin, "rev-parse", "feat") == later
    assert queue.get_task(task.task_id).status in ("pending", "in_progress")
    assert notices == []


def test_manual_resolution_still_fails_and_restores(conflict):
    client, queue, task, source, new, _work, origin, notices = conflict
    queue.patch_context(task.task_id, {"auto_rebase_of": None})
    response = _post(client, task, "completed", new)
    assert response.json()["held"] == "no_artifact"
    assert "not patch-equivalent" in response.json()["detail"]
    assert _run(origin, "rev-parse", "feat") == source
    assert f"head_replaced={source}->{new} reviewed=false" in notices[0]


def test_auto_rebase_must_be_the_pushed_tip_and_descend_from_target(conflict):
    _, _, task, source, new, work, _origin, _ = conflict
    result = TaskResult(task.task_id, "completed", "resolution", branch="feat", commit=new)
    _commit(work, "more", "later\n")
    _run(work, "push", "origin", "feat")
    assert not verify_rebase_artifact(task, result, repo_cwd=str(work))[0]
    _run(work, "switch", "--detach", source)
    result.commit = _commit(work, "more", "wrong base\n")
    _run(work, "push", "--force-with-lease", "origin", "HEAD:feat")
    ok, detail = verify_rebase_artifact(task, result, repo_cwd=str(work))
    assert not ok and "does not descend" in detail


def test_lease_race_rolls_back_result_without_overwriting_later_push(conflict, monkeypatch):
    from agent_crew import pipeline

    client, queue, task, _, new, work, origin, notices = conflict
    later = _commit(work, "file", "someone else's commit\n")
    git = pipeline._git
    pushes = []

    def race(cwd, *args, **kwargs):
        if args[0] == "push":
            pushes.append(args)
            _run(work, "push", "origin", "feat")
        return git(cwd, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_git", race)
    response = _post(client, task, "needs_human", new)
    assert response.status_code == 409
    assert f"--force-with-lease=refs/heads/feat:{new}" in pushes[0]
    assert _run(origin, "rev-parse", "feat") == later
    assert queue.get_task(task.task_id).status in ("pending", "in_progress")
    assert queue.outbox_get(task.task_id) is None
    assert notices == []


def test_no_push_means_no_replacement_notice(conflict):
    client, _queue, task, source, new, work, origin, notices = conflict
    _run(work, "push", "--force-with-lease", "origin", f"{source}:refs/heads/feat")
    response = _post(client, task, "needs_human", new)
    assert response.status_code == 200
    assert _run(origin, "rev-parse", "feat") == source
    assert "head_replaced" not in notices[0]


def test_dispatcher_failure_restores_before_notice(conflict):
    client, queue, task, source, new, _work, origin, notices = conflict
    assert queue.dequeue(role="implementer", agent="codex").task_id == task.task_id
    assert client.app.state.fail_if_active(task.task_id, "worker exited")
    assert _run(origin, "rev-parse", "feat") == source
    assert f"head_replaced={source}->{new} reviewed=false" in notices[0]


def test_mcp_failure_restores_before_notice(conflict, monkeypatch):
    from tests.unit.test_issue_374_artifact_contracts import _mcp_submit

    _, queue, task, source, new, work, origin, notices = conflict
    monkeypatch.chdir(work)
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda message: notices.append(message) or True)
    result = _mcp_submit(queue.db_path, task_id=task.task_id, status="needs_human",
                         branch="feat", commit=new, pr_number=PR)
    assert result["acknowledged"], result
    assert _run(origin, "rev-parse", "feat") == source
    assert f"head_replaced={source}->{new} reviewed=false" in notices[0]


def test_worker_contract_distinguishes_conflict_round_from_manual_rebase():
    from agent_crew.instructions import generate

    instructions = generate("implementer", "demo", 8105, delivery="dispatcher")
    assert "context.auto_rebase_of" in instructions
    assert "report `completed` for independent review" in instructions
    assert "manual rebase" in instructions and "patch-equivalent" in instructions
    assert "report `needs_human` without pushing" in instructions


def test_review_enqueue_failure_reports_the_unreviewed_head(conflict, monkeypatch):
    client, queue, task, source, new, _, origin, notices = conflict
    monkeypatch.setattr("agent_crew.server._pipeline_auto_enqueue_review", lambda *a, **k: None)
    response = _post(client, task, "completed", "")
    assert response.status_code == 200
    assert _run(origin, "rev-parse", "feat") == new
    assert queue.get_task(task.task_id).status == "completed"
    assert f"head_replaced={source}->{new} reviewed=false" in notices[0]
    assert "restored=true" not in notices[0]
