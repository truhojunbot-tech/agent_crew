"""Union coverage requires declared, pinned, same-project ancestry."""
import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from agent_crew.union_tests import InvalidConstituentsError


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("remote", "add", "origin", "https://github.com/example/project.git")
    git("commit", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "988")
    first = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "989")
    second = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "union")
    union = git("rev-parse", "HEAD")
    git("checkout", "-b", "divergent", base)
    git("commit", "--allow-empty", "-m", "not in union")
    divergent = git("rev-parse", "HEAD")
    (tmp_path / "state.json").write_text(json.dumps({
        "project": "project", "worktrees": {"tester": str(repo)}}))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue._declared_project = "project"
    notices = []
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda message: notices.append(message) or True)
    return queue, (first, second, union, divergent), notices


def add_test(queue, task_id, pr, sha):
    review_id = "review-" + task_id
    queue.enqueue(TaskRequest(task_id=review_id, task_type="review", description="review",
                              branch=f"pr-{pr}", project="project", pr_number=pr,
                              context={"reviewed_sha": sha}))
    queue.enqueue(TaskRequest(task_id=task_id, task_type="test", description="test",
                              branch=f"pr-{pr}", project="project", pr_number=pr,
                              context={"reviewed_sha": sha, "prev_task_id": review_id}))


def union_task(head, entries):
    return TaskRequest(task_id="test-union-1006", task_type="test", description="union",
                       branch="union", project="project", pr_number=1006,
                       context={"reviewed_sha": head, "constituent_prs": entries})


def test_owner_regression_and_nonancestor(setup):
    queue, (first, second, union, divergent), notices = setup
    ids = ["test-988-contract-v04", "test-review-fix-pr989-keep-param-ids-r0"]
    for task_id, pr, sha in [(ids[0], 988, first), (ids[1], 989, second),
                             ("divergent", 990, divergent)]:
        add_test(queue, task_id, pr, sha)
    queue.enqueue(union_task(union, [
        {"pr": 988, "head_sha": first}, {"pr": 989, "head_sha": second},
        {"pr": 990, "head_sha": divergent}, {"pr": 991, "head_sha": first}]))
    for task_id in ids:
        task = queue.get_task(task_id)
        assert task.status == "cancelled"
        assert task.context["cancel_reason"] == "superseded_by_union:test-union-1006"
        events = queue.get_exec_state(task_id)["events"]
        assert any(event["event"] == "union_superseded" for event in events)
    assert queue.get_task("divergent").status == "pending"
    # #1441: superseded_by_union is a state kind — recorded posted=false, not posted.
    assert notices == []
    recorded = [
        e for task_id in ids for e in queue.get_exec_state(task_id)["events"]
        if e["event"] == "coordinator_notice" and e.get("kind") == "superseded_by_union"
    ]
    assert len(recorded) == 2
    assert all(e["posted"] is False for e in recorded)
    assert all("re-enqueue" in e["detail"] and "not be revived automatically" in e["detail"]
               for e in recorded)
    queue.cancel("test-union-1006")
    assert all(queue.get_task(task_id).status == "cancelled" for task_id in ids)


@pytest.mark.parametrize("case", ["running", "head_mismatch", "not_post_review", "undeclared"])
def test_ineligible_tests_stay_untouched(setup, case):
    queue, (first, second, union, _), notices = setup
    add_test(queue, "constituent", 988, first)
    if case == "running":
        with queue._connect() as conn:
            conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id='constituent'")
    if case == "not_post_review":
        queue.patch_context("constituent", {"prev_task_id": "missing"})
    entries = [{"pr": 989 if case == "undeclared" else 988,
                "head_sha": second if case == "head_mismatch" else first}]
    queue.enqueue(union_task(union, entries))
    assert queue.get_task("constituent").status == ("in_progress" if case == "running" else "pending")
    assert notices == []


@pytest.mark.parametrize("entries", [None, {}, "988", [988], [{"pr": True, "head_sha": "a"*40}],
    [{"pr": 988, "head_sha": "388d574a"}],
    [{"pr": 988, "head_sha": "a"*40, "project": "other"}],
    [{"pr": 988, "head_sha": "a"*40}]*2])
def test_malformed_refused_before_insert(setup, entries):
    queue, (_, _, union, _), _ = setup
    with pytest.raises(InvalidConstituentsError):
        queue.enqueue(union_task(union, entries))
    assert queue.get_task("test-union-1006") is None


def test_context_project_is_not_a_project_source(setup):
    queue, (first, _, union, _), _ = setup
    task = union_task(union, [{"pr": 988, "head_sha": first}])
    task.context["project"] = "other"
    queue.enqueue(task)
    assert queue.get_task(task.task_id).project == queue.queue_project


def test_cross_project_refused_even_in_off_mode(setup):
    queue, (first, _, union, _), _ = setup
    task = union_task(union, [{"pr": 988, "head_sha": first}])
    task.project = "other"
    with pytest.raises(InvalidConstituentsError, match="project mismatch"):
        queue.enqueue(task)
    task.project = "project"
    task.context["repo"] = "example/other"
    with pytest.raises(InvalidConstituentsError, match="repository mismatch"):
        queue.enqueue(task)


def test_http_typed_error(setup):
    queue, _, _ = setup
    app = create_app(db_path=queue._db_path, project="project", identity_required=True,
                     watchdog_disabled=True, anomaly_disabled=True, push_fn=lambda *a, **kw: None)
    with TestClient(app) as client:
        result = client.post("/tasks", headers={"X-Agent-Crew-Project": "project"},
                             json={"task_id": "bad-union", "task_type": "test", "description": "test",
                                   "branch": "union", "project": "project", "pr_number": 1006,
                                   "context": {"constituent_prs": "988"}})
    assert result.status_code == 422, result.text
    assert result.json()["detail"]["error"] == "invalid_constituent_prs"


def test_pipeline_carries_declaration(setup):
    from agent_crew.pipeline import _carry_lineage_intent
    _, (first, _, union, _), _ = setup
    parent = union_task(union, [{"pr": 988, "head_sha": first}])
    review = {}
    _carry_lineage_intent(review, parent, "reviewer")
    parent.context = review
    test = {}
    _carry_lineage_intent(test, parent, "tester")
    assert test["constituent_prs"] == [{"pr": 988, "head_sha": first}]


@pytest.mark.parametrize("mutation", ["status", "head"])
def test_cancel_rechecks_after_ancestry_race(setup, monkeypatch, mutation):
    queue, (first, second, union, _), notices = setup
    add_test(queue, "raced", 988, first)
    real_cancel = queue.cancel

    def raced_cancel(task_id, **kwargs):
        if mutation == "status":
            with queue._connect() as conn:
                conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id=?", (task_id,))
        else:
            queue.patch_context(task_id, {"reviewed_sha": second})
        return real_cancel(task_id, **kwargs)

    monkeypatch.setattr(queue, "cancel", raced_cancel)
    queue.enqueue(union_task(union, [{"pr": 988, "head_sha": first}]))
    assert queue.get_task("raced").status != "cancelled"
    assert notices == []


def test_approved_review_creates_union_test_and_supersedes(setup):
    from agent_crew.pipeline import auto_enqueue_test
    from agent_crew.protocol import TaskResult
    queue, (first, _, union, _), notices = setup
    add_test(queue, "test-988", 988, first)
    queue.enqueue(TaskRequest(
        task_id="review-union", task_type="review", description="review", branch="union",
        project="project", pr_number=1006,
        context={"reviewed_sha": union, "constituent_prs": [{"pr": 988, "head_sha": first}]}))
    queue.submit_result("review-union", TaskResult(
        task_id="review-union", status="completed", summary="approved",
        verdict="approve", findings=[], pr_number=1006))
    test_id = auto_enqueue_test(queue, "review-union", pr_state_fn=lambda _: "open")
    assert test_id == "test-review-union"
    assert queue.get_task("test-988").status == "cancelled"
    assert queue.get_task("test-988").context["cancel_reason"] == f"superseded_by_union:{test_id}"
    assert notices == []
    recorded = [
        e for e in queue.get_exec_state("test-988")["events"]
        if e["event"] == "coordinator_notice" and e.get("kind") == "superseded_by_union"
    ]
    assert len(recorded) == 1 and recorded[0]["posted"] is False


def test_expected_head_outranks_old_review_pin(setup):
    queue, (first, _, union, divergent), notices = setup
    add_test(queue, "repinned", 988, first)
    queue.patch_context("repinned", {"expected_head_sha": divergent})
    queue.enqueue(union_task(union, [{"pr": 988, "head_sha": first}]))
    assert queue.get_task("repinned").status == "pending"
    assert notices == []
