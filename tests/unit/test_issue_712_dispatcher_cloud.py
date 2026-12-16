"""#712: headless dispatcher routes cloud reviews through the existing adapter."""

import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import claude_cloud as cloud
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app


SHA = "a" * 40
SESSION = "session_abc12345"


@pytest.fixture(autouse=True)
def _cloud_checkout_contract(monkeypatch):
    # Headless scheduling tests use a fake .git directory. The git origin,
    # published-branch, and cwd checks have dedicated real-git tests in #744.
    monkeypatch.setattr(cloud, "_validated_cloud_checkout",
                        lambda project, repo, state_path=None: ("/fixture/claude", repo))
    # The headless loop's cloud-reconcile refresh runs in a thread the test
    # cannot join; left alone it reads PR comments via `gh api`, which the
    # GitHub write guard records and fails at teardown (#1076). Tests that
    # reconcile comments pass their own ``pr_comments_fn``.
    monkeypatch.setattr(cloud._github, "pr_comments", lambda *_args, **_kwargs: [])


def _state(tmp_path, reviewer_agent="claude_cloud", reviewer_worktree=True):
    roles = []
    for role, agent in (("implementer", "codex"), ("reviewer", reviewer_agent),
                        ("tester", "gemini")):
        worktree = tmp_path / f"wt_{role}"
        worktree.mkdir()
        (worktree / ".git").mkdir()
        if role != "reviewer" or reviewer_worktree:
            roles.append({"role": role, "agent": agent, "worktree": str(worktree)})
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"project": "agent_crew", "role_agents": {
        "implementer": "codex", "reviewer": reviewer_agent, "tester": "script"},
        "roles": roles}))
    return str(path)


def _enqueue_review(queue, task_id="review-cloud"):
    pr_number = {"review-next": 713, "review-small": 714,
                 "review-large": 715}.get(task_id, 712)
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="review", description="Review pinned PR",
        branch=f"agent/{task_id}", project="agent_crew",
        context={"pr_number": pr_number, "reviewed_sha": SHA, "repo": "owner/repo",
                 "risk_tier": 2},
    ))


def _wait_for(predicate, timeout=10.0):
    # One dispatcher tick takes 1-4s under full-suite load on the gate box
    # (#1076); the bound is generous because a passing wait returns early.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    assert predicate()


def test_headless_dispatcher_launches_enabled_cloud_review(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.delenv("AGENT_CREW_CLOUD_MAX_PER_DAY", raising=False)
    launches = []

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        launches.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": SESSION, "url": f"https://claude.ai/code/{SESSION}"}))

    monkeypatch.setattr(cloud, "_default_run", run)
    app = create_app(queue._db_path, state_path=_state(tmp_path),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: queue.get_task("review-cloud").status == "in_progress"
                  and queue.get_attribution("review-cloud") is not None)
    assert len(launches) == 1
    assert queue.get_attribution("review-cloud")["provider_session_id"] == SESSION
    context = queue.get_task_context("review-cloud")
    assert context["cloud_session_id"] == SESSION
    assert context["cloud_launched_at"] > 0


def test_cloud_daily_cap_uses_durable_launch_count(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue, "review-prior")
    queue.record_attribution(task_id="review-prior", agent="claude_cloud",
                             role="reviewer", task_type="review",
                             provider_session_id=SESSION, started_at=time.time())
    _enqueue_review(queue, "review-next")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_MAX_PER_DAY", "1")
    outcome = cloud.dispatch_cloud_for_role(queue, role="reviewer", task_type="review",
        run_fn=lambda argv: (_ for _ in ()).throw(AssertionError("CLI invoked over cap")))
    assert outcome.skipped_reason == "daily_cap"
    assert queue.get_task("review-next").status == "pending"


def test_cloud_review_without_result_fails_without_same_input_retry(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    task = _enqueue_review(queue)
    task = queue.dequeue(role="reviewer")
    queue.record_dispatch(task.task_id, channel=cloud.DISPATCH_CHANNEL,
                          agent=cloud.CLOUD_PROVIDER_NAME, target="pending")
    monkeypatch.setenv("AGENT_CREW_CLOUD_STALE_SECONDS", "1")
    monkeypatch.setattr(queue, "get_dispatched_at", lambda _: time.time() - 10)
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task",
                        lambda *_args, **_kwargs: None)
    outcome = cloud.reconcile_cloud_dispatch(
        queue, task, pr_comments_fn=lambda *_args, **_kwargs: [],
        submit_review_result_fn=lambda *_args, **_kw: None)
    assert outcome.action == "failed"
    assert queue.get_task(task.task_id).status == "failed"
    assert queue.get_result(task.task_id).verdict is None
    assert queue.get_task(f"retry-{task.task_id}-a1") is None


def test_cloud_review_records_result_verdict_and_end_time(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    task = queue.dequeue(role="reviewer")
    queue.record_dispatch(task.task_id, channel=cloud.DISPATCH_CHANNEL,
                          agent=cloud.CLOUD_PROVIDER_NAME, target="pending")
    queue.patch_context(task.task_id, {"cloud_session_id": SESSION,
                                       "cloud_launched_at": time.time() - 1})
    comment = ("<!-- agent_crew:cloud-review " + json.dumps({
        "task_id": task.task_id, "reviewed_sha": SHA,
        "verdict": "approve", "findings": [],
    }) + " -->")

    outcome = cloud.reconcile_cloud_dispatch(
        queue, task, pr_comments_fn=lambda *_args, **_kw: [{"body": comment}],
        submit_review_result_fn=lambda task_id, result, **_kw: queue.submit_result(task_id, result))

    assert outcome.action == "review_completed"
    assert queue.get_result(task.task_id).verdict == "approve"
    context = queue.get_task_context(task.task_id)
    assert context["cloud_review_verdict"] == "approve"
    assert context["cloud_ended_at"] > context["cloud_launched_at"]


def test_cloud_claim_prefers_largest_review_context(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue, "review-small")
    _enqueue_review(queue, "review-large")
    queue.patch_context("review-small", {"instructions": "x"})
    queue.patch_context("review-large", {"instructions": "x" * 4000})
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": SESSION, "url": f"https://claude.ai/code/{SESSION}"}))

    outcome = cloud.dispatch_cloud_for_role(queue, role="reviewer", task_type="review", run_fn=run)
    assert outcome.task_id == "review-large"
    assert queue.get_task("review-small").status == "pending"


def test_shadow_review_records_cloud_without_replacing_local_verdict(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    task = queue.dequeue(role="reviewer")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": SESSION, "url": f"https://claude.ai/code/{SESSION}"}))

    assert cloud.launch_shadow_review(queue, task, run_fn=run)
    assert queue.get_task_context(task.task_id)["cloud_shadow_session_id"] == SESSION
    comment = ("<!-- agent_crew:cloud-review " + json.dumps({
        "task_id": task.task_id, "reviewed_sha": SHA,
        "verdict": "request_changes", "findings": ["HIGH src/app.py:1 - fix issue"],
    }) + " -->")
    cloud.reconcile_shadow_reviews(queue, pr_comments_fn=lambda *_args, **_kw: [{"body": comment}])
    context = queue.get_task_context(task.task_id)
    assert context["cloud_shadow_verdict"] == "request_changes"
    assert context["cloud_shadow_findings"] == ["HIGH src/app.py:1 - fix issue"]
    assert context["cloud_shadow_ended_at"] > context["cloud_shadow_launched_at"]
    assert queue.get_result(task.task_id) is None
    queue.submit_result(task.task_id, TaskResult(task_id=task.task_id, status="completed",
                                                verdict="approve", summary="local review"))
    cloud.reconcile_shadow_reviews(queue, pr_comments_fn=lambda *_args, **_kw: [])
    assert queue.get_result(task.task_id).verdict == "approve"
    assert queue.get_task_context(task.task_id)["cloud_shadow_local_verdict"] == "approve"


def test_shadow_daily_cap_and_stale_session_leave_local_review_alone(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    task = queue.dequeue(role="reviewer")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_MAX_PER_DAY", "0")
    assert not cloud.launch_shadow_review(queue, task,
        run_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("cloud launched over cap")))
    monkeypatch.delenv("AGENT_CREW_CLOUD_MAX_PER_DAY")
    queue.patch_context(task.task_id, {"cloud_shadow_session_id": SESSION,
                                       "cloud_shadow_launched_at": time.time() - 10,
                                       "cloud_shadow_status": "in_progress"})
    monkeypatch.setenv("AGENT_CREW_CLOUD_STALE_SECONDS", "1")
    cloud.reconcile_shadow_reviews(queue, pr_comments_fn=lambda *_args, **_kw: [])
    assert queue.get_task_context(task.task_id)["cloud_shadow_status"] == "failed"
    assert queue.get_task(task.task_id).status == "in_progress"


def test_disabled_cloud_dispatch_does_not_claim_review(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    outcome = cloud.dispatch_cloud_for_role(queue, role="reviewer", task_type="review",
        run_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("disabled cloud invoked")))
    assert outcome.skipped_reason == "disabled"
    assert queue.get_task("review-cloud").status == "pending"


def test_headless_tick_reconciles_cloud_without_watchdog_loop(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    seen = []
    monkeypatch.setattr(cloud, "reconcile_all_cloud_tasks",
                        lambda *_args, **_kwargs: seen.append("tick"))
    app = create_app(queue._db_path, state_path=_state(tmp_path),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: bool(seen))


def test_headless_shadow_branch_launches_comparison_before_local_run(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    launched = []
    monkeypatch.setattr(cloud, "launch_shadow_review",
                        lambda _queue, task, **_kwargs: launched.append(task.task_id) or True)
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *_args: None)
    app = create_app(queue._db_path, state_path=_state(tmp_path),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: launched == ["review-cloud"])


def test_shadow_requeue_uses_one_paid_session(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_MAX_PER_DAY", "2")
    launched = []
    agents = []

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        launched.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": f"session_{len(launched):08d}",
            "url": f"https://claude.ai/code/session_{len(launched):08d}"}))

    def cooldown(_self, agent):
        agents.append(agent)
        return time.time() + 60 if agent == "claude" else None

    monkeypatch.setattr(cloud, "_default_run", run)
    monkeypatch.setattr("agent_crew.server.QuotaBudgetProvider.active_cooldown_until", cooldown)
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *_args: None)
    app = create_app(queue._db_path, state_path=_state(tmp_path),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: len(agents) >= 3)
    assert agents[:3] == ["claude"] * 3
    assert len(launched) == 1
    assert queue.count_cloud_reviews_started_since(time.time() - 60) == 1


@pytest.mark.parametrize("enabled,shadow,expected_launches", [
    ("1", "1", 1),
    ("0", "0", 0),
])
def test_local_reviewer_gets_one_shadow_across_requeues(
        tmp_path, monkeypatch, enabled, shadow, expected_launches):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", enabled)
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", shadow)
    monkeypatch.delenv("AGENT_CREW_CLOUD_MAX_PER_DAY", raising=False)
    launches = []
    local_dispatches = []

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        launches.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": SESSION, "url": f"https://claude.ai/code/{SESSION}"}))

    def cooldown(_self, agent):
        local_dispatches.append(agent)
        return time.time() + 60 if agent == "claude" else None

    monkeypatch.setattr(cloud, "_default_run", run)
    monkeypatch.setattr("agent_crew.server.QuotaBudgetProvider.active_cooldown_until", cooldown)
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *_args: None)
    app = create_app(queue._db_path, state_path=_state(tmp_path, reviewer_agent="claude"),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: len(local_dispatches) >= 3)
    assert local_dispatches[:3] == ["claude"] * 3
    assert len(launches) == expected_launches
    assert bool(queue.get_task_context("review-cloud").get("cloud_shadow_session_id")) == bool(expected_launches)


def test_shadow_launch_error_does_not_hold_local_reviewer_slot(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    attempts = []
    local_dispatches = []

    def raising_launch(*_args, **_kwargs):
        attempts.append(True)
        raise RuntimeError("shadow launch failed")

    def cooldown(_self, agent):
        local_dispatches.append(agent)
        return time.time() + 60 if agent == "claude" else None

    monkeypatch.setattr(cloud, "launch_shadow_review", raising_launch)
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *_args: None)
    monkeypatch.setattr("agent_crew.server.QuotaBudgetProvider.active_cooldown_until", cooldown)
    app = create_app(queue._db_path, state_path=_state(tmp_path, reviewer_agent="claude"),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: len(attempts) >= 2)
        _wait_for(lambda: len(local_dispatches) >= 2)
    # A second local dispatch requires the first attempt to release its slot.
    assert local_dispatches[:2] == ["claude", "claude"]


def test_cloud_selection_ignores_unclaimable_and_respects_priority(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue, "review-small")
    _enqueue_review(queue, "review-large")
    queue.patch_context("review-large", {"instructions": "x" * 4000,
                                         "agent_override": "gemini"})
    assert "review-small" not in cloud.cloud_review_skip_ids(queue)
    queue.patch_context("review-large", {"agent_override": None,
                                         "push_not_before": time.time() + 60})
    assert "review-small" not in cloud.cloud_review_skip_ids(queue)
    queue.patch_context("review-large", {"push_not_before": 0})
    queue.enqueue(TaskRequest(
        task_id="review-priority", task_type="review", description="urgent review",
        branch="agent/review-priority", project="agent_crew", priority=1,
        context={"pr_number": 716, "reviewed_sha": SHA, "repo": "owner/repo",
                 "risk_tier": 2, "instructions": "short"},
    ))
    assert "review-large" in cloud.cloud_review_skip_ids(queue)
    assert "review-priority" not in cloud.cloud_review_skip_ids(queue)


def test_no_cloud_probe_without_pending_review(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    outcome = cloud.dispatch_cloud_for_role(queue, role="reviewer", task_type="review",
        run_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("probed empty queue")))
    assert outcome.skipped_reason == "no_task"


def test_unsupported_cli_warning_is_rate_limited(tmp_path, monkeypatch, caplog):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    for _ in range(2):
        outcome = cloud.dispatch_cloud_for_role(
            queue, role="reviewer", task_type="review", cli_path="missing-test-cli",
            run_fn=lambda *_args: SimpleNamespace(returncode=1, stdout=""))
        assert outcome.skipped_reason.startswith("cli_unsupported:")
    assert sum("CLI capability probe failed" in row.message for row in caplog.records) == 1


def test_pending_review_reuses_recent_cli_probe(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    probes = []

    def run(argv, **kwargs):
        probes.append(argv)
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(cloud, "_default_run", run)
    for _ in range(2):
        outcome = cloud.dispatch_cloud_for_role(
            queue, role="reviewer", task_type="review", cli_path="cached-test-cli")
        assert outcome.skipped_reason.startswith("cli_unsupported:")
    assert len(probes) == 1


# #989: daily_cap / usd_cap / at_capacity HOLD the review (see
# test_issue_989_cloud_usd_cap). Only an unsupported CLI keeps the local path.
@pytest.mark.parametrize("reason", ["cli_unsupported:probe failed"])
def test_headless_cloud_skip_dispatches_local_reviewer(tmp_path, monkeypatch, reason):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    agents = []
    monkeypatch.setattr(cloud, "dispatch_cloud_for_role",
                        lambda *_args, **_kwargs: SimpleNamespace(skipped_reason=reason))

    def cooldown(_self, agent):
        agents.append(agent)
        return time.time() + 60

    monkeypatch.setattr("agent_crew.server.QuotaBudgetProvider.active_cooldown_until", cooldown)
    app = create_app(queue._db_path, state_path=_state(tmp_path),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: bool(agents))
    assert agents[0] == "claude"


def test_cloud_capacity_without_reviewer_worktree_keeps_review_pending(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_MAX_CONCURRENCY", "1")
    attempted_twice = threading.Event()
    attempts = []

    def at_capacity(*_args, **_kwargs):
        attempts.append(1)
        if len(attempts) >= 2:
            attempted_twice.set()
        return SimpleNamespace(skipped_reason="at_capacity")

    monkeypatch.setattr(cloud, "dispatch_cloud_for_role", at_capacity)
    app = create_app(queue._db_path, state_path=_state(tmp_path, reviewer_worktree=False),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        assert attempted_twice.wait(4)
        assert queue.get_task("review-cloud").status == "pending"
        assert queue.get_result("review-cloud") is None


@pytest.mark.parametrize("reason", ["cli_unsupported:probe failed"])
def test_nontransient_cloud_skip_without_reviewer_worktree_fails_visibly(
        tmp_path, monkeypatch, reason):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "0")
    monkeypatch.setattr(cloud, "dispatch_cloud_for_role",
                        lambda *_args, **_kwargs: SimpleNamespace(skipped_reason=reason))
    app = create_app(queue._db_path, state_path=_state(tmp_path, reviewer_worktree=False),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: queue.get_task("review-cloud").status == "failed")
    assert queue.get_result("review-cloud").error_info["reason"] == "no_worktree"


def test_shadow_without_reviewer_worktree_fails_visibly(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    monkeypatch.setattr(cloud, "launch_shadow_review", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *_args: None)
    app = create_app(queue._db_path, state_path=_state(tmp_path, reviewer_worktree=False),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: queue.get_task("review-cloud").status == "failed")
    assert queue.get_result("review-cloud").error_info["reason"] == "no_worktree"


@pytest.mark.parametrize("pin", [{"codex": "gpt-x@ultra"}, {"gemini": "m@high"}])
def test_dispatcher_skips_corrupt_shadow_before_primary_refusal(tmp_path, monkeypatch, pin):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    queue.patch_context("review-cloud", {"model_escalation": pin})
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    scheduled = []
    monkeypatch.setattr(cloud, "launch_shadow_review", lambda *a, **kw: scheduled.append(a))
    app = create_app(queue._db_path, state_path=_state(tmp_path, "claude"),
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        _wait_for(lambda: queue.get_result("review-cloud") is not None)
    assert not scheduled
    assert queue.get_result("review-cloud").error_info["provider_launched"] is False
    assert "cloud_shadow_launch_reserved_at" not in queue.get_task_context("review-cloud")
    assert queue.get_attribution("cloud-shadow:review-cloud") is None
    assert queue.get_attribution("review-cloud") is None
    assert not any(e["event"] == "dispatched" for e in queue.get_exec_state("review-cloud")["events"])


@pytest.mark.parametrize("pin", [{"codex": "gpt-x@ultra"}, {"gemini": "m@high"},
                                 {"codex": "gpt-x@high"}])
def test_shadow_reservation_rechecks_stored_pin_and_rca(tmp_path, monkeypatch, pin):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    task = queue.dequeue(role="reviewer")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    original = queue.reserve_cloud_shadow_launch
    attempts = []

    def race(task_id, **kwargs):
        attempts.append(task_id)
        queue.patch_context(task_id, {"model_escalation": pin})
        return original(task_id, **kwargs)

    def run(argv, **kwargs):
        assert "--help" in argv, "unexpected paid launch"
        return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")

    monkeypatch.setattr(queue, "reserve_cloud_shadow_launch", race)
    assert not cloud.launch_shadow_review(queue, task, run_fn=run)
    assert attempts == [task.task_id]
    assert "cloud_shadow_launch_reserved_at" not in queue.get_task_context(task.task_id)
    assert queue.get_attribution("cloud-shadow:review-cloud") is None
    assert queue.get_result(task.task_id) is None


def test_cloud_primary_rejects_corrupt_pin_before_launch(tmp_path, monkeypatch):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review(queue)
    queue.patch_context("review-cloud", {"model_escalation": {"gemini": "m@high"}})
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task", lambda *a, **kw: None)

    def run(argv, **kwargs):
        assert "--help" in argv
        return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")

    outcome = cloud.dispatch_cloud_for_role(queue, role="reviewer", task_type="review", run_fn=run)
    assert outcome.launch_error == "invalid_model_escalation:effort_unsupported:gemini"
    assert queue.get_attribution("review-cloud")["status"] == "failed"
    assert not any(e["event"] == "dispatched" for e in queue.get_exec_state("review-cloud")["events"])
