"""Regressions for PR #1231 review: admission, handoff and closure."""
import pytest

from agent_crew import auto_batch as batch
from tests.unit.test_issue_1229_auto_batch import setup  # noqa: F401


def test_admission_refusal_precedes_git_and_remote_writes(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    assert len(batch.candidates(q, owner)) == 2
    original = q.enqueue
    def refuse(task, **kwargs):
        if task.task_type == "implement":
            raise RuntimeError("admission denied")
        return original(task, **kwargs)
    monkeypatch.setattr(q, "enqueue", refuse)
    batch.at_acquire(q, owner, str(repo))
    assert not any(c[:2] == ("pr", "create") for c in calls)
    assert q.get_task("test-2").status == "pending"


def test_same_sha_is_not_approval_of_a_different_pr(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    assert len(batch.candidates(q, owner)) == 2
    q.patch_context("review-2", {"pr_number": 999})
    assert [t.task_id for t, _ in batch.candidates(q, owner)] == [owner.task_id]


def test_review_without_real_test_keeps_sources_recoverable(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    try:
        batch.at_acquire(q, owner, str(repo))
    except batch.BatchHandoff:
        pass
    assert any(t.task_type == "review" and t.context.get("auto_batch_sources") for t in q.list_tasks())
    assert q.get_task("test-2").context.get("auto_batch_wait")
    assert q.get_task("test-2").status == "pending"
    assert q.get_task("test-1").status in ("pending", "in_progress")


def test_generic_merged_or_done_is_not_closure_authority(setup):
    q, repo, git, heads, add, notices, calls = setup
    task = add(1)
    task.context.update(auto_batch_attempt=0, pr_number=100,
                        constituent_prs=[{"pr": 1, "head_sha": heads[0]}])
    batch.close_superseded(q, task)
    assert not any(c[:2] == ("pr", "close") for c in calls)


@pytest.mark.parametrize("point", ["claim", "start"])
def test_refused_execution_never_builds_or_publishes(setup, monkeypatch, point):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    assert len(batch.candidates(q, owner)) == 2
    monkeypatch.setattr(batch, "build", lambda *a: pytest.fail("work before execution authority"))
    if point == "claim":
        monkeypatch.setattr(q, "dequeue", lambda **kw: None)
    else:
        monkeypatch.setattr(q, "start_execution", lambda *a, **k: {"go": False})
    batch.at_acquire(q, owner, str(repo))
    assert not any(c[:2] == ("pr", "create") for c in calls)
    assert q.get_task("test-2").status == "pending"
    assert not q.get_task("test-2").context.get("auto_batch_wait")


def test_max_member_risk_and_same_lineage_before_execution(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress", risk=2)
    add(2, risk=3)
    original = batch.build
    observed = []
    def checked_build(*args):
        producer = next(t for t in q.list_tasks() if t.task_id.startswith("build-integration-"))
        assert producer.status == "in_progress"
        assert q.get_attribution(producer.task_id)["status"] == "in_progress"
        assert producer.context["risk_tier"] == 3
        assert producer.context["risk_declaration"]["human_gate_required"]
        assert producer.context["prev_task_id"] == owner.task_id
        assert producer.context["lineage_root_task_id"] == "impl-1"
        assert {s["task_id"] for s in producer.context["auto_batch_sources"]} == {"test-1", "test-2"}
        observed.append(producer.task_id)
        return original(*args)
    monkeypatch.setattr(batch, "build", checked_build)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    assert observed
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    assert review.context["risk_tier"] == 3
    assert review.context["risk_declaration"]["human_gate_required"]
    assert len(review.context["scope_anchors"]) >= 2


def test_ambiguous_create_reconciles_inside_original_attempt(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    original = batch._gh
    def ambiguous(slug, *args):
        result = original(slug, *args)
        if args[:2] == ("pr", "create"):
            raise RuntimeError("response lost after remote creation")
        return result
    monkeypatch.setattr(batch, "_gh", ambiguous)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    assert sum(c[:2] == ("pr", "create") for c in calls) == 1
    producer = next(t for t in q.list_tasks() if t.task_id.startswith("build-integration-"))
    assert producer.status == "completed"
    assert q.get_dispatch_attempt(producer.task_id)[0] == 1


def test_crash_after_remote_creation_is_not_a_synthetic_completion(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    original = batch._gh
    class Crash(BaseException):
        pass
    def crash(slug, *args):
        result = original(slug, *args)
        if args[:2] == ("pr", "create"):
            raise Crash()
        return result
    monkeypatch.setattr(batch, "_gh", crash)
    with pytest.raises(Crash):
        batch.at_acquire(q, owner, str(repo))
    producer = next(t for t in q.list_tasks() if t.task_id.startswith("build-integration-"))
    assert producer.status == "in_progress"
    assert q.get_result(producer.task_id) is None
    monkeypatch.setattr(batch, "_gh", original)
    monkeypatch.setattr(batch, "build", lambda *a: pytest.fail("must reconcile, not rebuild"))
    with pytest.raises(RuntimeError, match="prior producer incomplete"):
        batch.publish_review(q, owner, str(repo), [{"pr": i + 1, "head_sha": s} for i, s in enumerate(heads[:2])])
    assert q.get_task(producer.task_id).context["auto_batch_artifact"]["pr"] == 100
    assert sum(c[:2] == ("pr", "create") for c in calls) == 1
    assert q.get_task("test-2").status == "pending"


@pytest.mark.parametrize("change", ["head", "coverage"])
def test_existing_pending_review_is_not_reused_by_status_alone(setup, change):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    producer = next(t for t in q.list_tasks() if t.task_id.startswith("build-integration-"))
    artifact = producer.context["auto_batch_artifact"]
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    if change == "head":
        q._fixture_prs[100]["head"]["sha"] = heads[2]
    else:
        q.patch_context(review.task_id, {"constituent_prs": artifact["entries"][:1]})
    with pytest.raises(RuntimeError):
        batch._review_for_artifact(q, producer, artifact, str(repo))
    assert q.get_task("test-2").status == "pending"


@pytest.mark.parametrize("state", ["cancelled", "needs_human", "expired", "approved_no_test"])
def test_unavailable_union_review_releases_deferred_source_rows(setup, state):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    if state == "cancelled":
        q.cancel(review.task_id)
    elif state == "needs_human":
        q.mark_needs_human(review.task_id, "admission held", {})
    else:
        if state == "approved_no_test":
            from tests.unit.test_issue_1229_auto_batch import accept_task
            from agent_crew.protocol import TaskResult
            accept_task(q, review, TaskResult(task_id=review.task_id, status="completed", summary="approve",
                        verdict="approve", pr_number=100), "chatgpt")
        for tid in ("test-1", "test-2"):
            wait = {**q.get_task(tid).context["auto_batch_wait"], "expires_at": 0}
            q.patch_context(tid, {"auto_batch_wait": wait})
    batch.recover_waits(q)
    for tid in ("test-1", "test-2"):
        assert q.get_task(tid).status == "pending"
        assert not q.get_task(tid).context.get("auto_batch_wait")
    assert q.get_task(review.task_id).context["auto_batch_abandoned"]
    assert any("original testing resumes" in n for n in notices)
    if state == "approved_no_test":
        from agent_crew.pipeline import auto_enqueue_test
        assert auto_enqueue_test(q, review.task_id, pr_state_fn=lambda _: "open") is None


def test_deferral_binds_default_dequeue_not_just_push_path(setup):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    assert q.dequeue(agent="script", role="tester") is None


def test_partial_supersession_recovers_only_via_real_authorized_test(setup, monkeypatch):
    from tests.unit.test_issue_1229_auto_batch import approve_union
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    original = q.cancel
    def partial(tid, **kwargs):
        done = original(tid, **kwargs)
        raise RuntimeError("process failed after one cancellation")
    monkeypatch.setattr(q, "cancel", partial)
    test = q.get_task(approve_union(q, review))
    assert test is not None and test.task_type == "test"
    assert sorted(q.get_task(t).status for t in ("test-1", "test-2")) == ["cancelled", "pending"]
    monkeypatch.setattr(q, "cancel", original)
    batch.at_acquire(q, test, str(repo))
    assert all(q.get_task(t).status == "cancelled" for t in ("test-1", "test-2"))


def post_result(setup, monkeypatch, task, result):
    """Exercise the production HTTP consumer with the real queue and binding."""
    from dataclasses import asdict
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    q, repo, git, heads, add, notices, calls = setup
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    from types import SimpleNamespace
    monkeypatch.setattr("agent_crew.server.cea_wiring.install_from_env",
                        lambda **kw: SimpleNamespace(providers=None))
    monkeypatch.setattr("agent_crew.server._pipeline_auto_enqueue_fix", lambda *a, **k: None)
    assert q.dequeue(agent="script", role="tester", skip_task_ids={t.task_id for t in q.list_tasks()
                      if t.task_id != task.task_id}).task_id == task.task_id
    nonce = q.record_dispatch(task.task_id, channel="api", agent="script", target="script_tester")
    assert q.start_execution(task.task_id, nonce, presenter="script")["go"]
    q.record_attribution(task_id=task.task_id, project=task.project, agent="script", role="tester",
        task_type="test", worktree_path=str(repo), git_branch=task.branch, status="in_progress",
        provider_session_id=None)
    app = create_app(q._db_path, project="agent_crew", pane_map={}, worktree_map={"tester": str(repo)},
        watchdog_disabled=True, anomaly_disabled=True, identity_required=False,
        coordinator_notify_fn=lambda msg: notices.append(msg) or True)
    result.executor_binding = {"nonce": nonce, "presenter": "script"}
    with TestClient(app) as client:
        response = client.post(f"/tasks/{task.task_id}/result", json=asdict(result),
                               headers={"X-Agent-Crew-Project": "agent_crew"})
        assert response.status_code == 200, response.text
    return response


@pytest.mark.parametrize("outcome", ["SETUP_ERROR", "DEFERRED", "SKIPPED_NO_TEST_COMMAND", "INCOMPLETE"])
def test_http_infrastructure_outcomes_do_not_isolate(setup, monkeypatch, outcome):
    from tests.unit.test_issue_1229_auto_batch import formed_union
    from agent_crew.script_tester import record_to_result
    q, repo, git, heads, add, notices, calls = setup
    task = formed_union(setup)
    result = record_to_result(task.task_id, {"outcome": outcome, "head_sha": task.context["reviewed_sha"],
        "reason": "host_suite_contended" if outcome == "DEFERRED" else "script_test_timeout"},
        pr_number=task.pr_number)
    monkeypatch.setattr(batch, "publish_review", lambda *a, **kw: pytest.fail("infra failure isolated"))
    post_result(setup, monkeypatch, task, result)
    assert q.get_task(task.task_id).context["auto_batch_attempt"] == 0
    assert len([t for t in q.list_tasks() if t.task_id.startswith("build-integration-")]) == 1
    assert any("test-1, test-2" in n for n in notices)


def test_http_actionable_failure_keeps_lineage_and_admits_one_subset(setup, monkeypatch):
    from tests.unit.test_issue_1229_auto_batch import formed_union, failure_result
    q, repo, git, heads, add, notices, calls = setup
    task = formed_union(setup)
    post_result(setup, monkeypatch, task, failure_result(task))
    retries = [t for t in q.list_tasks() if t.task_type == "implement" and t.context.get("auto_batch_attempt") == 1]
    assert len(retries) == 1, "\n".join(notices)
    retry = retries[0]
    assert retry.status == "completed"
    assert retry.context["prev_task_id"] == task.task_id
    assert retry.context["lineage_root_task_id"] == task.context["lineage_root_task_id"]
    assert retry.context["fix_round"] == task.context.get("fix_round", 0)
    assert retry.context["risk_tier"] >= task.context["risk_tier"]
    assert retry.context["auto_batch_source_tasks"] == ["test-1"]
    assert any("omit PR #2" in n and "test-2" in n for n in notices)


def pass_result(setup, task):
    from agent_crew.protocol import TaskResult
    from agent_crew.script_tester import _receipt_digest
    q, repo, git, heads, add, notices, calls = setup
    head = task.context["reviewed_sha"]
    expected = {"head_sha": head, "base_sha": git("rev-parse", "origin/main"),
                "tree_hash": git("rev-parse", f"{head}^{{tree}}"),
                "suite_command": "pytest -q", "env_fingerprint": "fixture-env"}
    receipt = {**expected, "version": 1, "outcome": "PASSED",
               "counts": {"passed": 1, "failed": 0, "new_failures": 0}}
    receipt["digest"] = _receipt_digest(receipt)
    result = TaskResult(task_id=task.task_id, status="completed", summary="suite passed",
        pr_number=task.pr_number, error_info={"script_test": {**expected, "outcome": "PASSED", "receipt": receipt}})
    return result, expected


@pytest.mark.parametrize("mode", ["done", "merged"])
def test_http_generic_done_or_merged_without_receipt_cannot_close(setup, monkeypatch, mode):
    from tests.unit.test_issue_1229_auto_batch import formed_union
    q, repo, git, heads, add, notices, calls = setup
    task = formed_union(setup)
    result, expected = pass_result(setup, task)
    if mode == "done":
        q.external_op_reserve(f"merge:pr:{task.pr_number}", pr_number=task.pr_number)
        q.external_op_mark(f"merge:pr:{task.pr_number}", "done")
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **k: "merged")
    post_result(setup, monkeypatch, task, result)
    assert not any(c[:2] == ("pr", "close") for c in calls)
    assert q.external_op_get(f"merge:pr:{task.pr_number}")["state"] == "failed"


def test_http_pinned_merge_checks_actual_artifact_before_closure(setup, monkeypatch):
    import agent_crew.github as gh
    import agent_crew.script_tester as tester
    from tests.unit.test_issue_1229_auto_batch import formed_union
    q, repo, git, heads, add, notices, calls = setup
    task = formed_union(setup)
    result, expected = pass_result(setup, task)
    monkeypatch.delenv(tester.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge", lambda *a, **k: True)
    monkeypatch.setattr(gh, "receipt_destination", lambda *a: {"reason": ""})
    monkeypatch.setattr(gh, "receipt_destination_head_only", lambda *a: False)
    monkeypatch.setattr(gh, "receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr(gh, "publish_independent_review_status", lambda *a, **k: True)
    monkeypatch.setattr(gh, "independent_review_succeeded", lambda *a, **k: True)
    monkeypatch.setattr(gh, "head_checks_state", lambda *a, **k: ("green", "fixture"))
    monkeypatch.setattr(gh, "pr_hold_reason", lambda *a, **k: "")
    monkeypatch.setattr(tester, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(tester, "resolve_refs", lambda *a, **k: (expected["base_sha"], expected["head_sha"]))
    monkeypatch.setattr(tester, "expected_receipt", lambda *a: expected)
    merges = []
    def merge(pr, **kwargs):
        assert kwargs["expected"] == expected
        assert kwargs["merge_method"] == "merge"
        assert q.get_task(task.task_id).context["auto_batch_merge_evidence"]["expected"] == expected
        git("checkout", "main")
        git("merge", "--no-ff", "--no-edit", expected["head_sha"])
        git("push", "origin", "main")
        q._fixture_prs[pr].update(merged=True, state="closed", merge_commit_sha=git("rev-parse", "HEAD"))
        merges.append(pr)
        return True
    monkeypatch.setattr(gh, "merge_pr", merge)
    post_result(setup, monkeypatch, task, result)
    assert merges == [100]
    assert q.external_op_get("merge:pr:100")["state"] == "done", "\n".join(notices)
    assert {c[2] for c in calls if c[:2] == ("pr", "close")} == {"1", "2"}


@pytest.mark.parametrize("change", ["union_head", "main_coverage", "source_head", "receipt", "missing_member"])
def test_closure_proves_receipt_and_actual_merged_ancestry(setup, change):
    from tests.unit.test_issue_1229_auto_batch import merged_union
    q, repo, git, heads, add, notices, calls = setup
    task = merged_union(setup)
    if change == "union_head":
        q._fixture_prs[task.pr_number]["head"]["sha"] = heads[2]
    elif change == "main_coverage":
        git("reset", "--hard", heads[2])
        git("push", "--force", "origin", "main")  # disposable fixture only
    elif change == "source_head":
        q._fixture_prs[1]["head"]["sha"] = heads[2]
    elif change == "missing_member":
        task.context["constituent_prs"].append({"pr": 3, "head_sha": heads[2]})
    else:
        task.context["auto_batch_merge_evidence"]["expected"]["head_sha"] = heads[2]
    assert batch.close_superseded(q, task, str(repo)) is (change == "source_head")
    closed = [c[2] for c in calls if c[:2] == ("pr", "close")]
    assert closed == (["2"] if change == "source_head" else [])


def test_close_readback_restores_source_that_moved_during_close(setup, monkeypatch):
    from tests.unit.test_issue_1229_auto_batch import merged_union
    q, repo, git, heads, add, notices, calls = setup
    task = merged_union(setup)
    original = batch._gh
    def racing(slug, *args):
        output = original(slug, *args)
        if args[:3] == ("pr", "close", "1"):
            q._fixture_prs[1]["head"]["sha"] = heads[2]
            raise RuntimeError("close response lost")
        return output
    monkeypatch.setattr(batch, "_gh", racing)
    assert not batch.close_superseded(q, task, str(repo))
    assert q._fixture_prs[1]["state"] == "open"
    assert q.external_op_get(f"auto_batch_close:{task.task_id}:1")["state"] != "done"
    assert any("moved during close" in n for n in notices)


def test_review_admission_refusal_keeps_original_tests_and_producer(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    monkeypatch.setattr("agent_crew.pipeline.auto_enqueue_review", lambda *a, **kw: None)
    batch.at_acquire(q, owner, str(repo))
    producers = [t for t in q.list_tasks() if t.task_id.startswith("build-integration-")]
    assert len(producers) == 1 and producers[0].status == "completed"
    assert q.get_task("test-1").status == "in_progress"
    assert q.get_task("test-2").status == "pending"
    assert not q.get_task("test-2").context.get("auto_batch_wait")
    batch.at_acquire(q, q.get_task("test-1"), str(repo))
    assert len([t for t in q.list_tasks() if t.task_id.startswith("build-integration-")]) == 1
    assert any("Original tests retained" in n for n in notices)


def test_review_failure_does_not_spend_diagnostic_retry(setup, monkeypatch):
    from agent_crew.protocol import TaskResult
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    monkeypatch.setattr(batch, "publish_review", lambda *a, **kw: pytest.fail("review failure isolated"))
    assert not batch.failed(q, review, str(repo), TaskResult(task_id=review.task_id,
        status="completed", verdict="request_changes", summary="review rejected", pr_number=100))
    assert any("test-1, test-2" in n for n in notices)


def test_abandonment_wins_race_with_stale_test_admission(setup, monkeypatch):
    from tests.unit.test_issue_1229_auto_batch import accept_task
    from agent_crew.protocol import TaskResult
    from agent_crew.pipeline import auto_enqueue_test
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    review = next(t for t in q.list_tasks() if t.task_type == "review" and t.context.get("auto_batch_sources"))
    accept_task(q, review, TaskResult(task_id=review.task_id, status="completed", summary="approved",
                                   verdict="approve", pr_number=100), "chatgpt")
    original = q.enqueue
    def racing(task, **kwargs):
        if task.task_type == "test":
            assert q.release_integration_wait("test-1", review.task_id)
        return original(task, **kwargs)
    monkeypatch.setattr(q, "enqueue", racing)
    assert auto_enqueue_test(q, review.task_id, pr_state_fn=lambda _: "open") is None
    assert q.get_task(f"test-{review.task_id}") is None
    batch.recover_waits(q)
    assert q.get_task("test-1").status == "pending"
    assert not q.get_task("test-2").context.get("auto_batch_wait")


def test_real_test_admission_wins_race_with_wait_release(setup, monkeypatch):
    from tests.unit.test_issue_1229_auto_batch import formed_union
    from agent_crew import union_tests
    q, repo, git, heads, add, notices, calls = setup
    monkeypatch.setattr(union_tests, "supersede", lambda *a: None)
    task = formed_union(setup)
    assert not q.release_integration_wait("test-1", task.context["prev_task_id"])
    assert q.get_task("test-1").context.get("auto_batch_wait")
    assert not q.get_task(task.context["prev_task_id"]).context.get("auto_batch_abandoned")


@pytest.mark.parametrize("wait", [{"expires_at": 0}, {"review_id": "review-1", "expires_at": 0},
                                  {"review_id": "review-1", "expires_at": "later"}, []])
def test_restart_holds_invalid_wait_and_drains_healthy_suite(setup, monkeypatch, wait):
    from fastapi.testclient import TestClient
    from agent_crew.protocol import TaskResult
    from agent_crew.server import create_app

    q, repo, git, heads, add, notices, calls = setup
    add(1)
    add(2)
    q.patch_context("test-1", {"auto_batch_wait": wait})
    monkeypatch.setenv(batch.ENV, "false")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    ran = []

    def execute(task, **kwargs):
        ran.append(task.task_id)
        return TaskResult(task.task_id, "needs_human", "fixture", error_info={"script_test": {}})

    monkeypatch.setattr("agent_crew.script_tester.execute_test_task", execute)
    app = create_app(q._db_path, project="agent_crew", pane_map={}, watchdog_disabled=True,
                     anomaly_disabled=True, coordinator_notify_fn=lambda msg: True)
    with TestClient(app):
        app.state.drain_script_tests()
    assert not q.get_task("review-1").context.get("auto_batch_abandoned")
    assert ran == ["test-2"]
    held = q.get_task("test-1")
    assert held.status == "needs_human" and held.summary == "INVALID_INTEGRATION_WAIT"
    assert held.context["auto_batch_wait"] == wait


def test_restart_after_disable_recovers_bound_wait_only(setup, monkeypatch):
    from agent_crew.queue import TaskQueue

    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    wait = q.get_task("test-2").context["auto_batch_wait"]
    original = q.get_task("test-2").context["auto_batch_producer"]
    add(3)
    q.patch_context("test-3", {"auto_batch_wait": dict(wait, expires_at=0),
                              "auto_batch_producer": original})
    monkeypatch.setenv(batch.ENV, "false")
    restarted = TaskQueue(q._db_path)
    assert not restarted.release_integration_wait("test-3", wait["review_id"])
    batch.recover_waits(restarted)
    assert restarted.get_task("test-3").status == "needs_human"
    assert not restarted.get_task(wait["review_id"]).context.get("auto_batch_abandoned")
    assert restarted.get_task("test-2").context["auto_batch_wait"] == wait
    restarted.cancel(wait["review_id"])
    batch.recover_waits(restarted)
    for tid in ("test-1", "test-2"):
        source = restarted.get_task(tid)
        assert source.status == "pending"
        assert "auto_batch_wait" not in source.context
        assert "auto_batch_producer" not in source.context


def test_future_wait_without_dequeue_deferral_cannot_spin_the_drain(setup, monkeypatch):
    q, repo, git, heads, add, notices, calls = setup
    owner = add(1, status="in_progress")
    add(2)
    with pytest.raises(batch.BatchHandoff):
        batch.at_acquire(q, owner, str(repo))
    monkeypatch.setenv(batch.ENV, "false")
    q.patch_context("test-1", {"push_not_before": 0})
    batch.recover_waits(q)
    assert q.get_task("test-1").summary == "INVALID_INTEGRATION_WAIT"
    assert q.get_task("test-2").status == "pending"
    assert q.dequeue(agent="script", role="tester") is None
