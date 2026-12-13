"""Fix ownership survives missing metadata in intermediate lineage rows."""
import pytest
from fastapi.testclient import TestClient

from agent_crew.server import create_app

from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_review, auto_enqueue_test
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue


@pytest.mark.parametrize("successor", ["fix", "test"])
@pytest.mark.parametrize("link_type", ["review", "implement", "test"])
def test_walk_past_unattributed_intermediate_rows(tmp_db, successor, link_type):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="original", task_type="implement", description="original",
                          branch="agent/1225", context={"agent_override": "codex"}))
    q.record_dispatch("original", channel="api", agent="codex")
    q.record_attribution("original", agent="codex", role="implementer", task_type="implement")
    q.enqueue(TaskRequest(task_id="intermediate", task_type=link_type, description="retry",
                          branch="agent/1225", context={"prev_task_id": "original"}))
    q.enqueue(TaskRequest(task_id="manual", task_type="review", description="manual review",
                          branch="agent/1225", context={"prev_task_id": "intermediate",
                          "agent_override": "chatgpt", "risk_tier": 1}))
    q.submit_result("manual", TaskResult(task_id="manual", status="completed", summary="review completed",
                    verdict="request_changes" if successor == "fix" else "approve",
                    findings=["HIGH: fix regression"] if successor == "fix" else []))
    enqueue = auto_enqueue_fix if successor == "fix" else auto_enqueue_test
    next_id = enqueue(q, "manual", pr_state_fn=lambda _: "open")
    assert next_id is not None
    expected_author = None if link_type == "implement" else "codex"
    app = create_app(db_path=tmp_db, watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        assert app.state.review_implementer_agent(q.get_task("manual")) == expected_author
    expected = "codex" if successor == "fix" else expected_author
    assert q.get_task(next_id).context.get("implementer_agent") == expected
    if successor == "fix":
        assert q.get_task(next_id).context["agent_override"] == "codex"


def test_cascade_review_retains_actual_dispatched_implementer(tmp_db):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="original", task_type="implement", description="original",
                          branch="agent/1225", context={"risk_tier": 1}))
    q.record_dispatch("original", channel="api", agent="codex", target="test:original")
    q.record_attribution("original", agent="codex", role="implementer", task_type="implement")
    review_id = auto_enqueue_review(q, "original", 1226,
                                   pane_map={"implementer": "%91"},
                                   pr_state_fn=lambda _: "open")
    assert review_id is not None
    assert q.get_task(review_id).context["implementer_agent"] == "codex"
    q.submit_result(review_id, TaskResult(task_id=review_id, status="completed", summary="review completed",
                    verdict="request_changes", findings=["HIGH: fix regression"]))
    fix_id = auto_enqueue_fix(q, review_id, pr_state_fn=lambda _: "open")
    assert fix_id is not None
    assert q.get_task(fix_id).context["agent_override"] == "codex"


def test_latest_implement_identity_wins_over_root(tmp_db):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="root", task_type="implement", description="root",
                          context={"agent_override": "claude"}))
    q.enqueue(TaskRequest(task_id="retry", task_type="implement", description="retry",
                          context={"prev_task_id": "root", "agent_override": "codex"}))
    q.enqueue(TaskRequest(task_id="manual", task_type="review", description="review",
                          branch="agent/1225", context={"prev_task_id": "retry",
                          "lineage_root_task_id": "root", "risk_tier": 1}))
    q.submit_result("manual", TaskResult(task_id="manual", status="completed",
                    summary="fix it", verdict="request_changes", findings=["HIGH: regression"]))
    fix_id = auto_enqueue_fix(q, "manual", pr_state_fn=lambda _: "open")
    assert fix_id is not None
    assert q.get_task(fix_id).context["agent_override"] == "codex"


@pytest.mark.parametrize("previous", ["missing", "manual"])
def test_broken_or_cyclic_lineage_still_refuses(tmp_db, previous):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="manual", task_type="review", description="review",
                          branch="agent/1225", context={"prev_task_id": previous,
                          "agent_override": "chatgpt", "risk_tier": 1}))
    q.submit_result("manual", TaskResult(task_id="manual", status="completed",
                    summary="fix it", verdict="request_changes", findings=["HIGH: regression"]))
    assert auto_enqueue_fix(q, "manual", pr_state_fn=lambda _: "open",
                            pane_map={"implementer": "%1", "claude": "%1"}) is None
    assert q.get_task("manual").context["lineage_terminal_reason"] == (
        "successor_refused: FIX_IMPLEMENTER_UNRESOLVED")
    assert len(q.list_tasks()) == 1


@pytest.mark.parametrize("attributed", [None, "codex", "claude"])
def test_dispatcher_checks_only_the_result_producing_attempt(tmp_db, attributed):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="root", task_type="implement", description="root",
                          context={"agent_override": "codex"}))
    q.record_attribution("root", agent="codex", role="implementer", task_type="implement")
    q.record_dispatch("root", channel="api", agent="codex")
    q.enqueue(TaskRequest(task_id="fix", task_type="implement", description="new head",
                          branch="agent/1225", context={"prev_task_id": "root", "risk_tier": 1,
                          "agent_override": "codex", "implementer_agent": "codex"}))
    if attributed:
        q.record_attribution("fix", agent=attributed, role="implementer", task_type="implement")
    q.record_dispatch("fix", channel="api", agent="claude")
    result = TaskResult(task_id="fix", status="completed", summary="pushed",
                        commit="a" * 40, pr_number=1226, branch="agent/1225")
    q.submit_result("fix", result)
    review_id = auto_enqueue_review(q, "fix", 1226, result=result, pr_state_fn=lambda _: "open")
    app = create_app(db_path=tmp_db, watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        review = q.dequeue(role="reviewer")
        assert review.task_id == review_id
        author = "claude" if attributed == "claude" else None
        assert app.state.review_implementer_agent(review) == author
        assert review.context.get("implementer_agent") == author
        if author is None:
            assert app.state.refuse_self_review(review, "chatgpt")
            refused = q.get_result(review_id)
            assert refused.status == "needs_human"
            assert refused.summary.startswith("INDEPENDENT_REVIEW_UNAVAILABLE")
        else:
            assert not app.state.refuse_self_review(review, "codex")
            assert app.state.refuse_self_review(review, "claude")
            assert q.get_result(review_id).summary.startswith("reviewer_matches_implementer")


@pytest.mark.parametrize("author", [None, "claude"])
def test_external_approval_cannot_supply_a_fix_author(tmp_db, author):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="fix", task_type="implement", description="new head",
                          branch="agent/1225", context={"agent_override": "codex"}))
    q.record_dispatch("fix", channel="api", agent="claude")
    if author:
        q.record_attribution("fix", agent=author, role="implementer", task_type="implement")
    q.submit_result("fix", TaskResult(task_id="fix", status="completed", summary="pushed",
                                     commit="b" * 40, branch="agent/1225", pr_number=1226))
    q.enqueue(TaskRequest(task_id="manual", task_type="review", description="external",
                          branch="agent/1225", context={"prev_task_id": "fix",
                          "implementer_agent": "codex", "risk_tier": 1}))
    q.submit_result("manual", TaskResult(task_id="manual", status="completed",
                                         summary="review completed", verdict="approve"))
    test_id = auto_enqueue_test(q, "manual", pr_state_fn=lambda _: "open")
    if author:
        assert q.get_task(test_id).context["implementer_agent"] == author
    else:
        assert test_id is None
        assert q.get_task("manual").context["lineage_terminal_reason"] == (
            "successor_refused: INDEPENDENT_REVIEW_UNAVAILABLE")
        assert q.get_result("manual").verdict == "approve"
