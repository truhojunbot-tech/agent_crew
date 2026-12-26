"""#1371: prefer a dispatchable Codex to a ChatGPT review."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from agent_crew.pipeline import auto_enqueue_review, requeue_review_at_head
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import RoleResolutionError
from agent_crew.server import create_app

ROLES = {"implementer": "claude", "reviewer": "chatgpt", "tester": "script"}


def pace(rule):
    Path(pool_signal.pool_signal_path()).write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "balance": {"numbers": {"admissions_effective": {"codex": rule}}},
    }))


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_REVIEWER_AVOID_CHATGPT", raising=False)
    pace("open")
    return TaskQueue(str(tmp_path / "tasks.db"))


def review(queue, implementer="claude", reviewer=None, *, attributed=False):
    context = {"risk_tier": 1, "crew_run_branch": True}
    if not attributed:
        context["agent_override"] = implementer
    if reviewer:
        context["reviewer_agent"] = reviewer
    queue.enqueue(TaskRequest("impl", "implement", "change", branch="feature", context=context))
    if attributed:
        queue.record_attribution("impl", agent=implementer, role="implementer")
    task_id = auto_enqueue_review(queue, "impl", 1371, pr_state_fn=lambda _: "open",
                                  reviewer_provider="chatgpt")
    assert task_id == "review-impl-r0"
    return task_id


def claim(queue, agent):
    return queue.dequeue(agent=agent, role="reviewer", role_to_agent=ROLES)


@pytest.mark.parametrize("implementer", ["claude", "claude_cloud", "gemini"])
def test_chatgpt_default_replaced_before_claim(queue, implementer):
    task_id = review(queue, implementer)
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert claim(queue, "chatgpt") is None
    assert claim(queue, "codex").task_id == task_id
    events = queue.get_exec_state(task_id)["events"]
    assert [e["agent"] for e in events if e["event"] == "claimed"] == ["codex"]


def test_agy_claude_implementer_refused_before_reviewer_pick(queue):
    with pytest.raises(RoleResolutionError) as exc:
        review(queue, implementer="agy-claude")
    assert exc.value.reason == "agy_claude_review_test_only"


def test_explicit_chatgpt_overridden_and_logged_once(queue):
    task_id = review(queue, reviewer="chatgpt", attributed=True)
    for _ in range(2):
        queue.bind_independent_reviews("chatgpt", ["codex"])
    ctx = queue.get_task_context(task_id)
    assert ctx["implementer_agent"] == "claude"
    assert ctx["agent_override"] == "codex"
    events = queue.get_exec_state(task_id)["events"]
    assert [e["replaced"] for e in events if e["event"] == "independent_review_bound"] == [
        "chatgpt"]


@pytest.mark.parametrize("signal", ["hold", "exhausted", "missing", "legacy", "exception"])
def test_hold_or_unreadable_signal_keeps_chatgpt_and_records_reason(queue, monkeypatch, signal):
    if signal == "missing":
        Path(pool_signal.pool_signal_path()).unlink()
    elif signal == "legacy":
        Path(pool_signal.pool_signal_path()).write_text(json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(), "balance": {"numbers": {}}}))
    elif signal == "exception":
        def unavailable(**kwargs):
            raise OSError("read failed")

        monkeypatch.setattr(pool_signal, "read_pool_signal", unavailable)
    else:
        pace(signal)
    task_id = review(queue, reviewer="chatgpt")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert queue.get_task_context(task_id)["reviewer_fallback"] == "codex_hold"
    assert claim(queue, "chatgpt").task_id == task_id


def test_recheck_pending_review_after_pace_changes(queue):
    task_id = review(queue)
    for rule, target in [("hold", "chatgpt"), ("open", "codex"), ("hold", "chatgpt")]:
        pace(rule)
        queue.bind_independent_reviews("chatgpt", ["codex"])
        ctx = queue.get_task_context(task_id)
        assert ctx.get("agent_override", "chatgpt") == target
        assert ("reviewer_fallback" in ctx) == (rule == "hold")


@pytest.mark.parametrize("implementer,reviewer", [("codex", "chatgpt"), ("claude", "gemini"),
                                                 ("gemini", "claude"), ("claude", "codex")])
@pytest.mark.parametrize("rule", ["open", "hold"])
def test_other_routes_unchanged(queue, implementer, reviewer, rule):
    pace(rule)
    task_id = review(queue, implementer, reviewer)
    before = queue.get_task_context(task_id)
    queue.bind_independent_reviews("chatgpt", ["codex", "gemini", "claude"])
    assert queue.get_task_context(task_id) == before
    assert claim(queue, reviewer).task_id == task_id


def test_rollback(queue, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REVIEWER_AVOID_CHATGPT", "0")
    task_id = review(queue, reviewer="chatgpt")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert claim(queue, "chatgpt").task_id == task_id


def test_rollback_releases_pending_preference(queue, monkeypatch):
    task_id = review(queue, reviewer="chatgpt")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert queue.get_task_context(task_id)["agent_override"] == "codex"
    monkeypatch.setenv("AGENT_CREW_REVIEWER_AVOID_CHATGPT", "0")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert queue.get_task_context(task_id)["agent_override"] == "chatgpt"
    assert claim(queue, "chatgpt").task_id == task_id


def test_missing_codex_checkout_never_routes_to_implementer(queue):
    task_id = review(queue, "claude_cloud")
    queue.bind_independent_reviews("chatgpt", ["claude"])
    assert claim(queue, "claude") is None
    assert claim(queue, "chatgpt").task_id == task_id


def test_moved_head_retains_implementer_for_reviewer_resolution(queue):
    prior = review(queue)
    ctx = queue.get_task_context(prior)
    queue.cancel(prior)
    task_id = requeue_review_at_head(queue, prior, 1371, "b" * 40, ctx, project="demo",
                                     reviewer_provider="chatgpt")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert claim(queue, "chatgpt") is None
    assert claim(queue, "codex").task_id == task_id


def test_new_head_rechecks_temporary_codex_pick(queue):
    prior = review(queue)
    queue.bind_independent_reviews("chatgpt", ["codex"])
    ctx = queue.get_task_context(prior)
    assert ctx["agent_override"] == "codex"
    queue.cancel(prior)
    pace("hold")
    task_id = requeue_review_at_head(queue, prior, 1371, "b" * 40, ctx, project="demo",
                                     reviewer_provider="chatgpt")
    queue.bind_independent_reviews("chatgpt", ["codex"])
    assert claim(queue, "chatgpt").task_id == task_id


def test_same_family_override_still_requires_independent_reviewer(queue):
    task_id = review(queue, "claude_cloud", "claude")
    queue.bind_independent_reviews("chatgpt", ["claude", "codex"])
    assert claim(queue, "claude") is None
    assert claim(queue, "codex").task_id == task_id


def test_claim_rechecks_when_codex_reopens_after_dispatch_sweep(queue, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "both")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"project": "agent_crew", "role_agents": ROLES,
                                 "worktrees": {"codex": str(tmp_path / "codex")}}))
    app = create_app(queue.db_path, state_path=str(state), project="agent_crew",
                     watchdog_disabled=True, anomaly_disabled=True)
    task_id = review(queue, reviewer="chatgpt")
    with TestClient(app) as client:
        pace("hold")
        app.state.bind_independent_reviews()
        assert queue.get_task_context(task_id)["reviewer_fallback"] == "codex_hold"
        pace("open")
        result = client.get("/tasks/next?role=reviewer&agent=chatgpt",
                            headers={"X-Agent-Crew-Project": "agent_crew"})
        assert result.status_code == 200 and result.json() is None
        task = queue.get_task(task_id)
        assert app.state.resolve_dispatch_target(task, "reviewer") == (
            "codex", str(tmp_path / "codex"))
        assert task.status == "pending"
        assert "reviewer_fallback" not in task.context
        assert claim(queue, "codex").task_id == task_id
