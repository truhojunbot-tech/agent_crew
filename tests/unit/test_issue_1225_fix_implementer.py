"""Manual reviews must retain the lineage implementer without a role default."""

import pytest

from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_test
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue


def review(q, context, verdict="request_changes"):
    q.enqueue(TaskRequest(task_id="manual-review", task_type="review",
                          description="review", branch="agent/1225", context={"risk_tier": 1, **context}))
    q.submit_result("manual-review", TaskResult(
        task_id="manual-review", status="completed", verdict=verdict,
        summary="review completed", findings=["HIGH: preserve implementer"] if verdict == "request_changes" else []))


@pytest.mark.parametrize("source", ["override", "dispatch", "root"])
def test_manual_review_resolves_codex_from_implement_lineage(tmp_db, source):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="impl", task_type="implement", description="implement",
                          branch="agent/1225", context=(
                              {} if source == "dispatch" else {"agent_override": "codex"})))
    if source == "dispatch":
        q.record_dispatch("impl", channel="api", agent="codex", target="test:impl")
    review(q, {"lineage_root_task_id" if source == "root" else "prev_task_id": "impl",
               "agent_override": "chatgpt"})
    fix_id = auto_enqueue_fix(q, "manual-review", pr_state_fn=lambda _: "open")
    assert fix_id is not None
    ctx = q.get_task(fix_id).context
    assert ctx["implementer_agent"] == "codex"
    assert ctx["agent_override"] == "codex"


def test_unresolved_refuses_once_and_preserves_review_verdict(tmp_db):
    q = TaskQueue(tmp_db)
    review(q, {"agent_override": "chatgpt"})
    sent = []
    for _ in range(2):
        assert auto_enqueue_fix(q, "manual-review", pane_map={"implementer": "%91"},
                                coordinator_notify_fn=lambda m: sent.append(m) or True) is None
    assert len(q.list_tasks()) == 1
    assert q.get_task("manual-review").context["lineage_terminal_reason"] == (
        "successor_refused: FIX_IMPLEMENTER_UNRESOLVED")
    assert len(sent) == 1
    assert "FIX_IMPLEMENTER_UNRESOLVED" in sent[0]
    assert q.get_result("manual-review").verdict == "request_changes"


def test_test_successor_preserves_resolved_implementer(tmp_db):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="impl", task_type="implement", description="implement",
                          branch="agent/1225", context={"agent_override": "codex"}))
    q.record_dispatch("impl", channel="api", agent="codex")
    q.record_attribution("impl", agent="codex", role="implementer", task_type="implement")
    review(q, {"prev_task_id": "impl", "agent_override": "chatgpt"}, verdict="approve")
    test_id = auto_enqueue_test(q, "manual-review", pr_state_fn=lambda _: "open")
    assert test_id is not None
    assert q.get_task(test_id).context["implementer_agent"] == "codex"


def test_explicit_review_implementer_keeps_precedence(tmp_db):
    q = TaskQueue(tmp_db)
    q.enqueue(TaskRequest(task_id="impl", task_type="implement", description="implement",
                          branch="agent/1225", context={"agent_override": "claude"}))
    review(q, {"prev_task_id": "impl", "implementer_agent": "codex",
               "agent_override": "chatgpt"})
    fix_id = auto_enqueue_fix(q, "manual-review", pr_state_fn=lambda _: "open")
    assert fix_id is not None
    assert q.get_task(fix_id).context["agent_override"] == "codex"
