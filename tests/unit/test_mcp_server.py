"""Parity tests for the MCP server (Issue #106 PoC).

Each test enqueues a task via the existing `TaskQueue`, drives the MCP
tool function, and asserts the queue ends up in the same state the HTTP
path would produce. We invoke the underlying tool callables directly via
FastMCP's `_tool_manager` registry — that's the same path the MCP runtime
uses, just without the JSON-RPC envelope.
"""
import asyncio
import sqlite3

import pytest

from agent_crew.mcp_server import build_mcp_server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue


def _call_tool(mcp, tool_name: str, **kwargs):
    """Invoke a registered MCP tool. FastMCP exposes tools via an internal
    registry; we look up the underlying Python function and call it."""
    tool = mcp._tool_manager._tools[tool_name]
    func = tool.fn
    if asyncio.iscoroutinefunction(func):
        return asyncio.run(func(**kwargs))
    return func(**kwargs)


def _make_task(task_id="t1", task_type="implement", description="do work"):
    return TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description=description,
        branch="main",
        priority=3,
        context={},
    )


# ---------------------------------------------------------------------------
# Server construction
# ---------------------------------------------------------------------------


class TestBuild:
    def test_returns_fastmcp_with_attached_queue(self, tmp_db):
        mcp = build_mcp_server(tmp_db)
        # Internal: the queue is stashed on the server for tests / introspection.
        assert mcp._agent_crew_queue is not None
        # Confirm it's pointed at our temp DB by enqueueing through it.
        mcp._agent_crew_queue.enqueue(_make_task("t-attach"))
        assert any(t.task_id == "t-attach" for t in TaskQueue(tmp_db).list_tasks())


# ---------------------------------------------------------------------------
# get_next_task / get_next_discuss_task
# ---------------------------------------------------------------------------


class TestGetNextTask:
    @pytest.mark.parametrize("discuss", [False, True])
    @pytest.mark.parametrize("exc,kind", [
        (RuntimeError("guard broke"), "config_error"),
        (sqlite3.OperationalError("database is locked"), "transient"),
        (sqlite3.OperationalError("no such table: tasks"), "config_error"),
    ])
    def test_guard_error_refuses_delivery_with_typed_reason(self, tmp_db, monkeypatch, exc, kind, discuss):
        from agent_crew import server
        guard_task = _make_task("t-guard", task_type="discuss" if discuss else "review")
        if discuss:
            guard_task.context = {"agent": "claude"}
        TaskQueue(tmp_db).enqueue(guard_task)
        monkeypatch.setattr(server, "_guard_description",
                            lambda task: (_ for _ in ()).throw(exc))
        mcp = build_mcp_server(tmp_db)
        result = (_call_tool(mcp, "get_next_discuss_task", agent="claude") if discuss else
                  _call_tool(mcp, "get_next_task", role="reviewer", agent="claude"))
        assert result == {"task_id": "t-guard", "dispatch_refused": "guard_unavailable"}
        task = TaskQueue(tmp_db).get_task("t-guard")
        assert task.status == "needs_human"
        assert task.error_info["kind"] == kind

    def test_returns_dict_for_pending_task(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-impl"))
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_next_task", role="implementer", agent="codex")
        assert result is not None
        assert result["task_id"] == "t-impl"
        assert result["task_type"] == "implement"
        # And the queue side: task is now in_progress.
        assert mcp._agent_crew_queue.has_in_progress("implement")

    def test_empty_queue_returns_none(self, tmp_db):
        mcp = build_mcp_server(tmp_db)
        assert _call_tool(mcp, "get_next_task", role="implementer", agent="codex") is None

    def test_role_filter_skips_other_types(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-rev", task_type="review"))
        mcp = build_mcp_server(tmp_db)
        # Asking for an implementer task should not surface the review one.
        assert _call_tool(mcp, "get_next_task", role="implementer", agent="codex") is None
        # But a reviewer call sees it.
        result = _call_tool(mcp, "get_next_task", role="reviewer")
        assert result is not None
        assert result["task_id"] == "t-rev"

    def test_discuss_path(self, tmp_db):
        # discuss tasks use a separate dequeue scoped on the agent, not role.
        q = TaskQueue(tmp_db)
        task = _make_task("d-claude", task_type="discuss")
        task.context = {"agent": "claude"}
        q.enqueue(task)
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_next_discuss_task", agent="claude")
        assert result is not None
        assert result["task_id"] == "d-claude"

    # ----- Phase 3 (#106): dynamic role reassignment via agent_override -----

    def test_default_agent_role_resolved_when_role_omitted(self, tmp_db):
        """Calling get_next_task with only an agent name must resolve the
        agent's default role (codex→implementer)."""
        TaskQueue(tmp_db).enqueue(_make_task("t-impl", task_type="implement"))
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_next_task", agent="codex")
        assert result is not None
        assert result["task_id"] == "t-impl"

    def test_agent_override_pulls_off_role_task(self, tmp_db):
        """Operator override (`crew run --reviewer gemini`) sets
        agent_override on a review task. gemini (default tester) must
        pick it up despite task_type=review."""
        q = TaskQueue(tmp_db)
        task = _make_task("t-rev-by-gemini", task_type="review")
        task.context = {"agent_override": "gemini"}
        q.enqueue(task)
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_next_task", agent="gemini")
        assert result is not None
        assert result["task_id"] == "t-rev-by-gemini"

    def test_override_for_other_agent_blocks_pickup(self, tmp_db):
        """An explicit reviewer override beats the new provider default."""
        q = TaskQueue(tmp_db)
        task = _make_task("t-rev-fallback", task_type="review")
        task.context = {"agent_override": "codex"}
        q.enqueue(task)
        mcp = build_mcp_server(tmp_db)
        assert _call_tool(mcp, "get_next_task", agent="claude") is None
        result = _call_tool(mcp, "get_next_task", agent="codex")
        assert result is not None
        assert result["task_id"] == "t-rev-fallback"

    def test_implementer_override_beats_new_default(self, tmp_db):
        task = _make_task("t-impl-by-claude", task_type="implement")
        task.context = {"agent_override": "claude"}
        TaskQueue(tmp_db).enqueue(task)
        mcp = build_mcp_server(tmp_db)
        assert _call_tool(mcp, "get_next_task", agent="codex") is None
        assert _call_tool(mcp, "get_next_task", agent="claude")["task_id"] == "t-impl-by-claude"

    def test_override_takes_precedence_over_default_role(self, tmp_db):
        """Two pending tasks: a default-role implement for codex, and
        a review claimed by codex via override. The override task
        wins because phase 1 of dequeue prefers explicit claims."""
        q = TaskQueue(tmp_db)
        # Default-role task for codex (no override).
        q.enqueue(_make_task("t-impl-default", task_type="implement"))
        # Override-claimed task.
        review_task = _make_task("t-rev-override", task_type="review")
        review_task.context = {"agent_override": "codex"}
        q.enqueue(review_task)
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_next_task", agent="codex")
        assert result is not None
        assert result["task_id"] == "t-rev-override"

    def test_explicit_role_overrides_default(self, tmp_db):
        """Operator can still pass `role` explicitly when they need
        a non-default routing."""
        q = TaskQueue(tmp_db)
        q.enqueue(_make_task("t-rev", task_type="review"))
        mcp = build_mcp_server(tmp_db)
        # codex asking for reviewer pulls the review even though its
        # default role is implementer.
        result = _call_tool(mcp, "get_next_task", agent="codex",
                            role="reviewer")
        assert result is not None
        assert result["task_id"] == "t-rev"


# ---------------------------------------------------------------------------
# submit_result
# ---------------------------------------------------------------------------


class TestSubmitResult:
    def test_submit_result_reads_task_by_id_without_scanning(self, tmp_db, monkeypatch):
        TaskQueue(tmp_db).enqueue(_make_task("t-no-scan"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="implementer", agent="codex")
        monkeypatch.setattr(mcp._agent_crew_queue, "list_tasks", lambda *a, **k: (
            _ for _ in ()).throw(AssertionError("MCP submit scanned all tasks")))
        ack = _call_tool(mcp, "submit_result", task_id="t-no-scan",
                         status="needs_human", summary="operator decision")
        assert ack["acknowledged"] is True

    def test_get_task_reads_by_id_without_scanning(self, tmp_db, monkeypatch):
        TaskQueue(tmp_db).enqueue(_make_task("t-lookup"))
        mcp = build_mcp_server(tmp_db)
        monkeypatch.setattr(mcp._agent_crew_queue, "list_tasks", lambda *a, **k: (
            _ for _ in ()).throw(AssertionError("MCP lookup scanned all tasks")))
        assert _call_tool(mcp, "get_task", task_id="t-lookup")["task_id"] == "t-lookup"

    def test_completed_path_returns_ack(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-ok"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="implementer", agent="codex")  # transition to in_progress
        ack = _call_tool(mcp, "submit_result", task_id="t-ok",
                         status="completed", summary="done")
        assert ack["acknowledged"] is True
        assert ack["task_type"] == "implement"

    def test_failed_status_carries_summary(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-fail"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="implementer", agent="codex")
        ack = _call_tool(mcp, "submit_result", task_id="t-fail",
                         status="failed", summary="boom")
        assert ack["acknowledged"] is True

    def test_invalid_status_returns_error_not_raise(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-bad"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="implementer", agent="codex")
        ack = _call_tool(mcp, "submit_result", task_id="t-bad",
                         status="weird", summary="?")
        assert ack["acknowledged"] is False
        assert "error" in ack

    def test_unknown_task_returns_error(self, tmp_db):
        mcp = build_mcp_server(tmp_db)
        ack = _call_tool(mcp, "submit_result", task_id="ghost",
                         status="completed", summary="-")
        assert ack["acknowledged"] is False
        assert "error" in ack

    def test_review_findings_propagate_to_queue(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-rev", task_type="review"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="reviewer")
        ack = _call_tool(
            mcp,
            "submit_result",
            task_id="t-rev",
            status="completed",
            summary="Reviewed this change and found an off-by-one error.",
            verdict="request_changes",
            findings=["[bug] off-by-one in step 2"],
        )
        assert ack["acknowledged"] is True

    def test_review_on_remote_default_branch_does_not_enqueue_fix(self, tmp_db, monkeypatch):
        """MCP has a repo identity but no checkout from which to read origin/HEAD."""
        monkeypatch.delenv("AGENT_CREW_MAIN_BRANCH", raising=False)
        monkeypatch.setattr("agent_crew.pipeline._repo_default_branch", lambda repo: "trunk")
        q = TaskQueue(tmp_db)
        review = _make_task("review-trunk-probe", task_type="review")
        review.branch = "trunk"
        review.context = {"repo": "owner/repo"}
        q.enqueue(review)
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="reviewer")

        ack = _call_tool(
            mcp, "submit_result", task_id=review.task_id, status="completed",
            summary="Reviewed this change and found a blocking issue on trunk.",
            verdict="request_changes", findings=["HIGH file.py:1 - blocking issue"],
        )

        assert ack["acknowledged"] is True
        assert [t for t in q.list_tasks() if t.task_type == "implement"] == []


# ---------------------------------------------------------------------------
# bump_activity / get_task / list_pending / cancel_task
# ---------------------------------------------------------------------------


class TestAuxTools:
    def test_bump_activity(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-bump"))
        mcp = build_mcp_server(tmp_db)
        _call_tool(mcp, "get_next_task", role="implementer", agent="codex")
        ack = _call_tool(mcp, "bump_activity", task_id="t-bump")
        assert ack["acknowledged"] is True

    def test_get_task_returns_dict(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-look"))
        mcp = build_mcp_server(tmp_db)
        result = _call_tool(mcp, "get_task", task_id="t-look")
        assert result is not None
        assert result["task_id"] == "t-look"

    def test_get_task_unknown_returns_none(self, tmp_db):
        mcp = build_mcp_server(tmp_db)
        assert _call_tool(mcp, "get_task", task_id="ghost") is None

    def test_list_pending_filters_by_role(self, tmp_db):
        q = TaskQueue(tmp_db)
        q.enqueue(_make_task("t-i1", task_type="implement"))
        q.enqueue(_make_task("t-i2", task_type="implement"))
        q.enqueue(_make_task("t-r", task_type="review"))
        mcp = build_mcp_server(tmp_db)
        impl = _call_tool(mcp, "list_pending", role="implementer")
        assert {x["task_id"] for x in impl} == {"t-i1", "t-i2"}
        rev = _call_tool(mcp, "list_pending", role="reviewer")
        assert [x["task_id"] for x in rev] == ["t-r"]

    def test_list_pending_unknown_role_returns_empty(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task())
        mcp = build_mcp_server(tmp_db)
        assert _call_tool(mcp, "list_pending", role="bogus") == []

    def test_cancel_task_idempotent(self, tmp_db):
        TaskQueue(tmp_db).enqueue(_make_task("t-cancel"))
        mcp = build_mcp_server(tmp_db)
        ack = _call_tool(mcp, "cancel_task", task_id="t-cancel")
        assert ack["acknowledged"] is True
        # Cancelling again must not raise.
        ack2 = _call_tool(mcp, "cancel_task", task_id="t-cancel")
        assert ack2["acknowledged"] is True

    def test_get_next_task_refuses_codex_effort_and_corrupted_escalation(self, tmp_db, monkeypatch):
        """#1272: MCP pull cannot apply Codex -c reasoning effort and refuses corrupted rows."""
        import json as _json
        import sqlite3 as _sqlite3

        monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
        q = TaskQueue(tmp_db)
        rca = {
            "category": "IMPLEMENTATION",
            "observed": "obs", "expected": "exp", "root_cause": "rc",
            "corrective_strategy": "Escalate codex to gpt-x@high.",
            "evidence_ref": "c1", "acceptance": "ok",
        }
        q.enqueue(TaskRequest(
            task_id="t-mcp-high", task_type="implement", description="work",
            branch="agent/1272", project="p",
            context={"risk_tier": 1, "repo": "o/r", "issue": 1272,
                     "failure_rca": rca, "model_escalation": {"codex": "gpt-x@high"}},
        ))
        mcp = build_mcp_server(tmp_db)
        out_high = _call_tool(mcp, "get_next_task", agent="codex", role="implementer")
        assert out_high["dispatch_refused"] == "invalid_model_escalation:effort_unsupported_channel:api"
        assert out_high["recovered"] is True
        assert "dispatch_nonce" not in out_high and "description" not in out_high
        assert q.get_task_status("t-mcp-high") == "needs_human"

        q.enqueue(_make_task("t-mcp-ultra"))
        with _sqlite3.connect(tmp_db) as conn:
            ctx = _json.loads(conn.execute(
                "SELECT context FROM tasks WHERE task_id=?", ("t-mcp-ultra",)
            ).fetchone()[0] or "{}")
            ctx["model_escalation"] = {"codex": "gpt-x@ultra"}
            conn.execute(
                "UPDATE tasks SET context=? WHERE task_id=?",
                (_json.dumps(ctx), "t-mcp-ultra"),
            )
            conn.commit()
        out_ultra = _call_tool(mcp, "get_next_task", agent="codex", role="implementer")
        assert out_ultra["dispatch_refused"] == "invalid_model_escalation:effort"
        assert out_ultra["recovered"] is True
        assert "dispatch_nonce" not in out_ultra and "description" not in out_ultra
        assert q.get_task_status("t-mcp-ultra") == "failed"

        with _sqlite3.connect(tmp_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM dispatch_nonces").fetchone()[0] == 0
        for tid in ("t-mcp-high", "t-mcp-ultra"):
            assert [e for e in q.get_exec_state(tid)["events"] if e["event"] == "dispatched"] == []
