"""Athena's opt-in Gemini implement policy and bounded fallback."""
import json
import pytest
from agent_crew.role_mapping import role_policy, role_policy_refusal

pytestmark = pytest.mark.gemini_policy

@pytest.mark.parametrize("project,allowed", [("athena", True), ("demo", False), ("", False)])
def test_project_policy(project, allowed):
    assert ("gemini" in role_policy(project=project)["implementer"]) is allowed

@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_override_required(agent):
    assert role_policy_refusal("implementer", agent, project="athena", context={})
    assert role_policy_refusal("coder", agent, project="athena",
                               context={"agent_override": agent}) is None

def test_rollback(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENTER_PROJECTS", "")
    assert role_policy(project="athena")["implementer"] == ["claude", "codex"]
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENTER_PROJECTS", "athena,demo")
    assert "gemini" not in role_policy(project="demo")["implementer"]

from fastapi.testclient import TestClient
from agent_crew import server
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import RoleResolutionError, effective_role_mapping
from agent_crew.pipeline import auto_fallback_failed_task, auto_enqueue_fix

def setup(tmp_path, project="athena", roles=None):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "project": project,
        "role_agents": roles or {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {a: str(tmp_path / a) for a in ("gemini", "codex", "claude")}}))
    return TaskQueue(str(tmp_path / "tasks.db")), state

def task(task_id="impl", task_type="implement", **context):
    return TaskRequest(task_id=task_id, task_type=task_type, description="technical change",
                       branch="agent/1102", context={"risk_tier": 1, **context})

@pytest.mark.parametrize("override", ["gemini", "agy", None])
def test_admission_and_dispatch_target(tmp_path, override):
    queue, state = setup(tmp_path)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="athena",
                            watchdog_disabled=True, anomaly_disabled=True)
    context = {"risk_tier": 1}
    if override:
        context["agent_override"] = override
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "impl", "task_type": "implement", "description": "technical",
            "branch": "agent/1102", "project": "athena", "context": context})
        assert response.status_code == 201, response.text
        selected, _ = app.state.resolve_dispatch_target(queue.get_task("impl"), "implementer")
        assert selected == ("gemini" if override else "codex")
        assert client.get("/policy/roles").json()["roles"]["implementer"] == ["claude", "codex", "gemini"]

@pytest.mark.parametrize("context", [
    {"agent_override": "gemini"}, {"agent_override": "agy"}, {"implementer_agent": "gemini"},
    {"agent_override": "gemini", "fix_round": 1}, {"agent_override": "agy", "retry_of": "old"}])
def test_non_athena_admission_is_typed_and_never_queued(tmp_path, context):
    queue, state = setup(tmp_path, "demo")
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="demo",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "demo"}, json={
            "task_id": "impl", "task_type": "implement", "description": "technical",
            "project": "demo", "context": {"risk_tier": 1, **context}})
        assert response.status_code == 422
        assert "gemini_athena_only" in response.text
        assert queue.get_task("impl") is None

def test_role_mapping_cannot_opt_in(tmp_path):
    roles = {"implementer": "gemini", "reviewer": "claude", "tester": "script"}
    assert effective_role_mapping({"role_agents": roles}, project="athena")[0]["implementer"] == "codex"
    with pytest.raises(RoleResolutionError, match="gemini_athena_only"):
        effective_role_mapping({"role_agents": roles}, project="demo")

@pytest.mark.parametrize("reviewer", ["gemini", "agy"])
def test_self_review_admission(tmp_path, reviewer):
    queue, state = setup(tmp_path)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="athena",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "impl", "task_type": "implement", "description": "technical",
            "project": "athena", "context": {
                "risk_tier": 1, "agent_override": "gemini", "reviewer_agent": reviewer}})
        assert response.status_code == 422

@pytest.mark.parametrize("kind", ["provider_limit", "timeout"])
def test_fallback_chain_is_bounded_typed_and_idempotent(tmp_path, kind):
    queue, _ = setup(tmp_path)
    current = task(agent_override="gemini")
    queue.enqueue(current)
    for target in ("codex", "claude", None):
        result = TaskResult(task_id=current.task_id, status="failed", summary="provider failure",
                            error_info={"kind": kind})
        queue.submit_result(current.task_id, result)
        assert auto_fallback_failed_task(queue, current.task_id, result, "implement")
        assert auto_fallback_failed_task(queue, current.task_id, result, "implement")
        if target:
            successor = queue.get_task(f"{current.task_id}-fallback-{target}")
            assert successor.context["agent_override"] == target
            events = queue.get_exec_state(current.task_id)["events"]
            events = [e for e in events if e["event"] == "gemini_implement_fallback"]
            assert len(events) == 1
            assert events[0]["kind"] == kind and events[0]["to_agent"] == target
            current = successor
        else:
            assert len(queue.list_tasks()) == 3

@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_lineage_independence_survives_codex_fallback_and_pull(tmp_path, agent):
    queue, _ = setup(tmp_path)
    queue.enqueue(task("first", agent_override="gemini"))
    queue.enqueue(task("second", agent_override="codex", prev_task_id="first", fallback_from_task_id="first"))
    for ended in ("first", "second"):
        queue.submit_result(ended, TaskResult(task_id=ended, status="failed", summary="superseded"))
    review = task("review", "review", prev_task_id="second", implementer_agent="codex",
                  agent_override=agent, pr_number=1102)
    queue.enqueue(review)
    assert queue.gemini_implemented_lineage(review)
    assert queue.dequeue(agent=agent, role="reviewer") is None

@pytest.mark.parametrize("project", ["athena", "demo"])
def test_coder_pull_project_scope(tmp_path, project, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    queue, state = setup(tmp_path, project)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project=project,
                            watchdog_disabled=True, anomaly_disabled=True)
    if project == "athena":
        queue.enqueue(task(agent_override="gemini"))
    else:
        queue.enqueue(task())
    with TestClient(app) as client:
        response = client.get("/tasks/next", params={"agent": "gemini", "role": "coder"},
                              headers={"X-Agent-Crew-Project": project})
        if project == "athena":
            assert response.status_code == 200, response.text
            assert response.json()["task_id"] == "impl"
        else:
            assert response.json() is None
            assert queue.get_task_status("impl") == "pending"

@pytest.mark.parametrize("original_agent", ["gemini", "codex"])
def test_fix_round_inherits_actual_override(tmp_path, monkeypatch, original_agent):
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "3")
    queue, _ = setup(tmp_path)
    queue.enqueue(task("first", agent_override=original_agent, crew_run_branch=True))
    queue.submit_result("first", TaskResult(task_id="first", status="completed", summary="done", pr_number=1102))
    queue.enqueue(task("review", "review", prev_task_id="first", implementer_agent="gemini", pr_number=1102))
    queue.submit_result("review", TaskResult(task_id="review", status="completed", summary="fix",
        verdict="request_changes", findings=["HIGH x.py:1 - broken"], pr_number=1102))
    fix = auto_enqueue_fix(queue, "review", pr_state_fn=lambda pr: "open", repo="owner/repo",
                           comment_fn=lambda *a: None, already_announced_fn=lambda *a: False)
    assert fix
    fix_context = queue.get_task(fix).context
    if original_agent == "gemini":
        assert fix_context["agent_override"] == "gemini"
        other = tmp_path / "demo"
        other.mkdir()
        other_queue, _ = setup(other, "demo")
        with pytest.raises(RoleResolutionError, match="gemini_athena_only"):
            other_queue.enqueue(task("foreign-fix", **fix_context))
    else:
        assert "agent_override" not in fix_context

def test_gemini_pull_cannot_take_default_implement(tmp_path):
    queue, _ = setup(tmp_path)
    queue.enqueue(task())
    assert queue.dequeue(agent="gemini", role="coder") is None
    assert queue.dequeue(agent="codex", role="coder").task_id == "impl"

@pytest.mark.parametrize("project", ["athena", "demo"])
def test_mcp_coder_scope(tmp_path, project):
    from agent_crew.mcp_server import build_mcp_server
    queue, _ = setup(tmp_path, project)
    queue.enqueue(task(**({"agent_override": "gemini"} if project == "athena" else {})))
    mcp = build_mcp_server(queue._db_path)
    response = mcp._tool_manager._tools["get_next_task"].fn(agent="gemini", role="coder")
    if project == "athena":
        assert response["task_id"] == "impl"
        assert "dispatch_refused" not in response
    else:
        assert response is None
        assert queue.get_task_status("impl") == "pending"

@pytest.mark.parametrize("kind", ["agent_failed", "config_error", "transient"])
def test_fallback_does_not_substitute_for_other_failure_kinds(tmp_path, kind):
    queue, _ = setup(tmp_path)
    queue.enqueue(task(agent_override="gemini"))
    result = TaskResult(task_id="impl", status="failed", summary="failure", error_info={"kind": kind})
    queue.submit_result("impl", result)
    assert not auto_fallback_failed_task(queue, "impl", result, "implement")
    assert len(queue.list_tasks()) == 1

def test_rollback_blocks_fallback(tmp_path, monkeypatch):
    queue, _ = setup(tmp_path)
    queue.enqueue(task(agent_override="gemini"))
    result = TaskResult(task_id="impl", status="failed", summary="failure", error_info={"kind": "timeout"})
    queue.submit_result("impl", result)
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENTER_PROJECTS", "")
    assert not auto_fallback_failed_task(queue, "impl", result, "implement")

def test_lineage_review_refused_at_http_admission_and_dispatch(tmp_path):
    queue, state = setup(tmp_path)
    queue.enqueue(task("first", agent_override="gemini"))
    queue.record_attribution("first", agent="gemini", task_type="implement")
    queue.enqueue(task("second", agent_override="codex", prev_task_id="first"))
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="athena",
                            watchdog_disabled=True, anomaly_disabled=True)
    context = {"risk_tier": 1, "prev_task_id": "second", "implementer_agent": "codex",
               "agent_override": "gemini", "pr_number": 1102}
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "review", "task_type": "review", "description": "review",
            "project": "athena", "context": context})
        assert response.status_code == 422
        assert "reviewer_matches_implementer" in response.text
        queue.enqueue(task("stored-review", "review", **context))
        claimed = queue.dequeue(role="reviewer")
        assert app.state.refuse_self_review(claimed, "agy")
        assert queue.get_result("stored-review").status == "needs_human"

def test_gemini_role_reviewer_cannot_review_gemini_implement(tmp_path):
    roles = {"implementer": "codex", "reviewer": "gemini", "tester": "script"}
    queue, state = setup(tmp_path, roles=roles)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="athena",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "impl", "task_type": "implement", "description": "technical",
            "project": "athena", "context": {"risk_tier": 1, "agent_override": "gemini"}})
        assert response.status_code == 422
        assert "reviewer_matches_implementer" in response.text

@pytest.mark.parametrize("kind,status", [("provider_limit", "failed"), ("timeout", "timed_out")])
def test_dispatcher_terminal_failure_enters_fallback(tmp_path, kind, status):
    queue, state = setup(tmp_path)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="athena",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        queue.enqueue(task(agent_override="gemini"))
        assert queue.dequeue(role="implementer")
        assert app.state.fail_if_active("impl", kind, status=status, kind=kind)
        successor = queue.get_task("impl-fallback-codex")
        assert successor is not None
        assert successor.context["agent_override"] == "codex"

def test_non_athena_role_assignment_is_refused_at_admission(tmp_path):
    roles = {"implementer": "gemini", "reviewer": "claude", "tester": "script"}
    queue, state = setup(tmp_path, "demo", roles=roles)
    app = server.create_app(db_path=queue._db_path, state_path=str(state), project="demo",
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post("/tasks", headers={"X-Agent-Crew-Project": "demo"}, json={
            "task_id": "impl", "task_type": "implement", "description": "technical",
            "project": "demo", "context": {"risk_tier": 1}})
        assert response.status_code == 422
        assert "gemini_athena_only" in response.text
        assert queue.get_task("impl") is None


# Fix round 1 (review-impl-1102-gemini-athena-cx-r0): the dispatcher's
# failover gate admits only real #1102 chain rounds.
from agent_crew.pipeline import gemini_fallback_chain_position, is_gemini_fallback_round


def _chain_row(queue, task_id, override, parent=None):
    queue.enqueue(task(task_id, agent_override=override))
    if parent is not None:  # untrusted enqueue drops lineage keys; the chain patches it in
        queue.patch_context(task_id, {"fallback_from_task_id": parent})


@pytest.mark.parametrize("rows,expected", [
    ([("self", "gemini", None)], "gemini"),
    ([("self", "agy", None)], "gemini"),
    ([("gem", "gemini", None), ("gem-fallback-codex", "codex", "gem")], "codex"),
    ([("gem", "gemini", None), ("gem-fallback-codex", "codex", "gem"),
      ("gem-fallback-codex-fallback-claude", "claude", "gem-fallback-codex")], "claude"),
    ([("self", "codex", "self")], None),                     # cloud-cap self-edge
    ([("gem", "gemini", None), ("self", "codex", "gem")], None),  # provider pair, not the chain's id
    ([("cdx", "codex", None), ("cdx-fallback-codex", "codex", "cdx")], None),
    ([("gem-fallback-codex", "codex", "gem")], None),        # parent missing
    ([("self", "codex", "")], None),
    ([("self", "codex", None)], None),
    # Claude after a Codex fallback that was not itself a Gemini successor.
    ([("cdx", "codex", None), ("cdx-fallback-claude", "claude", "cdx")], None),
    ([("cdx", "codex", "cdx"), ("cdx-fallback-claude", "claude", "cdx")], None),
    ([("gem", "gemini", None), ("x", "codex", "gem"), ("x-fallback-claude", "claude", "x")], None),
    ([("gem", "gemini", None), ("gem-fallback-claude", "claude", "gem")], None),  # skipped a slot
])
def test_gemini_fallback_chain_position(tmp_path, rows, expected):
    queue, _ = setup(tmp_path)
    for row in rows:
        _chain_row(queue, *row)
    last = queue.get_task(rows[-1][0])
    assert gemini_fallback_chain_position(queue, last) == expected
    assert is_gemini_fallback_round(queue, last) is (expected is not None)


@pytest.mark.parametrize("rows", [
    [("cdx", "codex", None), ("cdx-fallback-claude", "claude", "cdx")],
    [("gem", "gemini", None), ("x", "codex", "gem"), ("x-fallback-claude", "claude", "x")],
])
def test_non_chain_claude_failure_is_not_labelled_exhausted(tmp_path, rows):
    queue, _ = setup(tmp_path)
    for row in rows:
        _chain_row(queue, *row)
    task_id = rows[-1][0]
    result = TaskResult(task_id=task_id, status="failed", summary="limit",
                        error_info={"kind": "provider_limit"})
    queue.submit_result(task_id, result)
    assert not auto_fallback_failed_task(queue, task_id, result, "implement")
    events = [e["event"] for e in queue.get_exec_state(task_id)["events"]]
    assert "gemini_implement_fallback_exhausted" not in events


def _dispatch_codex_failure(tmp_path, monkeypatch, port, *, project, context, stream, parent=None,
                            task_id="capped", agent="codex", parents=()):
    import os
    import time
    from unittest.mock import AsyncMock, MagicMock, patch
    worktree = tmp_path / agent
    worktree.mkdir()
    (worktree / ".git").mkdir()
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"project": project, "worktrees": {agent: str(worktree)}}))
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    for row in parents:  # earlier chain rounds, already terminal
        _chain_row(queue, *row)
        queue.submit_result(row[0], TaskResult(task_id=row[0], status="failed", summary="limit",
                                               error_info={"kind": "provider_limit"}))
    if parent:
        queue.enqueue(task(parent, agent_override="gemini"))
        queue.submit_result(parent, TaskResult(task_id=parent, status="failed", summary="gemini 429",
                                               error_info={"kind": "provider_limit"}))
    lineage = {k: context.pop(k) for k in ("fallback_from_task_id",) if k in context}
    queue.enqueue(TaskRequest(task_id, "implement", "work", branch="main",
                              context={"risk_tier": 1, **context}))
    queue.patch_context(task_id, lineage)  # as claude_cloud._route_capped_implement does
    assert queue.get_task(task_id).context.get("fallback_from_task_id") == lineage.get("fallback_from_task_id")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")

    async def fake_subprocess(*args, **kwargs):
        kwargs["stdout"].write(stream.encode())
        kwargs["stdout"].flush()
        proc = MagicMock(returncode=1, pid=os.getpid())
        from tests.dispatch_stdin import CapturedStdin
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=1)
        return proc

    seen = set()
    with patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess), \
         patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
        app = server.create_app(queue._db_path, pane_map={}, port=port, state_path=str(state),
                                project=project, watchdog_disabled=True, anomaly_disabled=True)
        with TestClient(app):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                row = queue.get_task(task_id)
                seen.add(row.status)
                if row.status in ("blocked", "failed", "timed_out") or (row.context or {}).get("transient_retry_attempt"):
                    break
                time.sleep(0.02)
    return queue, seen


def _codex_quota_stream():
    message = "You’ve hit your usage limit. Try again at 3:10 PM."
    return "\n".join((
        json.dumps({"type": "error", "message": message}, ensure_ascii=False),
        json.dumps({"type": "turn.failed", "error": {"message": message}}, ensure_ascii=False),
    )) + "\n"


@pytest.mark.parametrize("project,fallback_from", [
    ("athena", "capped"),   # claude_cloud cap reroute: fallback_from_task_id == own id
    ("athena", "ghost"),    # fallback parent missing from the DB
    ("demo", "capped"),     # non-Athena: the gate is never taken
])
def test_non_chain_codex_quota_still_parks(tmp_path, monkeypatch, unused_tcp_port,
                                           project, fallback_from):
    queue, _ = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project=project,
        context={"agent_override": "codex", "fallback_from_task_id": fallback_from},
        stream=_codex_quota_stream())
    assert queue.get_task_status("capped") == "blocked"
    assert "codex_quota_hold" in queue.get_task("capped").error_info
    assert [t.task_id for t in queue.list_tasks() if "-fallback-" in t.task_id] == []


def test_cloud_cap_reroute_timeout_still_requeues(tmp_path, monkeypatch, unused_tcp_port):
    queue, seen = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project="athena",
        context={"agent_override": "codex", "fallback_from_task_id": "capped"},
        stream=json.dumps({"type": "error", "code": "TIMEOUT", "message": "deadline"}) + "\n")
    assert queue.get_task("capped").context.get("transient_retry_attempt", 0) >= 1
    assert "failed" not in seen
    assert [t.task_id for t in queue.list_tasks() if "-fallback-" in t.task_id] == []


def test_real_chain_codex_round_still_falls_back_to_claude(tmp_path, monkeypatch, unused_tcp_port):
    queue, _ = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project="athena", parent="gem",
        task_id="gem-fallback-codex",
        context={"agent_override": "codex", "fallback_from_task_id": "gem"},
        stream=_codex_quota_stream())
    assert queue.get_task_status("gem-fallback-codex") == "failed"
    successor = queue.get_task("gem-fallback-codex-fallback-claude")
    assert successor is not None and successor.context["agent_override"] == "claude"


def test_provider_pair_without_chain_id_still_parks(tmp_path, monkeypatch, unused_tcp_port):
    # A Codex row pointing at a Gemini task is not provenance by itself.
    queue, _ = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project="athena", parent="gem",
        context={"agent_override": "codex", "fallback_from_task_id": "gem"},
        stream=_codex_quota_stream())
    assert queue.get_task_status("capped") == "blocked"
    assert [t.task_id for t in queue.list_tasks() if "-fallback-" in t.task_id] == []


_CHAIN = [("gem", "gemini", None), ("gem-fallback-codex", "codex", "gem")]
_FINAL = "gem-fallback-codex-fallback-claude"


@pytest.mark.parametrize("code,kind", [("TIMEOUT", "timeout"), ("QUOTA_EXHAUSTED", "provider_limit")])
def test_final_claude_round_exhausts_chain_in_dispatcher(tmp_path, monkeypatch, unused_tcp_port,
                                                         code, kind):
    stream = json.dumps({"type": "result", "is_error": True, "code": code}) + "\n"
    queue, seen = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project="athena", parents=_CHAIN,
        task_id=_FINAL, agent="claude",
        context={"agent_override": "claude", "fallback_from_task_id": "gem-fallback-codex"},
        stream=stream)
    row = queue.get_task(_FINAL)
    assert row.status == "failed"
    assert row.error_info["kind"] == kind
    assert not (row.context or {}).get("transient_retry_attempt")  # no same-role retry
    assert sorted(t.task_id for t in queue.list_tasks()) == sorted([*(r[0] for r in _CHAIN), _FINAL])
    events = [e["event"] for e in queue.get_exec_state(_FINAL)["events"]]
    assert events.count("gemini_implement_fallback_exhausted") == 1


@pytest.mark.parametrize("parents,task_id,parent_id", [
    ([("cdx", "codex", None)], "cdx-fallback-claude", "cdx"),
    ([("gem", "gemini", None), ("x", "codex", "gem")], "x-fallback-claude", "x"),
])
def test_non_chain_claude_timeout_keeps_transient_requeue(tmp_path, monkeypatch, unused_tcp_port,
                                                          parents, task_id, parent_id):
    stream = json.dumps({"type": "result", "is_error": True, "code": "TIMEOUT"}) + "\n"
    queue, seen = _dispatch_codex_failure(
        tmp_path, monkeypatch, unused_tcp_port, project="athena", parents=parents,
        task_id=task_id, agent="claude",
        context={"agent_override": "claude", "fallback_from_task_id": parent_id},
        stream=stream)
    assert queue.get_task(task_id).context.get("transient_retry_attempt", 0) >= 1
    assert "failed" not in seen
    events = [e["event"] for e in queue.get_exec_state(task_id)["events"]]
    assert "gemini_implement_fallback_exhausted" not in events
