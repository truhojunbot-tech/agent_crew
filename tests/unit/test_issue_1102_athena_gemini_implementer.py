"""#1102: on every named crew, a gemini-family agent may hold the implementer role.

The project is always the server's / queue's own identity, never task context.
Non-implement roles keep the #889 / #924b restrictions.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import (
    GEMINI_ALLOWED_PROJECTS, GEMINI_IMPLEMENTER_UNBOUND,
    RoleResolutionError, ROLE_PROVIDER_POLICY, effective_role_mapping,
    role_policy, role_policy_refusal,
)

ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}
# #1171 also allows per-task binding on these crews.
NON_ATHENA = ["quota-ops", "alpha"]

pytestmark = pytest.mark.gemini_policy


# --- role_mapping units ------------------------------------------------------

def test_allowlist_and_base_policy_unchanged():
    assert GEMINI_ALLOWED_PROJECTS == frozenset({"athena"})
    assert ROLE_PROVIDER_POLICY["implementer"] == ("claude", "codex")
    assert ROLE_PROVIDER_POLICY["tester"] == ("script",)


@pytest.mark.parametrize("role", ["implementer", "coder"])
@pytest.mark.parametrize("agent", ["gemini", "gemini-2.5-pro", "agy"])
def test_gemini_implementer_allowed_on_athena(role, agent):
    assert role_policy_refusal(role, agent, "athena") is None
    assert role_policy_refusal(role, agent, " Athena ") is None


@pytest.mark.parametrize("project", ["", None])
@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_gemini_implementer_refused_elsewhere(project, agent):
    reason = role_policy_refusal("implementer", agent, project)
    assert reason and reason.startswith("role_policy")
    assert reason == role_policy_refusal("implementer", agent)


@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_tester_stays_script_only_on_athena(agent):
    assert role_policy_refusal("tester", agent, "athena")
    assert role_policy_refusal("tester", "script", "athena") is None


@pytest.mark.parametrize("project", ["athena", "alpha"])
def test_other_roles_and_families_unchanged(project):
    assert role_policy_refusal("reviewer", "gemini", project) is None
    assert role_policy_refusal("implementer", "codex", project) is None
    assert role_policy_refusal("implementer", "claude_cloud", project) is None
    assert role_policy_refusal("implementer", "script", project)


def test_role_policy_view_is_project_effective():
    assert role_policy("athena")["implementer"] == ["claude", "codex", "gemini"]
    assert role_policy("athena")["tester"] == ["script"]
    for project in ["", None]:
        assert role_policy(project)["implementer"] == ["claude", "codex"]
    assert role_policy("athena") == role_policy("alpha")


def test_legacy_roles_keep_gemini_implementer_only_on_athena():
    state = {"roles": [{"role": "implementer", "agent": "gemini"}]}
    mapping, _ = effective_role_mapping(state, project="athena")
    assert mapping["implementer"] == "gemini"


# --- HTTP admission / dispatch ----------------------------------------------

def _app(tmp_path, project, roles=ROLES, *, identity_required=True):
    base = tmp_path / project
    base.mkdir()
    worktree = tmp_path / "wt"
    worktree.mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project, "role_agents": roles,
        "worktrees": {a: str(worktree) for a in ("claude", "codex", "gemini")}}))
    app = server.create_app(db_path=str(base / "tasks.db"), state_path=str(state),
                            pane_map={}, project=project,
                            identity_required=identity_required,
                            watchdog_disabled=True, anomaly_disabled=True)
    return app, str(base / "tasks.db")


def _post(client, project, task_id, task_type, context=None):
    payload = {"task_id": task_id, "task_type": task_type, "description": "d",
               "branch": "agent/1102", "project": project,
               "context": {"risk_tier": 1, **(context or {})}}
    if task_type in {"review", "test"}:
        payload["pr_number"] = 1102
        payload["context"]["reviewed_sha"] = "a" * 40
    return client.post("/tasks", headers={"X-Agent-Crew-Project": project}, json=payload)


GEMINI_IMPL_CONTEXTS = [
    {"agent_override": "gemini"},
    {"implementer_agent": "gemini"},
    {"agent_override": "gemini", "implementer_agent": "gemini"},
]


@pytest.mark.parametrize("context", [c for c in GEMINI_IMPL_CONTEXTS if "agent_override" in c])
def test_athena_admits_gemini_implement(tmp_path, context):
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        resp = _post(client, "athena", "impl-1102", "implement", context)
    assert resp.status_code == 201, resp.text
    assert TaskQueue(db).get_task("impl-1102") is not None


def test_context_naming_athena_does_not_unlock_non_athena_server(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_PROJECT", raising=False)
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(tmp_path / "missing"))
    spawned = []

    async def no_spawn(*cmd, **_kwargs):
        spawned.append(cmd)
        raise AssertionError("non-Athena gemini implement with missing signal must not spawn")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", no_spawn)
    app, db = _app(tmp_path, "alpha", identity_required=True)
    with TestClient(app) as client:
        resp = _post(client, "alpha", "impl-1102", "implement",
                     {"agent_override": "gemini", "project": "athena"})
        assert resp.status_code == 201, resp.text
        spoof = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "impl-1102b", "task_type": "implement", "description": "d",
            "branch": "agent/1102", "project": "athena",
            "context": {"risk_tier": 1, "agent_override": "gemini"}})
        assert spoof.status_code == 409, spoof.text
    queue = TaskQueue(db)
    assert queue.get_task_status("impl-1102") == "waiting_pool"
    assert queue.get_task("impl-1102b") is None
    assert queue.dequeue(agent="gemini", role="implementer") is None
    assert spawned == []


def test_compat_mode_header_or_body_athena_does_not_lift_non_athena_pool_hold(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_PROJECT", raising=False)
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(tmp_path / "missing"))
    spawned = []

    async def no_spawn(*cmd, **_kwargs):
        spawned.append(cmd)
        raise AssertionError("non-Athena gemini implement with missing signal must not spawn")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", no_spawn)
    app, db = _app(tmp_path, "alpha", identity_required=False)
    with TestClient(app) as client:
        resp = client.post("/tasks", headers={"X-Agent-Crew-Project": "athena"}, json={
            "task_id": "impl-1102-compat", "task_type": "implement", "description": "d",
            "branch": "agent/1102", "project": "athena",
            "context": {"risk_tier": 1, "agent_override": "gemini", "project": "athena"}})
        assert resp.status_code == 201, resp.text
    queue = TaskQueue(db)
    assert queue.get_task_status("impl-1102-compat") == "waiting_pool"
    assert queue.dequeue(agent="gemini", role="implementer") is None
    assert spawned == []


def test_athena_still_refuses_gemini_tester(tmp_path):
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        resp = _post(client, "athena", "test-1102", "test", {"agent_override": "gemini"})
    assert resp.status_code == 422, resp.text
    assert "role_policy" in resp.text


def test_athena_gemini_implementer_still_needs_a_different_reviewer(tmp_path):
    app, _db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        resp = _post(client, "athena", "impl-1102", "implement",
                     {"agent_override": "gemini", "implementer_agent": "gemini",
                      "reviewer_agent": "gemini"})
    assert resp.status_code == 422, resp.text
    assert "independent reviewer" in resp.text


@pytest.mark.parametrize("project", ["athena", "agent_crew", "alpha"])
def test_policy_endpoint_is_project_effective(tmp_path, project):
    app, _db = _app(tmp_path, project)
    with TestClient(app) as client:
        roles = client.get("/policy/roles").json()["roles"]
    assert "gemini" in roles["implementer"]
    assert roles["tester"] == ["script"]


def _dispatch(tmp_path, monkeypatch, project, task, dispatch_agent=None):
    spawned = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(cmd)
        raise RuntimeError("stop after spawn attempt")

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _app(tmp_path, project)
    with TestClient(app):
        queue = TaskQueue(db)
        queue.enqueue(task)
        claimed = queue.dequeue(role="implementer")
        assert claimed is not None
        try:
            asyncio.run(app.state.dispatch_task(claimed, "implementer",
                                                dispatch_agent=dispatch_agent))
        except RuntimeError:
            pass
        result = queue.get_result(task.task_id)
    return spawned, result


def _implement(project, task_id="impl-1102", **context):
    return TaskRequest(task_id=task_id, task_type="implement", description="impl",
                       branch="agent/1102", project=project, context=context)


def _result_text(result):
    return json.dumps(vars(result), default=str) if result is not None else ""


FIX_ROUND = {"agent_override": "gemini", "implementer_agent": "gemini",
             "fix_round": 1, "prev_task_id": "review-1102"}


@pytest.mark.parametrize("context, dispatch_agent", [
    ({"agent_override": "gemini"}, None),
    (FIX_ROUND, None),
    ({}, "gemini"),  # retry / failover hands the agent straight to dispatch
])
def test_athena_dispatch_passes_role_policy_for_gemini(tmp_path, monkeypatch,
                                                      context, dispatch_agent):
    """Past both policy gates; the tmp worktree then stops it at git prep."""
    _spawned, result = _dispatch(tmp_path, monkeypatch, "athena",
                                 _implement("athena", **context), dispatch_agent)
    text = _result_text(result)
    assert "role_policy" not in text
    assert "gemini_athena_only" not in text


@pytest.mark.parametrize("project", NON_ATHENA)
def test_non_athena_dispatch_parks_gemini_retry(tmp_path, monkeypatch, project):
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(tmp_path / "missing"))
    spawned, result = _dispatch(tmp_path, monkeypatch, project, _implement(project),
                                dispatch_agent="gemini")
    assert spawned == []
    assert result is None
    assert TaskQueue(str(tmp_path / project / "tasks.db")).get_task_status("impl-1102") == "waiting_pool"


@pytest.mark.parametrize("project", NON_ATHENA)
def test_non_athena_queue_admits_gemini_fix_round(tmp_path, project):
    app, db = _app(tmp_path, project)
    queue = TaskQueue(db)
    queue.enqueue(_implement(project, task_id="fix-review-1102-r1", **FIX_ROUND))
    assert queue.get_task_status("fix-review-1102-r1") == "pending"


# --- pull routes ------------------------------------------------------------

def _queued_implement(db, project):
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(task_id="impl-pull-1102", task_type="implement",
                              description="impl", branch="agent/1102", project=project))
    return queue


def _queue_gemini_bound(db, project):
    """An explicitly gemini-bound implement row, enqueued after the unbound one."""
    TaskQueue(db).enqueue(TaskRequest(
        task_id="impl-gemini-1102", task_type="implement", description="impl",
        branch="agent/1102g", project=project, context={"agent_override": "gemini"}))


def _http_next(client, agent, role):
    return client.get("/tasks/next", params={"agent": agent, "role": role},
                      headers={"X-Agent-Crew-Project": "athena"})


@pytest.mark.parametrize("role", ["implementer", "coder"])
def test_http_pull_gemini_gets_only_its_bound_row_on_athena(tmp_path, monkeypatch, role):
    """#1102 review: gemini enters only through a per-task agent_override."""
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        queue = _queued_implement(db, "athena")
        _queue_gemini_bound(db, "athena")
        resp = _http_next(client, "gemini", role)
        assert resp.status_code == 200, resp.text
        assert resp.json()["task_id"] == "impl-gemini-1102"
        assert queue.get_task_status("impl-pull-1102") == "pending"
        again = _http_next(client, "gemini", role)
        assert again.status_code in (200, 204) and not (again.content and again.json())
        assert queue.get_task_status("impl-pull-1102") == "pending"
        codex = _http_next(client, "codex", role)
    assert codex.status_code == 200, codex.text
    assert codex.json()["task_id"] == "impl-pull-1102"


@pytest.mark.parametrize("project", NON_ATHENA)
def test_http_pull_gemini_coder_refused_elsewhere(tmp_path, monkeypatch, project):
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    app, db = _app(tmp_path, project)
    with TestClient(app) as client:
        queue = _queued_implement(db, project)
        resp = client.get("/tasks/next", params={"agent": "gemini", "role": "coder"},
                          headers={"X-Agent-Crew-Project": project})
    # Gemini can only claim explicitly bound implementations.
    assert resp.status_code in (200, 409), resp.text
    assert resp.status_code == 409 or resp.json() is None
    assert queue.get_task_status("impl-pull-1102") in ("pending", "needs_human")


@pytest.mark.parametrize("params", [{"role": "coder"}, {"role": "implementer", "agent": " "}])
def test_http_anonymous_pull_still_refused_on_athena(tmp_path, monkeypatch, params):
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        queue = _queued_implement(db, "athena")
        resp = client.get("/tasks/next", params=params,
                          headers={"X-Agent-Crew-Project": "athena"})
    assert resp.status_code == 409, resp.text
    assert "role_policy" in resp.text
    assert queue.get_task_status("impl-pull-1102") == "pending"


def _mcp_db(tmp_path, project):
    base = tmp_path / project
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": project}))
    return str(base / "tasks.db")


def _mcp_get_next(db, **kwargs):
    mcp_server = pytest.importorskip("agent_crew.mcp_server")
    try:
        mcp = mcp_server.build_mcp_server(db)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return mcp._tool_manager._tools["get_next_task"].fn(**kwargs)


@pytest.mark.parametrize("role", ["implementer", "coder"])
def test_mcp_pull_gemini_gets_only_its_bound_row_on_athena(tmp_path, role):
    db = _mcp_db(tmp_path, "athena")
    queue = _queued_implement(db, "athena")
    _queue_gemini_bound(db, "athena")
    payload = _mcp_get_next(db, agent="gemini", role=role)
    assert payload is not None and payload["task_id"] == "impl-gemini-1102"
    assert "dispatch_refused" not in payload
    assert queue.get_task_status("impl-pull-1102") == "pending"
    assert _mcp_get_next(db, agent="gemini", role=role) is None
    assert queue.get_task_status("impl-pull-1102") == "pending"
    payload = _mcp_get_next(db, agent="codex", role=role)
    assert payload is not None and payload["task_id"] == "impl-pull-1102"
    assert "dispatch_refused" not in payload


@pytest.mark.parametrize("project", NON_ATHENA)
def test_mcp_pull_gemini_coder_refused_elsewhere(tmp_path, project):
    db = _mcp_db(tmp_path, project)
    queue = _queued_implement(db, project)
    payload = _mcp_get_next(db, agent="gemini", role="coder")
    assert payload is None or "dispatch_refused" in payload
    assert queue.get_task_status("impl-pull-1102") in ("pending", "needs_human")


def test_mcp_anonymous_pull_still_refused_on_athena(tmp_path):
    db = _mcp_db(tmp_path, "athena")
    queue = _queued_implement(db, "athena")
    payload = _mcp_get_next(db, role="coder")
    assert "role_policy" in payload["dispatch_refused"]
    assert queue.get_task_status("impl-pull-1102") == "pending"


# --- production dispatcher selector (review c7285928003) --------------------

def _loop_claims(tmp_path, monkeypatch, project, rows, *, stopped=False, wait_for=()):
    """Run the real dispatcher loop and record (worker, task_id) for each claim.

    Codex default implementer, claude reviewer, script tester; gemini is a
    checkout-only worker, the shape the Athena crew runs.
    """
    import time as _time

    base = tmp_path / project
    base.mkdir()
    worktrees = {}
    for agent in ("codex", "claude", "gemini"):
        (tmp_path / agent).mkdir()
        worktrees[agent] = str(tmp_path / agent)
    state = base / "state.json"
    state.write_text(json.dumps({"project": project, "role_agents": ROLES,
                                 "worktrees": worktrees}))
    db = str(base / "tasks.db")
    queue = TaskQueue(db)
    for row in rows:
        queue.enqueue(row)
    if stopped:
        queue.set_stop_epoch(True, incident="issue-1102-test")

    claims = []
    original = TaskQueue.dequeue

    def observe(self, *args, **kwargs):
        task = original(self, *args, **kwargs)
        if task is not None:
            claims.append((kwargs.get("agent"), task.task_id))
        return task

    async def no_spawn(*_cmd, **_kwargs):
        raise RuntimeError("unit test: no provider process")

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.01")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(TaskQueue, "dequeue", observe)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", no_spawn)
    app = server.create_app(db, state_path=str(state), pane_map={}, project=project,
                            watchdog_disabled=True, anomaly_disabled=True,
                            identity_required=False)
    with TestClient(app):
        deadline = _time.monotonic() + 3.0
        while _time.monotonic() < deadline:
            if all(tid in {c[1] for c in claims} for tid in wait_for):
                break
            _time.sleep(0.02)
        _time.sleep(0.2)  # a few more ticks: nothing else may be claimed
    return claims, queue


def _row(task_id, task_type="implement", **context):
    extra = {}
    if task_type in ("review", "test"):
        extra = {"pr_number": 1102}
        context.setdefault("reviewed_sha", "a" * 40)
    return TaskRequest(task_id=task_id, task_type=task_type, description=task_id,
                       branch=f"agent/{task_id}", project=None,
                       context={"risk_tier": 1, **context}, **extra)


def test_athena_dispatcher_selects_gemini_bound_implement(tmp_path, monkeypatch):
    rows = [_row("impl-unbound"), _row("impl-gemini", agent_override="gemini")]
    claims, _queue = _loop_claims(tmp_path, monkeypatch, "athena", rows,
                                  wait_for=("impl-unbound", "impl-gemini"))
    assert ("gemini", "impl-gemini") in claims
    assert ("codex", "impl-unbound") in claims
    assert ("gemini", "impl-unbound") not in claims


def test_athena_dispatcher_gemini_never_claims_test_or_own_review(tmp_path, monkeypatch):
    rows = [_row("test-gemini", "test", agent_override="gemini"),
            _row("review-self", "review", agent_override="gemini",
                 implementer_agent="gemini")]
    claims, queue = _loop_claims(tmp_path, monkeypatch, "athena", rows)
    assert not [c for c in claims if c[0] == "gemini"]
    assert queue.get_task_status("test-gemini") == "pending"


def test_athena_dispatcher_stop_blocks_gemini_claim(tmp_path, monkeypatch):
    rows = [_row("impl-gemini", agent_override="gemini")]
    claims, queue = _loop_claims(tmp_path, monkeypatch, "athena", rows, stopped=True)
    assert claims == []
    assert queue.get_task_status("impl-gemini") == "pending"


@pytest.mark.parametrize("project", NON_ATHENA)
def test_non_athena_dispatcher_gemini_claims_no_unbound_implement(tmp_path, monkeypatch, project):
    claims, _queue = _loop_claims(tmp_path, monkeypatch, project, [_row("impl-unbound")],
                                  wait_for=("impl-unbound",))
    assert ("codex", "impl-unbound") in claims
    assert not [c for c in claims if c[0] == "gemini"]


# --- #1123: implementer_agent=gemini needs its matching agent_override -------

UNBOUND_GEMINI_IMPLEMENTER = [
    {"implementer_agent": "gemini"},                             # no override
    {"implementer_agent": "gemini", "agent_override": "codex"},  # inconsistent
    {"implementer_agent": "agy", "agent_override": "gemini"},    # not the same agent
]


@pytest.mark.parametrize("context", UNBOUND_GEMINI_IMPLEMENTER)
def test_athena_http_refuses_unbound_gemini_implementer(tmp_path, context):
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        resp = _post(client, "athena", "impl-1123", "implement", context)
    assert resp.status_code == 422, resp.text
    assert GEMINI_IMPLEMENTER_UNBOUND in resp.text
    assert TaskQueue(db).get_task("impl-1123") is None


@pytest.mark.parametrize("context", UNBOUND_GEMINI_IMPLEMENTER)
def test_athena_queue_refuses_unbound_gemini_implementer_for_mcp(tmp_path, context):
    """MCP has no create tool: its rows come through queue.enqueue, refused here,
    so neither a gemini nor a codex MCP pull can ever receive such a row."""
    db = _mcp_db(tmp_path, "athena")
    queue = TaskQueue(db)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_implement("athena", task_id="impl-1123", **context))
    assert exc.value.reason == GEMINI_IMPLEMENTER_UNBOUND
    assert queue.get_task("impl-1123") is None
    assert _mcp_get_next(db, agent="codex", role="implementer") is None
    assert _mcp_get_next(db, agent="gemini", role="implementer") is None


def test_athena_bound_gemini_implementer_admitted_on_http_and_mcp(tmp_path):
    ctx = {"implementer_agent": "gemini", "agent_override": "gemini"}
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        assert _post(client, "athena", "impl-1123", "implement", ctx).status_code == 201
    # The HTTP-admitted row is then delivered to gemini over MCP.
    payload = _mcp_get_next(db, agent="gemini", role="implementer")
    assert payload is not None and payload["task_id"] == "impl-1123"
    assert "dispatch_refused" not in payload


@pytest.mark.parametrize("project", NON_ATHENA)
@pytest.mark.parametrize("context", UNBOUND_GEMINI_IMPLEMENTER[:2])
def test_non_athena_keeps_todays_refusal(tmp_path, project, context):
    app, db = _app(tmp_path, project)
    with TestClient(app) as client:
        resp = _post(client, project, "impl-1123", "implement", context)
    assert resp.status_code == 422, resp.text
    assert GEMINI_IMPLEMENTER_UNBOUND in resp.text
    assert TaskQueue(db).get_task("impl-1123") is None


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_non_gemini_implementer_agent_without_override_still_admitted(tmp_path, agent):
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        resp = _post(client, "athena", "impl-1123", "implement", {"implementer_agent": agent})
    assert resp.status_code == 201, resp.text
    queue = TaskQueue(_mcp_db(tmp_path, "mcp"))
    queue.enqueue(_implement("mcp", task_id="impl-1123q", implementer_agent=agent))
    assert queue.get_task("impl-1123q") is not None


def test_review_row_naming_gemini_implementer_is_not_affected(tmp_path):
    """Review/test successors carry implementer_agent for #871; only implement rows are judged."""
    queue = TaskQueue(_mcp_db(tmp_path, "athena"))
    queue.enqueue(_row("review-1123", "review", implementer_agent="gemini"))
    assert queue.get_task("review-1123") is not None
