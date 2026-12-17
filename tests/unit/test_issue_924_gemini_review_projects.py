"""#1281 (owner 19578, Refs #924): gemini-family may review on every live crew.

The widening is for the review role only (alongside #1171 for implement),
judged against the server's / queue's own project and the stored task's own
task_type. Tester, discuss, panels, fallback chains and role configs keep the
#924b Athena-only refusal; review independence (#871) is unchanged.
"""

import ast
import asyncio
import json
from pathlib import Path
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import discussion, fallback, role_mapping, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import INDEPENDENT_REVIEW_UNAVAILABLE, TaskQueue
from agent_crew.role_mapping import (
    GEMINI_ALLOWED_PROJECTS,
    GEMINI_ATHENA_ONLY,
    GEMINI_IMPLEMENT_PROJECTS,
    GEMINI_REVIEW_PROJECTS,
    RoleResolutionError,
    effective_role_mapping,
    gemini_allowed_for_project,
    gemini_athena_only_refusal,
    role_policy_refusal,
)

pytestmark = pytest.mark.gemini_policy

EXPECTED_REVIEW_PROJECTS = frozenset({
    "agent_council",
    "agent_crew",
    "ai-general-research",
    "alfred",
    "alpha_engine",
    "apify-forge",
    "athena",
    "btc-quant-engine",
    "claude_autonomous_trader",
    "context-forge-core",
    "digital-seller",
    "estate-intel",
    "halla",
    "quota-core",
    "quota-ops",
    "smart-money-alpha",
})
ALLOWED_REVIEW = sorted(EXPECTED_REVIEW_PROJECTS)
WIDENED_NON_ATHENA = [p for p in ALLOWED_REVIEW if p != "athena"]
OUTSIDE = ["unlisted_crew", "demo"]
ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}
SHA = "a" * 40


def _queue(tmp_path, project):
    base = tmp_path / project
    base.mkdir(parents=True, exist_ok=True)
    (base / "state.json").write_text(json.dumps({"project": project}))
    return TaskQueue(str(base / "tasks.db"))


def _task(task_id, task_type, *, pr_number=1281, **context):
    extra = {}
    if task_type in {"review", "test"}:
        extra["pr_number"] = pr_number
        context.setdefault("reviewed_sha", SHA)
    return TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description=task_id,
        branch="agent/1281",
        context={"risk_tier": 1, **context},
        **extra,
    )


def _app(tmp_path, project, *, roles=ROLES, worktree_agents=("claude", "codex", "gemini"),
         worktree_map=None):
    base = tmp_path / project
    base.mkdir(parents=True, exist_ok=True)
    worktrees = {}
    for agent in worktree_agents:
        wt = base / f"wt_{agent}"
        wt.mkdir(exist_ok=True)
        worktrees[agent] = str(wt)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project,
        "role_agents": roles,
        "worktrees": worktrees,
    }))
    app = server.create_app(
        db_path=str(base / "tasks.db"),
        state_path=str(state),
        pane_map={},
        worktree_map=worktree_map,
        project=project,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    return app, str(base / "tasks.db")


def _post(client, project, task_id, task_type, context):
    payload = {
        "task_id": task_id,
        "task_type": task_type,
        "description": "d",
        "branch": "agent/1281",
        "project": project,
        "context": {"risk_tier": 1, **context},
    }
    if task_type in {"review", "test"}:
        payload["pr_number"] = 1281
        payload["context"]["reviewed_sha"] = SHA
    return client.post("/tasks", headers={"X-Agent-Crew-Project": project}, json=payload)


# --- 1. Module-constant allowlists & no env widening -------------------------

def test_allowlists_are_pinned_module_constants():
    assert GEMINI_ALLOWED_PROJECTS == frozenset({"athena"})
    assert GEMINI_IMPLEMENT_PROJECTS == frozenset({"*"})
    assert GEMINI_REVIEW_PROJECTS == EXPECTED_REVIEW_PROJECTS
    assert {"alpha_engine", "quota-ops"}.issubset(GEMINI_REVIEW_PROJECTS)

    source = Path(role_mapping.__file__).read_text(encoding="utf-8")
    assert "19578" in source and "12-17 10:18Z" in source and "12-19 09:37Z" in source
    tree = ast.parse(source)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                name = getattr(target, "id", None)
                if name in {"GEMINI_ALLOWED_PROJECTS", "GEMINI_IMPLEMENT_PROJECTS",
                            "GEMINI_REVIEW_PROJECTS"}:
                    found[name] = eval(
                        compile(ast.Expression(node.value), f"<{name}>", "eval"),
                        {"frozenset": frozenset},
                    )
    assert found["GEMINI_ALLOWED_PROJECTS"] == frozenset({"athena"})
    assert found["GEMINI_IMPLEMENT_PROJECTS"] == frozenset({"*"})
    assert found["GEMINI_REVIEW_PROJECTS"] == EXPECTED_REVIEW_PROJECTS
    func = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "gemini_allowed_for_project")
    body = ast.get_source_segment(source, func) or ""
    assert "environ" not in body and "getenv" not in body


def test_env_does_not_widen_gemini_review_projects(monkeypatch):
    for var in (
        "AGENT_CREW_GEMINI_PROJECTS",
        "AGENT_CREW_GEMINI_REVIEW_PROJECTS",
        "AGENT_CREW_GEMINI_IMPLEMENT_PROJECTS",
        "GEMINI_REVIEW_PROJECTS",
    ):
        monkeypatch.setenv(var, ",".join(OUTSIDE))
    for project in OUTSIDE:
        assert not gemini_allowed_for_project(project, task_type="review")
        detail = gemini_athena_only_refusal(project, "gemini", task_type="review")
        assert detail is not None
        assert str(sorted(GEMINI_REVIEW_PROJECTS)) in detail
    assert not gemini_allowed_for_project("agent_crew", task_type="test")
    assert gemini_athena_only_refusal("agent_crew", "gemini", task_type="test")
    assert not gemini_allowed_for_project("alpha_engine", task_type="test")
    assert gemini_athena_only_refusal("alpha_engine", "gemini", task_type="test")


# --- 2. Role x project allowlist boundary ------------------------------------

@pytest.mark.parametrize("project", ALLOWED_REVIEW)
@pytest.mark.parametrize("name", ["gemini", "agy", " Gemini-2.5-pro "])
def test_gemini_allowed_for_review_on_three_projects(tmp_path, project, name):
    assert gemini_allowed_for_project(project, task_type="review")
    assert gemini_allowed_for_project(f" {project.upper()} ", task_type="review")
    assert gemini_athena_only_refusal(project, name, task_type="review") is None
    queue = _queue(tmp_path, project)
    queue.enqueue(_task("rev-1281", "review", agent_override=name.strip(),
                        implementer_agent="claude"))
    assert queue.get_task("rev-1281") is not None


@pytest.mark.parametrize("project", ALLOWED_REVIEW)
def test_http_admits_gemini_review_on_three_projects(tmp_path, project):
    app, db = _app(tmp_path, project)
    with TestClient(app) as client:
        resp = _post(client, project, "rev-1281", "review",
                     {"agent_override": "gemini", "implementer_agent": "claude"})
    assert resp.status_code == 201, resp.text
    assert TaskQueue(db).get_task("rev-1281") is not None


@pytest.mark.parametrize("project", [*OUTSIDE, "alpha", "", None, "agent_crew-dev"])
def test_gemini_refused_for_review_outside_three_projects_naming_allowlist(project):
    assert not gemini_allowed_for_project(project, task_type="review")
    detail = gemini_athena_only_refusal(project, "gemini", task_type="review")
    assert detail is not None
    assert "review on" in detail
    assert str(sorted(GEMINI_REVIEW_PROJECTS)) in detail
    assert f"this server is {str(project or '')!r}" in detail


@pytest.mark.parametrize("project", OUTSIDE)
@pytest.mark.parametrize("name", ["gemini", "agy"])
def test_queue_and_http_refuse_gemini_review_outside_three_projects(tmp_path, project, name):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("rev-1281", "review", agent_override=name,
                            implementer_agent="claude"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    assert str(sorted(GEMINI_REVIEW_PROJECTS)) in str(exc.value)
    assert queue.get_task("rev-1281") is None
    assert queue.dequeue(agent=name, role="reviewer") is None
    assert queue.dequeue(agent=name, override_task_type="review") is None

    app, db = _app(tmp_path / "http", project,
                   worktree_agents=("claude", "codex", "gemini", name))
    with TestClient(app) as client:
        resp = _post(client, project, "rev-1281-http", "review",
                     {"agent_override": name, "implementer_agent": "claude"})
    assert resp.status_code >= 400, resp.text
    assert GEMINI_ATHENA_ONLY in resp.text
    assert str(sorted(GEMINI_REVIEW_PROJECTS)) in resp.text
    assert TaskQueue(db).get_task("rev-1281-http") is None


@pytest.mark.parametrize("project", WIDENED_NON_ATHENA)
@pytest.mark.parametrize("task_type", ["test", "discuss", None, "fix", "unknown"])
def test_tester_and_other_roles_still_refused_on_agent_crew_and_alfred(project, task_type):
    assert not gemini_allowed_for_project(project, task_type=task_type)
    detail = gemini_athena_only_refusal(project, "gemini", task_type=task_type)
    assert detail is not None
    assert str(sorted(GEMINI_ALLOWED_PROJECTS)) in detail
    assert role_policy_refusal("tester", "gemini", project)


@pytest.mark.parametrize("project", WIDENED_NON_ATHENA)
@pytest.mark.parametrize("task_type", ["test", "discuss"])
def test_queue_and_role_configs_keep_other_roles_refused(tmp_path, project, task_type):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("t-1281", task_type, agent_override="gemini"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    assert queue.get_task("t-1281") is None

    with pytest.raises(RoleResolutionError) as exc_role:
        effective_role_mapping({"role_agents": {**ROLES, "reviewer": "gemini"}},
                               project=project)
    assert exc_role.value.reason == GEMINI_ATHENA_ONLY

    with pytest.raises(RoleResolutionError) as exc_fb:
        fallback.next_agent("review", "claude", [], {"review": ["claude", "gemini"]},
                            project=project)
    assert exc_fb.value.reason == GEMINI_ATHENA_ONLY

    with pytest.raises(RoleResolutionError) as exc_panel:
        discussion.enqueue_panel_tasks(queue, ["claude", "gemini"], "topic", {"risk_tier": 1})
    assert exc_panel.value.reason == GEMINI_ATHENA_ONLY


def test_implement_still_follows_gemini_implement_projects(monkeypatch):
    # #1171/#1254/#1264: GEMINI_IMPLEMENT_PROJECTS is frozenset({"*"}) on main
    # (every named crew may implement; unnamed projects stay refused).
    for project in ("athena", "agent_crew", "alfred", "alpha_engine", "quota-ops"):
        assert gemini_allowed_for_project(project, task_type="implement")
        assert role_policy_refusal("implementer", "gemini", project) is None
        assert role_policy_refusal("tester", "gemini", project)
    for unnamed in ("", "   ", None):
        assert not gemini_allowed_for_project(unnamed, task_type="implement")
        assert role_policy_refusal("implementer", "gemini", unnamed)
        detail = gemini_athena_only_refusal(unnamed, "gemini", task_type="implement")
        assert detail and "need a named project to implement" in detail

    # GEMINI_REVIEW_PROJECTS never grants implement or tester rights outside
    # GEMINI_IMPLEMENT_PROJECTS: narrowing GEMINI_IMPLEMENT_PROJECTS immediately
    # refuses implement on alpha_engine even though alpha_engine is in
    # GEMINI_REVIEW_PROJECTS.
    monkeypatch.setattr(role_mapping, "GEMINI_IMPLEMENT_PROJECTS", frozenset({"athena"}))
    assert not gemini_allowed_for_project("alpha_engine", task_type="implement")
    assert role_policy_refusal("implementer", "gemini", "alpha_engine")
    assert gemini_athena_only_refusal("alpha_engine", "gemini", task_type="implement")
    assert role_policy_refusal("tester", "gemini", "alpha_engine")
    assert gemini_allowed_for_project("alpha_engine", task_type="review")


@pytest.mark.parametrize("project", WIDENED_NON_ATHENA)
@pytest.mark.parametrize("key, value", [
    ("fallback_chain", ["gemini"]),
    ("panel", ["gemini"]),
    ("role_agents", {"reviewer": "gemini"}),
])
def test_review_context_cannot_smuggle_other_gemini_runs(tmp_path, project, key, value):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("rev-smuggle", "review", agent_override="gemini",
                            implementer_agent="claude", **{key: value}))
    assert exc.value.reason == GEMINI_ATHENA_ONLY


def test_context_spoofing_does_not_widen_review_or_test(tmp_path):
    outside_q = _queue(tmp_path, "unlisted_crew")
    with pytest.raises(RoleResolutionError) as exc:
        outside_q.enqueue(_task("rev-spoof", "review", agent_override="gemini",
                                project="agent_crew"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY

    crew_q = _queue(tmp_path, "agent_crew")
    with pytest.raises(RoleResolutionError) as exc2:
        crew_q.enqueue(TaskRequest(
            task_id="test-spoof", task_type="test", description="t", branch="agent/1281",
            pr_number=1281,
            context={"risk_tier": 1, "agent_override": "gemini",
                     "task_type": "review", "project": "athena",
                     "reviewed_sha": SHA},
        ))
    assert exc2.value.reason == GEMINI_ATHENA_ONLY


def test_gemini_on_agent_crew_claims_only_bound_reviews_not_unbound_or_test(tmp_path):
    queue = _queue(tmp_path, "agent_crew")
    queue.enqueue(_task("rev-unbound", "review", implementer_agent="codex"))
    queue.enqueue(_task("test-row", "test"))
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute(
            "UPDATE tasks SET context = json_set(context, '$.agent_override', 'gemini')"
            " WHERE task_id = 'test-row'"
        )
    assert queue.dequeue(agent="gemini") is None
    assert queue.dequeue(agent="gemini", role="reviewer") is None
    assert queue.dequeue(agent="gemini", override_task_type="review") is None
    assert queue.dequeue(agent="gemini", override_task_type="test") is None
    assert queue.dequeue(agent="gemini", role="tester") is None
    assert queue.get_task_status("rev-unbound") == "pending"
    assert queue.get_task_status("test-row") == "pending"

    queue.enqueue(_task("rev-bound", "review", pr_number=1282,
                        implementer_agent="claude", agent_override="gemini"))
    claimed = queue.dequeue(agent="gemini", override_task_type="review")
    assert claimed is not None and claimed.task_id == "rev-bound"


# --- 3. Independent review binding & end-to-end dispatch on agent_crew -------

@pytest.mark.parametrize("project", ALLOWED_REVIEW)
def test_claude_head_with_gemini_override_binds_on_every_listed_project(
    tmp_path, monkeypatch, project
):
    """#1281 (owner 19578): Gemini review of a Claude head binds to gemini on
    every listed live crew project (including alpha_engine and quota-ops)."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    app, db = _app(tmp_path, project, roles=ROLES,
                   worktree_agents=("claude", "codex", "gemini"))
    queue = TaskQueue(db)
    task_id = f"rev-1281-{project}"
    queue.enqueue(_task(task_id, "review", implementer_agent="claude",
                        agent_override="gemini"))
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
    assert outcome == {"bound": [task_id], "blocked": []}
    ctx = queue.get_task_context(task_id)
    assert ctx["agent_override"] == "gemini"
    assert ctx["independent_review_binding"]["provider"] == "gemini"
    assert ctx["independent_review_binding"]["replaced"] is None


def test_agent_crew_claude_head_with_gemini_override_binds_to_gemini_not_codex(
    tmp_path, monkeypatch
):
    """8105 shape: implementer=codex, reviewer=claude, tester=script; codex and
    gemini both have worktrees. An explicit agent_override=gemini on a Claude
    head must bind to gemini (not codex)."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    app, db = _app(tmp_path, "agent_crew", roles=ROLES,
                   worktree_agents=("claude", "codex", "gemini"))
    queue = TaskQueue(db)
    queue.enqueue(_task("rev-1281-bind", "review", implementer_agent="claude",
                        agent_override="gemini"))
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
    assert outcome == {"bound": ["rev-1281-bind"], "blocked": []}
    ctx = queue.get_task_context("rev-1281-bind")
    assert ctx["agent_override"] == "gemini"
    assert ctx["independent_review_binding"]["provider"] == "gemini"
    assert ctx["independent_review_binding"]["replaced"] is None


def test_agent_crew_claude_head_with_gemini_override_binds_via_worktree_map(
    tmp_path, monkeypatch
):
    """Gemini is dispatchable on GEMINI_REVIEW_PROJECTS when its worktree is
    resolvable via worktree_map even without state.json worktrees."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    wt_claude = tmp_path / "wt_claude"
    wt_codex = tmp_path / "wt_codex"
    wt_gemini = tmp_path / "wt_gemini"
    for wt in (wt_claude, wt_codex, wt_gemini):
        wt.mkdir()
    app, db = _app(
        tmp_path, "agent_crew", roles=ROLES, worktree_agents=(),
        worktree_map={
            "implementer": str(wt_codex),
            "reviewer": str(wt_claude),
            "gemini": str(wt_gemini),
        },
    )
    queue = TaskQueue(db)
    queue.enqueue(_task("rev-1281-wtmap", "review", implementer_agent="claude",
                        agent_override="gemini"))
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
        task = queue.get_task("rev-1281-wtmap")
        agent, wt = app.state.resolve_dispatch_target(task, "reviewer")
    assert outcome == {"bound": ["rev-1281-wtmap"], "blocked": []}
    assert queue.get_task_context("rev-1281-wtmap")["agent_override"] == "gemini"
    assert agent == "gemini" and wt == str(wt_gemini)


def test_agent_crew_claude_head_with_gemini_override_blocks_without_worktree(
    tmp_path, monkeypatch
):
    """When gemini has no worktree (and no other non-claude reviewer is
    dispatchable), bind_independent_reviews blocks once with
    INDEPENDENT_REVIEW_UNAVAILABLE."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    roles = {"implementer": "claude", "reviewer": "claude", "tester": "script"}
    app, db = _app(tmp_path, "agent_crew", roles=roles, worktree_agents=("claude",))
    queue = TaskQueue(db)
    queue.enqueue(_task("rev-1281-nowt", "review", implementer_agent="claude",
                        agent_override="gemini"))
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
    assert outcome == {"bound": [], "blocked": ["rev-1281-nowt"]}
    assert queue.get_task_status("rev-1281-nowt") == "blocked"
    result = queue.get_result("rev-1281-nowt")
    assert result is not None
    assert result.error_info["reason"] == INDEPENDENT_REVIEW_UNAVAILABLE


def test_outside_project_never_treats_gemini_as_independent_review_provider(
    tmp_path, monkeypatch
):
    """Even when state.json has a gemini worktree on an unlisted project,
    gemini is NOT dispatchable for review outside GEMINI_REVIEW_PROJECTS."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    roles = {"implementer": "claude", "reviewer": "claude", "tester": "script"}
    app, db = _app(tmp_path, "unlisted_crew", roles=roles,
                   worktree_agents=("claude", "gemini"))
    queue = TaskQueue(db)
    queue.enqueue(_task("rev-unlisted-claude", "review", implementer_agent="claude"))
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
    assert outcome == {"bound": [], "blocked": ["rev-unlisted-claude"]}
    assert queue.get_task_status("rev-unlisted-claude") == "blocked"
    assert queue.get_result("rev-unlisted-claude").error_info["reason"] == INDEPENDENT_REVIEW_UNAVAILABLE


def test_agent_crew_gemini_review_dispatches_end_to_end_to_gemini(tmp_path, monkeypatch):
    """End-to-end: on agent_crew with 8105 role map (implementer=codex,
    reviewer=claude, tester=script) and codex+claude+gemini worktrees, a
    pending review of a Claude head with agent_override=gemini binds to gemini,
    is claimed by gemini (never codex or claude), and passes both policy gates."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")

    claims = []
    real_dequeue = TaskQueue.dequeue

    def observe_dequeue(self, *args, **kwargs):
        task = real_dequeue(self, *args, **kwargs)
        if task is not None:
            claims.append((kwargs.get("agent"), task.task_id))
        return task

    dispatched = []
    real_dispatch = None

    async def fake_exec(*_cmd, **_kwargs):
        raise RuntimeError("unit test: stop at subprocess spawn")

    monkeypatch.setattr(TaskQueue, "dequeue", observe_dequeue)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)

    app, db = _app(tmp_path, "agent_crew", roles=ROLES,
                   worktree_agents=("claude", "codex", "gemini"))
    real_dispatch = app.state.dispatch_task

    async def observe_dispatch(task, role, dispatch_agent=None, dispatch_worktree=None):
        agent, wt = app.state.resolve_dispatch_target(task, role)
        dispatched.append((agent, wt, task.task_id))
        return await real_dispatch(task, role, dispatch_agent=dispatch_agent,
                                   dispatch_worktree=dispatch_worktree)

    app.state.dispatch_task = observe_dispatch

    queue = TaskQueue(db)
    queue.enqueue(_task("rev-1281-e2e", "review", implementer_agent="claude",
                        agent_override="gemini"))
    with TestClient(app):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not dispatched:
            time.sleep(0.02)
        assert dispatched, "review task was not dispatched"
        # Wait briefly for dispatch_task to pass policy gates and finish.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and queue.get_result("rev-1281-e2e") is None:
            time.sleep(0.02)

    assert claims == [("gemini", "rev-1281-e2e")]
    assert dispatched[0][0] == "gemini"
    assert dispatched[0][1] and "wt_gemini" in dispatched[0][1]
    ctx = queue.get_task_context("rev-1281-e2e")
    assert ctx["agent_override"] == "gemini"
    assert ctx["independent_review_binding"]["provider"] == "gemini"
    result_text = json.dumps(vars(queue.get_result("rev-1281-e2e") or object()), default=str)
    assert "gemini_athena_only" not in result_text
    assert "role_policy" not in result_text


# --- 4. Independence (#871) unchanged ----------------------------------------

@pytest.mark.parametrize("implementer", ["gemini", "agy"])
def test_gemini_implemented_head_never_gets_gemini_reviewer(tmp_path, monkeypatch, implementer):
    """Same-family independence (#871) is untouched: a Gemini-implemented head
    never binds to, is claimed by, or dispatches to a Gemini reviewer."""
    monkeypatch.delenv("AGENT_CREW_CLOUD_ENABLED", raising=False)
    app, db = _app(tmp_path, "agent_crew", roles=ROLES,
                   worktree_agents=("claude", "codex", "gemini"))
    queue = TaskQueue(db)
    queue.enqueue(_task("rev-1281-self", "review", implementer_agent=implementer,
                        agent_override="gemini"))
    # 1. Gemini cannot claim its own family's review.
    assert queue.dequeue(agent="gemini", override_task_type="review") is None
    assert queue.dequeue(agent="gemini", role="reviewer") is None
    assert queue.dequeue(agent="agy", override_task_type="review") is None
    assert queue.get_task_status("rev-1281-self") == "pending"

    # 2. bind_independent_reviews rebinds it away from gemini (never keeps gemini).
    with TestClient(app):
        outcome = app.state.bind_independent_reviews()
    assert outcome == {"bound": ["rev-1281-self"], "blocked": []}
    ctx = queue.get_task_context("rev-1281-self")
    assert ctx["agent_override"] != "gemini"
    assert ctx["independent_review_binding"]["provider"] in {"codex", "claude"}

    # 3. Direct dispatch backstop also refuses same-family review.
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    spawned = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(cmd)
        raise AssertionError("self-review must never spawn")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app2, db2 = _app(tmp_path / "self_dispatch", "agent_crew", roles=ROLES,
                     worktree_agents=("claude", "codex", "gemini"))
    q2 = TaskQueue(db2)
    q2.enqueue(_task("rev-1281-self2", "review", implementer_agent=implementer))
    claimed = q2.dequeue(role="reviewer")
    assert claimed is not None
    with TestClient(app2):
        asyncio.run(app2.state.dispatch_task(claimed, "reviewer", dispatch_agent="gemini"))
    assert spawned == []
    res = q2.get_result("rev-1281-self2")
    assert res is not None and res.status == "needs_human"
    assert "reviewer_matches_implementer" in json.dumps(vars(res), default=str)
