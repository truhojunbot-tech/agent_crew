"""#1171 (owner 18616): gemini-family may implement on agent_crew/alfred/athena.

The widening is for the implement role only, judged against the server's /
queue's own project and the stored task's own task_type. Review, test, discuss,
panels, fallback chains and role configs keep the #924b Athena-only refusal.
"""

import asyncio
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew import discussion, fallback, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import (
    GEMINI_ALLOWED_PROJECTS, GEMINI_ATHENA_ONLY, GEMINI_IMPLEMENT_PROJECTS,
    RoleResolutionError, effective_role_mapping, gemini_athena_only_refusal,
    role_policy_refusal,
)

pytestmark = pytest.mark.gemini_policy

WIDENED = ["agent_crew", "alfred"]
OUTSIDE = ["alpha", "quota-ops"]
ROLES = {"implementer": "codex", "reviewer": "claude", "tester": "script"}


def _queue(tmp_path, project):
    base = tmp_path / project
    base.mkdir()
    (base / "state.json").write_text(json.dumps({"project": project}))
    return TaskQueue(str(base / "tasks.db"))


def _task(task_id, task_type, **context):
    return TaskRequest(task_id=task_id, task_type=task_type, description=task_id,
                       branch="agent/1171", context={"risk_tier": 1, **context})


def _app(tmp_path, project):
    base = tmp_path / project
    base.mkdir()
    worktree = tmp_path / "wt"
    worktree.mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": project, "role_agents": ROLES,
        "worktrees": {a: str(worktree) for a in ("claude", "codex", "gemini")}}))
    app = server.create_app(db_path=str(base / "tasks.db"), state_path=str(state),
                            pane_map={}, project=project,
                            watchdog_disabled=True, anomaly_disabled=True)
    return app, str(base / "tasks.db")


def _post(client, project, task_id, task_type, context):
    payload = {"task_id": task_id, "task_type": task_type, "description": "d",
               "branch": "agent/1171", "project": project,
               "context": {"risk_tier": 1, **context}}
    if task_type in {"review", "test"}:
        payload["pr_number"] = 1171
        payload["context"]["reviewed_sha"] = "a" * 40
    return client.post("/tasks", headers={"X-Agent-Crew-Project": project}, json=payload)


# --- allowlists --------------------------------------------------------------

def test_allowlists_are_module_constants():
    assert GEMINI_ALLOWED_PROJECTS == frozenset({"athena"})
    assert GEMINI_IMPLEMENT_PROJECTS == frozenset({"athena", "agent_crew", "alfred"})


def test_env_does_not_widen(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_GEMINI_PROJECTS", "alpha")
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENT_PROJECTS", "alpha")
    assert gemini_athena_only_refusal("alpha", "gemini", task_type="implement")
    # #1281 widens review on agent_crew; test stays Athena-only.
    assert gemini_athena_only_refusal("agent_crew", "gemini", task_type="test")


# --- 1. implement on agent_crew / alfred is admitted --------------------------

@pytest.mark.parametrize("project", WIDENED)
@pytest.mark.parametrize("name", ["gemini", "agy"])
def test_gemini_implement_admitted(tmp_path, project, name):
    assert gemini_athena_only_refusal(project, name, task_type="implement") is None
    assert role_policy_refusal("implementer", name, project) is None
    queue = _queue(tmp_path, project)
    queue.enqueue(_task("impl-1171", "implement", agent_override=name,
                        implementer_agent=name, reviewer_agent="chatgpt"))
    assert queue.get_task("impl-1171") is not None


@pytest.mark.parametrize("project", WIDENED)
def test_http_admits_gemini_implement(tmp_path, project):
    app, db = _app(tmp_path, project)
    with TestClient(app) as client:
        resp = _post(client, project, "impl-1171", "implement",
                     {"agent_override": "gemini", "implementer_agent": "gemini"})
        roles = client.get("/policy/roles").json()["roles"]
    assert resp.status_code == 201, resp.text
    assert TaskQueue(db).get_task("impl-1171") is not None
    assert "gemini" in roles["implementer"]
    assert roles["tester"] == ["script"]


@pytest.mark.parametrize("project", WIDENED)
def test_dispatch_passes_both_gates_for_gemini_implement(tmp_path, monkeypatch, project):
    """Past the gemini and role-policy gates; the tmp worktree stops it later."""
    async def fake_exec(*_cmd, **_kwargs):
        raise RuntimeError("stop after spawn attempt")

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _app(tmp_path, project)
    with TestClient(app):
        queue = TaskQueue(db)
        queue.enqueue(TaskRequest(task_id="impl-1171", task_type="implement",
                                  description="impl", branch="agent/1171", project=project,
                                  context={"agent_override": "gemini"}))
        claimed = queue.dequeue(agent="gemini", role="implementer")
        assert claimed is not None and claimed.task_id == "impl-1171"
        try:
            asyncio.run(app.state.dispatch_task(claimed, "implementer",
                                                dispatch_agent="gemini"))
        except RuntimeError:
            pass
        text = json.dumps(vars(queue.get_result("impl-1171") or object()), default=str)
    assert "gemini_athena_only" not in text
    assert "role_policy" not in text


# --- 2. test / discuss on agent_crew / alfred stay refused (#1281 widens review)

@pytest.mark.parametrize("project", WIDENED)
@pytest.mark.parametrize("task_type", ["test", "discuss"])
def test_other_task_types_refused(tmp_path, project, task_type):
    assert gemini_athena_only_refusal(project, "gemini", task_type=task_type)
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("t-1171", task_type, agent_override="gemini"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    assert queue.get_task("t-1171") is None


@pytest.mark.parametrize("project", OUTSIDE)
def test_dispatch_refuses_gemini_review(tmp_path, monkeypatch, project):
    spawned = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(cmd)
        raise RuntimeError("stop")

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    app, db = _app(tmp_path, project)
    with TestClient(app):
        queue = TaskQueue(db)
        queue.enqueue(TaskRequest(task_id="review-1171", task_type="review",
                                  description="r", branch="agent/1171", project=project,
                                  pr_number=1171,
                                  context={"reviewed_sha": "a" * 40}))
        claimed = queue.dequeue(role="reviewer")
        assert claimed is not None
        asyncio.run(app.state.dispatch_task(claimed, "reviewer", dispatch_agent="gemini"))
        result = queue.get_result("review-1171")
    assert spawned == []
    assert result is not None and "gemini_athena_only" in json.dumps(vars(result), default=str)


@pytest.mark.parametrize("project", OUTSIDE)
def test_gemini_claimant_claims_no_review(tmp_path, project):
    queue = _queue(tmp_path, project)
    queue.enqueue(_task("review-1171", "review", agent_override="codex"))
    # A row bound to gemini that admission would have refused (legacy / direct write).
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET context = json_set(context, '$.agent_override', 'gemini')"
                     " WHERE task_id = 'review-1171'")
    assert queue.dequeue(agent="gemini") is None
    assert queue.dequeue(agent="gemini", role="reviewer") is None
    assert queue.dequeue(agent="gemini", role="implementer") is None
    assert queue.dequeue(agent="gemini", independent_review_only=True) is None
    assert queue.get_task_status("review-1171") == "pending"


@pytest.mark.parametrize("project", WIDENED)
def test_panels_fallback_and_role_config_stay_athena_only(tmp_path, project):
    with pytest.raises(RoleResolutionError) as exc:
        fallback.next_agent("implement", None, [], {"implement": ["gemini", "codex"]},
                            project=project)
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    with pytest.raises(RoleResolutionError) as exc:
        effective_role_mapping({"role_agents": {**ROLES, "implementer": "gemini"}},
                               project=project)
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        discussion.enqueue_panel_tasks(queue, ["claude", "gemini"], "topic", {})
    assert exc.value.reason == GEMINI_ATHENA_ONLY


@pytest.mark.parametrize("project", WIDENED)
@pytest.mark.parametrize("key, value", [
    ("fallback_chain", ["gemini"]),
    ("panel", ["gemini"]),
    ("role_agents", {"reviewer": "gemini"}),
])
def test_implement_context_cannot_smuggle_other_gemini_runs(tmp_path, project, key, value):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("impl-1171", "implement", **{key: value}))
    assert exc.value.reason == GEMINI_ATHENA_ONLY


# --- 3. implement elsewhere stays refused -------------------------------------

@pytest.mark.parametrize("project", OUTSIDE)
def test_implement_outside_allowlist_refused(tmp_path, project):
    assert gemini_athena_only_refusal(project, "gemini", task_type="implement")
    assert role_policy_refusal("implementer", "gemini", project)
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("impl-1171", "implement", agent_override="gemini"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY
    assert queue.dequeue(agent="gemini", role="implementer") is None


# --- 4. context cannot widen ----------------------------------------------------

@pytest.mark.parametrize("project", WIDENED)
def test_context_task_type_does_not_widen_test(tmp_path, project):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(TaskRequest(
            task_id="test-1171", task_type="test", description="t", branch="agent/1171",
            context={"risk_tier": 1, "agent_override": "gemini",
                     "task_type": "implement", "project": "athena"}))
    assert exc.value.reason == GEMINI_ATHENA_ONLY


@pytest.mark.parametrize("project", OUTSIDE)
def test_context_project_does_not_widen_implement(tmp_path, project):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(_task("impl-1171", "implement", agent_override="gemini",
                            project="agent_crew"))
    assert exc.value.reason == GEMINI_ATHENA_ONLY


# --- 5. Athena unchanged ----------------------------------------------------------

@pytest.mark.parametrize("task_type", [None, "implement", "review", "test", "discuss"])
def test_athena_unchanged(task_type):
    assert gemini_athena_only_refusal("athena", "gemini", task_type=task_type) is None
    assert role_policy_refusal("implementer", "gemini", "athena") is None
    assert role_policy_refusal("tester", "gemini", "athena")
