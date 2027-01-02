"""#1171 (owner 19320): gemini-family may implement on every crew.

The widening is for the implement role only, judged against the server's /
queue's own project and the stored task's own task_type. Review, test, discuss,
panels, fallback chains and role configs keep the #924b Athena-only refusal.
"""

import asyncio
import json
import signal
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tests.conftest import gemini_pace_signal
from agent_crew import discussion, fallback, pool_signal, server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import (
    GEMINI_ALLOWED_PROJECTS, GEMINI_ATHENA_ONLY, GEMINI_IMPLEMENT_PROJECTS,
    RoleResolutionError, effective_role_mapping, gemini_athena_only_refusal,
    role_policy_refusal,
)

pytestmark = pytest.mark.gemini_policy

WIDENED = ["agent_crew", "alfred", "alpha_engine"]
OUTSIDE_REVIEW = ["alpha", "demo"]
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
    assert GEMINI_IMPLEMENT_PROJECTS == frozenset({"*"})


def test_env_does_not_widen(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_GEMINI_PROJECTS", "alpha")
    monkeypatch.setenv("AGENT_CREW_GEMINI_IMPLEMENT_PROJECTS", "alpha")
    monkeypatch.setenv("AGENT_CREW_GEMINI_REVIEW_PROJECTS", "alpha")
    assert gemini_athena_only_refusal("alpha", "gemini", task_type="review")
    # #1281 widens review on live crews; test stays Athena-only.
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


@pytest.mark.parametrize("project", OUTSIDE_REVIEW)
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


@pytest.mark.parametrize("project", OUTSIDE_REVIEW)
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


@pytest.mark.parametrize("project", OUTSIDE_REVIEW)
def test_context_task_type_does_not_widen_review(tmp_path, project):
    queue = _queue(tmp_path, project)
    with pytest.raises(RoleResolutionError) as exc:
        queue.enqueue(TaskRequest(
            task_id="review-1171", task_type="review", description="r", branch="agent/1171",
            context={"risk_tier": 1, "agent_override": "gemini",
                     "task_type": "implement", "project": "athena"}))
    assert exc.value.reason == GEMINI_ATHENA_ONLY


# --- 5. Athena unchanged ----------------------------------------------------------

@pytest.mark.parametrize("task_type", [None, "implement", "review", "test", "discuss"])
def test_athena_unchanged(task_type):
    assert gemini_athena_only_refusal("athena", "gemini", task_type=task_type) is None
    assert role_policy_refusal("implementer", "gemini", "athena") is None
    assert role_policy_refusal("tester", "gemini", "athena")


def _signal(path, fraction, **kwargs):
    path.write_text(json.dumps(gemini_pace_signal(fraction, **kwargs)))


@pytest.mark.parametrize("case", [
    "expired", "unknown", "old", "future", "mismatched_fetch", "wrong_model", "unpinned",
    "missing_generated", "missing_effective", "inconsistent_effective", "blocked", "resetless", "ambiguous",
    "missing_state", "missing_fetched_at", "missing_reset_at", "missing_model_ids",
])
def test_unverified_window_holds(tmp_path, monkeypatch, case):
    path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    data = gemini_pace_signal(.8)
    pools = data["pools"]
    group = pools["agy_buckets"]
    bucket = group["buckets"][0]
    now = datetime.now(timezone.utc)
    if case == "expired":
        bucket["reset_at"] = (now - timedelta(seconds=1)).isoformat()
    elif case == "unknown":
        bucket["state"] = "UNKNOWN"
    elif case in ("old", "future"):
        delta = timedelta(minutes=-31 if case == "old" else 6)
        bucket["fetched_at"] = group["fetched_at"] = (now + delta).isoformat()
    elif case == "mismatched_fetch":
        bucket["fetched_at"] = (now - timedelta(minutes=1)).isoformat()
    elif case == "unpinned":
        monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL")
    elif case == "wrong_model":
        # #1288: a single gemini-family bucket is agy's shared quota; an
        # unmatched pin stays fail-closed when 2+ gemini buckets exist.
        group["buckets"].append({
            **bucket,
            "model_ids": ["gemini-4-hydrogen-high"],
            "display_name": "Gemini 4 Hydrogen (High)",
            "display_names": ["Gemini 4 Hydrogen (High)"],
        })
        monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "Gemini 4 Argon (High)")
    elif case == "missing_generated":
        del data["generated_at"]
    elif case == "missing_effective":
        del pools["gemini"]
    elif case == "inconsistent_effective":
        pools["gemini"]["remaining_fraction"] = .99
    elif case == "blocked":
        pools["gemini"].update(state="EXHAUSTED", remaining_fraction=None)
    elif case == "resetless":
        pools["gemini"].update(state="UNKNOWN", reset_at=None, remaining_fraction=None,
                               reason="agy_api_quota_conflict_429_no_reset")
    elif case == "ambiguous":
        group["buckets"].append({**bucket, "remaining_fraction": .9})
    else:
        del bucket[case.removeprefix("missing_")]
    path.write_text(json.dumps(data))
    assert pool_signal.read_pool_signal(pool="gemini").get("code") == pool_signal.GEMINI_HOLD


@pytest.mark.parametrize("fraction, expected", [(.59, "hold"), (.60, "open")])
@pytest.mark.parametrize("pin", ["Gemini 4 Neon (High)", "gemini-4-neon-high"])
def test_exact_window_among_gemini_buckets(tmp_path, monkeypatch, fraction, expected, pin):
    path = tmp_path / "pace.json"
    (tmp_path / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", pin)
    data = gemini_pace_signal(fraction)
    buckets = data["pools"]["agy_buckets"]["buckets"]
    name = "Gemini 4 Argon (High)"
    buckets.insert(0, {**buckets[0], "model_ids": ["gemini-4-argon-high"],
                       "display_name": name, "display_names": [name], "remaining_fraction": .95})
    data["pools"]["gemini"]["remaining_fraction"] = .95
    path.write_text(json.dumps(data))
    assert pool_signal.read_pool_signal(state_dir=str(tmp_path), pool="gemini")["rule"] == expected


@pytest.mark.parametrize("case", ["low", "missing", "stale", "bad", "absent", "invalid", "error"])
@pytest.mark.parametrize("project", ["alpha_engine", "athena"])
def test_window_admission_and_resume(tmp_path, monkeypatch, project, case):
    path = tmp_path / "pace.json"
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(path))
    if case == "bad":
        path.write_text("{")
    elif case != "missing":
        low = 0.1 if project == "athena" else 0.5
        fraction = {"low": low, "invalid": True}.get(case, 0.8)
        _signal(path, fraction,
                age=7200 if case == "stale" else 0,
                state="ERROR" if case == "error" else "OK",
                family="claude" if case == "absent" else "gemini")
    app, db = _app(tmp_path, project)
    (tmp_path / project / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    with TestClient(app) as client:
        queue = TaskQueue(db)
        response = _post(client, project, "impl-window", "implement",
                         {"agent_override": "gemini", "project": "athena"})
        assert response.status_code == 201, response.text
        if project != "athena":
            assert queue.get_task_status("impl-window") == "waiting_pool"
            event = queue.get_exec_state("impl-window")["events"][-1]
            assert event["code"] == "gemini_window_share_hold"
            assert event["pool"] == "gemini"
            assert app.state.apply_pool_signal()["resumed"] == []
            _signal(path, 0.60)
            assert app.state.apply_pool_signal()["resumed"] == ["impl-window"]
        assert queue.dequeue(agent="gemini", role="implementer").task_id == "impl-window"


def test_window_rechecked_at_claim_and_spawn(tmp_path, monkeypatch):
    path = tmp_path / "pace.json"
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(path))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    _signal(path, 0.80)
    app, db = _app(tmp_path, "alpha_engine")
    (tmp_path / "alpha_engine" / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    with TestClient(app) as client:
        queue = TaskQueue(db)
        response = _post(client, "alpha_engine", "impl-window", "implement",
                         {"agent_override": "gemini"})
        assert response.status_code == 201, response.text
        assert queue.get_task_status("impl-window") == "pending"
        _signal(path, 0.50)
        assert queue.dequeue(agent="gemini", role="implementer") is None
        assert queue.get_task_status("impl-window") == "waiting_pool"
        _signal(path, 0.80)
        assert app.state.apply_pool_signal()["resumed"] == ["impl-window"]
        task = queue.dequeue(agent="gemini", role="implementer")
        path.unlink()
        asyncio.run(app.state.dispatch_task(task, "implementer", dispatch_agent="agy"))
        assert queue.get_task_status("impl-window") == "waiting_pool"
        assert queue.get_result("impl-window") is None


def test_aliased_fix_waits_for_gemini_even_when_other_pools_open(tmp_path, monkeypatch):
    path = tmp_path / "pace.json"
    monkeypatch.setenv("AGENT_CREW_POOL_SIGNAL_PATH", str(path))
    app, db = _app(tmp_path, "alpha_engine")
    (tmp_path / "alpha_engine" / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    with TestClient(app):
        queue = TaskQueue(db)
        _signal(path, 0.50)
        data = json.loads(path.read_text())
        data["balance"] = {"numbers": {"admissions_rule": "open"}}
        path.write_text(json.dumps(data))
        queue.enqueue(_task("fix-review-1171-r1", "implement", agent_override="agy",
                            fix_round=1, prev_task_id="review-1171"))
        assert queue.get_task_status("fix-review-1171-r1") == "waiting_pool"
        assert app.state.apply_pool_signal()["resumed"] == []
        _signal(path, 0.60)
        assert app.state.apply_pool_signal()["resumed"] == ["fix-review-1171-r1"]
        assert queue.dequeue(agent="agy", role="implementer").task_id == "fix-review-1171-r1"


def test_effective_block_prevents_spawn_until_quota_recovers(tmp_path, monkeypatch):
    path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec",
                        lambda *a, **kw: pytest.fail("blocked Gemini spawned"))
    _signal(path, .8)
    app, db = _app(tmp_path, "alpha_engine")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post(client, "alpha_engine", "blocked", "implement",
                     {"agent_override": "gemini"}).status_code == 201
        task = queue.dequeue(agent="gemini", role="implementer")
        data = gemini_pace_signal(.8, age=600)
        account = data["pools"]["gemini"]
        account.update(state="EXHAUSTED", remaining_fraction=None, source="quota/limit_state.json")
        path.write_text(json.dumps(data))
        asyncio.run(app.state.dispatch_task(task, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("blocked") == "waiting_pool"
        assert app.state.apply_pool_signal()["resumed"] == []
        # Quota preserves the same account's resetless 429 as UNKNOWN until
        # it has a causally later observation. A healthy catalogue alone cannot clear it.
        account.update(state="UNKNOWN", reset_at=None, reason="agy_api_quota_conflict_429_no_reset")
        path.write_text(json.dumps(data))
        assert app.state.apply_pool_signal()["resumed"] == []
        _signal(path, .6)
        assert app.state.apply_pool_signal()["resumed"] == ["blocked"]
        assert app.state.apply_pool_signal()["resumed"] == []


def test_athena_share_exemption_preserves_provider_cooldown(tmp_path, monkeypatch):
    path = tmp_path / "pace.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    _signal(path, .1)
    cooldown = tmp_path / "cooldown.json"
    cooldown.write_text(json.dumps({"gemini": datetime.now(timezone.utc).timestamp() + 600}))
    monkeypatch.setenv("AGENT_CREW_CEA_COOLDOWN_FILE", str(cooldown))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec",
                        lambda *a, **kw: pytest.fail("cooling Gemini spawned"))
    app, db = _app(tmp_path, "athena")
    with TestClient(app) as client:
        queue = TaskQueue(db)
        assert _post(client, "athena", "cooling", "implement",
                     {"agent_override": "gemini"}).status_code == 201
        task = queue.dequeue(agent="gemini", role="implementer")
        asyncio.run(app.state.dispatch_task(task, "implementer", dispatch_agent="gemini"))
        assert queue.get_task_status("cooling") == "pending"


class _DispatchKillFakeProc:
    def __init__(self, pid: int, *, hang: bool = False):
        self.pid = pid
        self.returncode = None if hang else 0
        self.killed = False
        self.waited = False
        self._hang = hang

    async def wait(self):
        self.waited = True
        if self._hang:
            await asyncio.sleep(30)
        if self.returncode is None:
            self.returncode = -9
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def _setup_kill_branch_dispatch(tmp_path, monkeypatch, agent: str, task_id: str):
    """Set up an alpha_engine server with an open Gemini pool signal and claim a task.

    For ``agent == "gemini"``, ``_dispatch_task`` executes the non-Athena Gemini
    share check before spawn (which previously shadowed ``import signal``).
    For ``agent == "codex"``, it takes the non-Gemini path.
    """
    path = tmp_path / "pace.json"
    _signal(path, 0.80)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **k: True)
    monkeypatch.setattr(server, "codex_session_for_cwd", lambda *a: "")
    monkeypatch.setattr(server, "codex_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "claude_context_exceeds_cap", lambda *a, **k: (False, {}))
    monkeypatch.setattr(server, "agy_conversation_size", lambda *a, **k: (0, None))

    base = tmp_path / "alpha_engine"
    base.mkdir()
    wt = tmp_path / "wt"
    wt.mkdir(exist_ok=True)
    (wt / ".git").mkdir(exist_ok=True)
    state = base / "state.json"
    state.write_text(json.dumps({
        "project": "alpha_engine", "role_agents": ROLES,
        "worktrees": {a: str(wt) for a in ("claude", "codex", "gemini")}}))
    db = str(base / "tasks.db")
    app = server.create_app(
        db_path=db, state_path=str(state), pane_map={},
        worktree_map={"implementer": str(wt), "reviewer": str(wt), "tester": str(wt)},
        project="alpha_engine", watchdog_disabled=True, anomaly_disabled=True,
        coordinator_notify_fn=lambda _: True,
    )
    queue = TaskQueue(db)
    ctx = {"risk_tier": 1, "agent_override": agent} if agent == "gemini" else {"risk_tier": 1}
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="implement", description="kill-branch-test",
        branch="agent/1171", project="alpha_engine", context=ctx,
    ))
    claimed = queue.dequeue(agent=agent, role="implementer")
    assert claimed is not None and claimed.task_id == task_id
    return app, queue, claimed


@pytest.mark.parametrize("agent", ["codex", "gemini"])
def test_dispatch_timeout_kills_process_group_without_signal_shadowing(
    tmp_path, monkeypatch, agent,
):
    """T3: timeout cleanup must SIGKILL the process group on non-Gemini and Gemini paths."""
    app, queue, claimed = _setup_kill_branch_dispatch(
        tmp_path, monkeypatch, agent, f"timeout-{agent}",
    )
    proc = _DispatchKillFakeProc(pid=42424, hang=True)
    killpg_calls: list[tuple[int, int]] = []
    session_kill_calls: list[tuple[int, int]] = []
    read_pools: list[str] = []
    real_read = pool_signal.read_pool_signal

    def spy_read(*args, **kwargs):
        read_pools.append(kwargs.get("pool") or (args[1] if len(args) > 1 else ""))
        return real_read(*args, **kwargs)

    async def fake_exec(*_cmd, **_kwargs):
        return proc

    monkeypatch.setattr(pool_signal, "read_pool_signal", spy_read)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server, "_dispatch_timeout_for_role", lambda _role, task_context=None: 0.05)
    monkeypatch.setattr(server.os, "killpg", lambda pid, sig: killpg_calls.append((pid, sig)))
    monkeypatch.setattr(
        server, "kill_session",
        lambda pid, sig: (session_kill_calls.append((pid, sig)), [pid + 1])[1],
    )

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=agent))

    if agent == "gemini":
        assert pool_signal.GEMINI_POOL in read_pools
    assert killpg_calls == [(42424, signal.SIGKILL)]
    assert session_kill_calls == [(42424, signal.SIGKILL)]
    assert proc.killed is True
    assert queue.get_task_status(claimed.task_id) == "timed_out"
    task_row = next(t for t in queue.list_tasks() if t.task_id == claimed.task_id)
    assert task_row.status == "timed_out"
    assert task_row.error_info["reason"] == "dispatcher_timeout"
    assert task_row.error_info["session_killed_pids"] == [42425]


@pytest.mark.parametrize("agent", ["codex", "gemini"])
def test_dispatch_attribution_bind_failure_kills_process_group_without_signal_shadowing(
    tmp_path, monkeypatch, agent,
):
    """T3: post-spawn bind failure cleanup must SIGKILL & reap on non-Gemini and Gemini paths."""
    app, queue, claimed = _setup_kill_branch_dispatch(
        tmp_path, monkeypatch, agent, f"bind-fail-{agent}",
    )
    proc = _DispatchKillFakeProc(pid=55552, hang=False)
    killpg_calls: list[tuple[int, int]] = []
    session_kill_calls: list[tuple[int, int]] = []
    read_pools: list[str] = []
    real_read = pool_signal.read_pool_signal

    def spy_read(*args, **kwargs):
        read_pools.append(kwargs.get("pool") or (args[1] if len(args) > 1 else ""))
        return real_read(*args, **kwargs)

    async def fake_exec(*_cmd, **_kwargs):
        return proc

    def always_locked_bind(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(pool_signal, "read_pool_signal", spy_read)
    monkeypatch.setattr(TaskQueue, "bind_dispatch_target", always_locked_bind)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server.os, "killpg", lambda pid, sig: killpg_calls.append((pid, sig)))
    monkeypatch.setattr(
        server, "kill_session",
        lambda pid, sig: (session_kill_calls.append((pid, sig)), [pid + 1])[1],
    )

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claimed, "implementer", dispatch_agent=agent))

    if agent == "gemini":
        assert pool_signal.GEMINI_POOL in read_pools
    assert killpg_calls == [(55552, signal.SIGKILL)]
    assert session_kill_calls == [(55552, signal.SIGKILL)]
    assert proc.killed is True
    assert proc.waited is True
    assert queue.get_task_status(claimed.task_id) == "failed"
    result = queue.get_result(claimed.task_id)
    assert result is not None
    assert result.error_info["reason"] == "dispatch_target_bind_locked"
    assert result.error_info["launch_state"] == "launched_unattributed"
    assert result.error_info["termination_status"] == "terminated_and_reaped"
