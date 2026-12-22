"""#1249: agy-claude provider alias on the existing agy runner."""

from __future__ import annotations

import asyncio
import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from agent_crew import cli, github, instructions, pool_signal, role_mapping, server
from agent_crew.failure_kind import classify_provider_record, provider_failure_from_log
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import (
    DEFAULT_ROLE_TO_AGENT,
    GEMINI_ALLOWED_PROJECTS,
    GEMINI_ATHENA_ONLY,
    KNOWN_ROLE_AGENTS,
    PANE_PROVIDERS,
    RoleResolutionError,
    effective_role_mapping,
    gemini_athena_only_refusal,
    is_gemini_family,
    provider_family,
    validate_explicit_role_agents,
)
from agent_crew.telemetry_response import response_log_telemetry


SHA = "c" * 40


# ── 1. Provider family, registry, and pane/worktree helpers ─────────────────


@pytest.mark.parametrize("agent,expected", [
    ("agy-claude", "claude"),
    (" AGY-CLAUDE ", "claude"),
    ("agy", "gemini"),
    ("agy-gemini", "gemini"),
    ("agy-gemini-3.8", "gemini"),
    ("agy_2", "gemini"),
    ("gemini", "gemini"),
    ("claude", "claude"),
    ("claude_cloud", "claude"),
    ("codex", "codex"),
])
def test_provider_family_for_agy_claude_and_siblings(agent, expected):
    assert provider_family(agent) == expected


def test_registry_and_pane_providers():
    assert "agy-claude" in KNOWN_ROLE_AGENTS
    assert PANE_PROVIDERS == ("claude", "codex", "gemini")
    assert DEFAULT_ROLE_TO_AGENT == {
        "implementer": "codex",
        "reviewer": "claude",
        "tester": "script",
    }
    assert role_mapping.is_agy_claude("agy-claude") is True
    assert role_mapping.is_agy_claude("agy") is False
    assert role_mapping.is_agy_runner("agy-claude") is True
    assert role_mapping.is_agy_runner("agy") is True
    assert role_mapping.is_agy_runner("gemini") is True
    assert role_mapping.is_agy_runner("claude") is False
    assert role_mapping.pane_provider("agy-claude") == "gemini"
    assert role_mapping.pane_provider("agy") == "gemini"
    assert role_mapping.pane_provider("claude") == "claude"
    assert instructions.AGENT_FILES["agy-claude"] == "GEMINI.md"
    assert "agy" in cli._HEALTHY_PANE_COMMANDS_LEGACY["agy-claude"]


def test_explicit_role_selection_accepts_agy_claude_without_widening_gemini_tester():
    for roles in (
        {"implementer": "codex", "reviewer": "agy-claude", "tester": "script"},
        {"implementer": "codex", "reviewer": "claude", "tester": "agy-claude"},
    ):
        assert validate_explicit_role_agents(roles) == roles

    # Gemini and regular Claude remain refused for tester.
    for refused in ("gemini", "agy", "claude"):
        with pytest.raises(ValueError):
            validate_explicit_role_agents(
                {"implementer": "codex", "reviewer": "codex", "tester": refused}
            )


def test_claude_7d_pool_signal_excludes_agy_claude():
    assert pool_signal.is_claude_round("implement", "agy-claude") is False
    assert pool_signal.round_pool("implement", "agy-claude") is None
    assert pool_signal.round_pool("review", "agy-claude") is None
    # Existing Claude pool gating stays intact.
    assert pool_signal.is_claude_round("implement", "claude") is True
    assert pool_signal.round_pool("implement", "claude") == "claude"
    assert pool_signal.round_pool("implement", "claude_cloud") == "claude"


# ── 2. Review independence (claude <-> agy-claude refused; codex accepted) ──


def _independence_app(tmp_path, worktrees=True):
    wt_codex = tmp_path / "codex"
    wt_claude = tmp_path / "claude"
    wt_gemini = tmp_path / "gemini"
    for wt in (wt_codex, wt_claude, wt_gemini):
        wt.mkdir(exist_ok=True)
        (wt / ".git").mkdir(exist_ok=True)
    state = {
        "project": "demo",
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
    }
    if worktrees:
        state["worktrees"] = {
            "codex": str(wt_codex),
            "claude": str(wt_claude),
            "gemini": str(wt_gemini),
        }
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    return server.create_app(
        db_path=str(tmp_path / "tasks.db"),
        state_path=str(state_path),
        project="demo",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )


@pytest.mark.parametrize("implementer,reviewer,refused", [
    ("claude", "agy-claude", True),
    ("claude_cloud", "agy-claude", True),
    ("agy-claude", "claude", True),
    ("agy-claude", "claude_cloud", True),
    ("agy-claude", "agy-claude", True),
    ("codex", "agy-claude", False),
    ("agy-claude", "codex", False),
    ("agy-claude", "chatgpt", False),
])
def test_dispatch_independence_guard_for_agy_claude(tmp_path, implementer, reviewer, refused):
    app = _independence_app(tmp_path)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="review-1249",
        task_type="review",
        description="review pr",
        project="demo",
        context={"implementer_agent": implementer},
    ))
    review = queue.dequeue(role="reviewer")
    with TestClient(app):
        assert app.state.refuse_self_review(review, reviewer) is refused
    result = queue.get_result("review-1249")
    if refused:
        assert result is not None
        assert result.status == "needs_human"
        assert result.summary.startswith(f"reviewer_matches_implementer: {reviewer}")
    else:
        assert result is None


@pytest.mark.parametrize("author,reviewer,independent", [
    ("claude", "agy-claude", False),
    ("claude_cloud", "agy-claude", False),
    ("agy-claude", "claude", False),
    ("agy-claude", "claude_cloud", False),
    ("codex", "agy-claude", True),
    ("agy-claude", "codex", True),
])
def test_merge_gate_independence_for_agy_claude(tmp_path, monkeypatch, author, reviewer, independent):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="impl-1249", task_type="implement", description="impl",
        branch="agent/x", project="agent_crew",
    ))
    queue.record_attribution("impl-1249", agent=author, task_type="implement")
    queue.enqueue(TaskRequest(
        task_id="review-1249", task_type="review", description="review",
        branch="agent/x", project="agent_crew",
        context={"pr_number": 1249, "reviewed_sha": SHA, "prev_task_id": "impl-1249"},
    ))
    with queue._connect() as db:
        db.execute(
            "UPDATE tasks SET status='completed', verdict='approve', pr_number=1249 "
            "WHERE task_id='review-1249'"
        )
    queue.record_attribution("review-1249", agent=reviewer, task_type="review")
    monkeypatch.setattr(github, "pr_head_sha", lambda *_a, **_k: SHA)

    expected = (
        (SHA, reviewer, "review-1249", "independent approval")
        if independent
        else ("", "", "", f"reviewer agent equals implementer agent ({reviewer})")
    )
    assert github.independent_review_for_head(queue, 1249, "owner/repo") == expected


def test_http_admission_refuses_claude_and_agy_claude_pair_and_accepts_codex_pair(tmp_path):
    app = _independence_app(tmp_path)
    headers = {"X-Agent-Crew-Project": "demo"}
    with TestClient(app) as client:
        bad = client.post("/tasks", headers=headers, json={
            "task_id": "rev-bad",
            "task_type": "review",
            "description": "review",
            "branch": "agent/x",
            "project": "demo",
            "pr_number": 1249,
            "context": {
                "risk_tier": 1,
                "reviewed_sha": SHA,
                "implementer_agent": "claude",
                "reviewer_agent": "agy-claude",
                "agent_override": "agy-claude",
            },
        })
        assert bad.status_code == 422, bad.text
        assert "independent reviewer must differ" in bad.text

        ok = client.post("/tasks", headers=headers, json={
            "task_id": "rev-ok",
            "task_type": "review",
            "description": "review",
            "branch": "agent/x",
            "project": "demo",
            "pr_number": 1249,
            "context": {
                "risk_tier": 1,
                "reviewed_sha": SHA,
                "implementer_agent": "codex",
                "reviewer_agent": "agy-claude",
                "agent_override": "agy-claude",
            },
        })
        assert ok.status_code == 201, ok.text


# ── 3. Athena-only guard allows agy-claude, still refuses agy & gemini ──────


@pytest.mark.gemini_policy
def test_athena_only_guard_refuses_agy_and_gemini_but_allows_agy_claude(tmp_path):
    assert GEMINI_ALLOWED_PROJECTS == frozenset({"athena"})
    assert is_gemini_family("agy-claude") is False
    assert is_gemini_family("agy") is True
    assert is_gemini_family("gemini") is True

    # Direct refusal checks outside Athena. Test work stays Athena-only for the
    # gemini family; review was widened fleet-wide by #1281, so "alpha" (not in
    # that list) pins the review refusal.
    for project in ("alpha", "agent_crew"):
        assert gemini_athena_only_refusal(project, "agy-claude") is None
        assert gemini_athena_only_refusal(project, "agy-claude", task_type="test") is None
        assert gemini_athena_only_refusal(project, "agy", task_type="test") is not None
        assert gemini_athena_only_refusal(project, "gemini", task_type="test") is not None
    assert gemini_athena_only_refusal("alpha", "agy", task_type="review") is not None
    assert gemini_athena_only_refusal("alpha", "gemini", task_type="review") is not None

    # Queue enqueue on a non-Athena project ("alpha").
    proj_dir = tmp_path / "alpha"
    proj_dir.mkdir()
    (proj_dir / "state.json").write_text(json.dumps({"project": "alpha"}))
    queue = TaskQueue(str(proj_dir / "tasks.db"))

    for blocked in ("agy", "gemini"):
        with pytest.raises(RoleResolutionError) as exc:
            queue.enqueue(TaskRequest(
                task_id=f"rev-{blocked}",
                task_type="review",
                description="review",
                branch="main",
                context={"risk_tier": 1, "agent_override": blocked},
            ))
        assert exc.value.reason == GEMINI_ATHENA_ONLY

    # agy-claude is allowed outside Athena (enqueue + explicit role mapping).
    queue.enqueue(TaskRequest(
        task_id="rev-agy-claude",
        task_type="review",
        description="review",
        branch="main",
        context={"risk_tier": 1, "agent_override": "agy-claude"},
    ))
    assert queue.get_task("rev-agy-claude") is not None

    mapping, _ = effective_role_mapping(
        {"role_agents": {"implementer": "codex", "reviewer": "agy-claude", "tester": "script"}},
        project="alpha",
    )
    assert mapping["reviewer"] == "agy-claude"


# ── 4 & 5. Real dispatch, model pin, unknown model refusal, 429 & telemetry ─


def _setup_dispatch_state(tmp_path, *, role_agents=None):
    wt_claude = tmp_path / "claude"
    wt_codex = tmp_path / "codex"
    wt_gemini = tmp_path / "gemini"
    for wt in (wt_claude, wt_codex, wt_gemini):
        wt.mkdir()
        (wt / ".git").mkdir()
    state = {
        "project": "alpha",
        "role_agents": role_agents or {
            "implementer": "codex",
            "reviewer": "claude",
            "tester": "script",
        },
        "worktrees": {
            "claude": str(wt_claude),
            "codex": str(wt_codex),
            "gemini": str(wt_gemini),
        },
    }
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps(state))
    return state_file, wt_gemini


def _run_agy_claude_dispatch(
    tmp_db,
    tmp_path,
    task_payload: dict,
    *,
    unused_tcp_port: int,
    extra_env: dict[str, str] | None = None,
    role_agents: dict[str, str] | None = None,
    exit_code: int = 0,
    output: str = "",
    wait_for_terminal: bool = False,
):
    state_file, wt_gemini = _setup_dispatch_state(tmp_path, role_agents=role_agents)
    spawn_log: list[tuple[list[str], str]] = []

    async def fake_subprocess(*args, **kwargs):
        spawn_log.append(([str(a) for a in args], str(kwargs.get("cwd") or "")))
        if output:
            kwargs["stdout"].write(output.encode())
            kwargs["stdout"].flush()
        proc = MagicMock()
        proc.pid = 424242
        proc.returncode = exit_code
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=exit_code)
        return proc

    env = {
        "AGENT_CREW_DISPATCHER": "1",
        "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
        "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1",
        "AGENT_CREW_CEA_MODE": "off",
    }
    if extra_env:
        env.update(extra_env)

    with patch.dict(os.environ, env):
        if "AGENT_CREW_AGY_CLAUDE_MODEL" not in env:
            os.environ.pop("AGENT_CREW_AGY_CLAUDE_MODEL", None)
        with patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess):
            app = server.create_app(
                db_path=tmp_db,
                pane_map={"claude": "%1", "codex": "%2", "gemini": "%3"},
                port=unused_tcp_port,
                project="alpha",
                state_path=str(state_file),
                watchdog_disabled=True,
                anomaly_disabled=True,
                identity_required=False,
            )
            with TestClient(app) as client:
                resp = client.post(
                    "/tasks",
                    headers={"X-Agent-Crew-Project": "alpha"},
                    json=task_payload,
                )
                assert resp.status_code == 201, resp.text
                queue = TaskQueue(tmp_db)
                task_id = task_payload["task_id"]
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    status = queue.get_task_status(task_id)
                    if (
                        (not wait_for_terminal and spawn_log)
                        or status in {"needs_human", "failed", "timed_out", "completed"}
                    ):
                        break
                    time.sleep(0.02)
                else:
                    raise AssertionError(
                        f"task {task_id} was not dispatched or stopped (status={queue.get_task_status(task_id)})"
                    )
    return spawn_log, wt_gemini


@pytest.mark.gemini_policy
def test_dispatch_command_uses_agy_runner_and_claude_model_pin(
    tmp_db, tmp_path, unused_tcp_port
):
    stream_output = "\n".join([
        json.dumps({"event": "init"}),
        json.dumps({
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "num_turns": 1,
                "modelVersion": "claude-opus-5-5-high",
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "cachedContentTokenCount": 100,
                    "candidatesTokenCount": 75,
                    "thoughtsTokenCount": 25,
                },
            },
        }),
    ]) + "\n"
    payload = {
        "task_id": "rev-agy-claude-cmd",
        "task_type": "review",
        "description": "review PR #1249",
        "branch": "agent/feature",
        "priority": 2,
        "pr_number": 1249,
        "project": "alpha",
        "context": {
            "risk_tier": 1,
            "reviewed_sha": SHA,
            "implementer_agent": "codex",
            "agent_override": "agy-claude",
        },
    }
    spawn_log, wt_gemini = _run_agy_claude_dispatch(
        tmp_db, tmp_path, payload,
        unused_tcp_port=unused_tcp_port,
        output=stream_output,
        wait_for_terminal=True,
    )
    assert len(spawn_log) == 1
    cmd, cwd = spawn_log[0]
    assert cmd[0] == "agy"
    assert "-p" not in cmd  # #1282: the prompt reaches agy on stdin
    assert "--dangerously-skip-permissions" in cmd
    assert cmd[cmd.index("--model") + 1] == "Claude Opus 5.5 (High)"
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    assert cwd == str(wt_gemini)

    queue = TaskQueue(tmp_db)
    attr = queue.get_attribution("rev-agy-claude-cmd")
    assert attr["agent"] == "agy-claude"
    assert attr["model"] == "Claude Opus 5.5 (High)"
    assert attr["uncached_input_tokens"] == 400
    assert attr["cache_read_tokens"] == 100
    assert attr["output_tokens"] == 75
    assert attr["reasoning_tokens"] == 25


@pytest.mark.gemini_policy
def test_dispatch_honors_valid_agy_claude_model_override(
    tmp_db, tmp_path, unused_tcp_port
):
    payload = {
        "task_id": "rev-agy-claude-sonnet",
        "task_type": "review",
        "description": "review with sonnet",
        "branch": "agent/feature",
        "priority": 2,
        "pr_number": 1249,
        "project": "alpha",
        "context": {
            "risk_tier": 1,
            "reviewed_sha": SHA,
            "implementer_agent": "codex",
            "agent_override": "agy-claude",
        },
    }
    spawn_log, _ = _run_agy_claude_dispatch(
        tmp_db, tmp_path, payload,
        unused_tcp_port=unused_tcp_port,
        extra_env={"AGENT_CREW_AGY_CLAUDE_MODEL": "Claude Sonnet 5.5 (High)"},
        wait_for_terminal=True,
    )
    assert len(spawn_log) == 1
    cmd, _ = spawn_log[0]
    assert cmd[cmd.index("--model") + 1] == "Claude Sonnet 5.5 (High)"
    assert TaskQueue(tmp_db).get_attribution("rev-agy-claude-sonnet")["model"] == (
        "Claude Sonnet 5.5 (High)"
    )


@pytest.mark.gemini_policy
@pytest.mark.parametrize("bad_model", [
    "not-a-real-model",
    "Gemini 3.8 Flash (Medium)",
    "claude-opus-4-6",
])
def test_unknown_agy_claude_model_override_is_refused_before_dispatch(
    tmp_db, tmp_path, unused_tcp_port, monkeypatch, bad_model
):
    monkeypatch.setenv("AGENT_CREW_AGY_CLAUDE_MODEL", bad_model)
    with pytest.raises(ValueError, match="AGENT_CREW_AGY_CLAUDE_MODEL"):
        server._resolve_agy_claude_model()

    payload = {
        "task_id": "rev-agy-claude-bad-model",
        "task_type": "review",
        "description": "must not spawn",
        "branch": "agent/feature",
        "priority": 2,
        "pr_number": 1249,
        "project": "alpha",
        "context": {
            "risk_tier": 1,
            "reviewed_sha": SHA,
            "implementer_agent": "codex",
            "agent_override": "agy-claude",
        },
    }
    spawn_log, _ = _run_agy_claude_dispatch(
        tmp_db, tmp_path, payload,
        unused_tcp_port=unused_tcp_port,
        extra_env={"AGENT_CREW_AGY_CLAUDE_MODEL": bad_model},
        wait_for_terminal=True,
    )
    assert spawn_log == [], f"must not dispatch with unknown model {bad_model!r}"
    queue = TaskQueue(tmp_db)
    assert queue.get_task_status("rev-agy-claude-bad-model") == "failed"
    result = queue.get_result("rev-agy-claude-bad-model")
    assert result is not None
    assert result.error_info["kind"] == "config_error"
    assert result.error_info["provider"] == "agy-claude"


@pytest.mark.gemini_policy
def test_agy_claude_429_envelope_classified_as_quota_with_provider_agy_claude(
    tmp_db, tmp_path, unused_tcp_port
):
    # Direct unit checks on failure_kind + telemetry_response.
    envelope = 'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,"retry_after":45}\n'
    log_path = tmp_path / "direct.log"
    log_path.write_text(envelope)
    direct = provider_failure_from_log(str(log_path), agent="agy-claude", failed_at=1000)
    assert direct == {
        "kind": "provider_limit",
        "provider_code": "resource_exhausted",
        "retry_after": 45.0,
        "retry_at": 1045.0,
    }
    assert classify_provider_record(
        "agy-claude",
        {"event": "result", "result": {
            "status": "ERROR",
            "error": "Individual quota reached. Resets in 2h.",
            "num_turns": 0,
        }},
    )["kind"] == "provider_limit"

    usage_log = json.dumps({
        "event": "result",
        "result": {"status": "SUCCESS", "num_turns": 1,
                   "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12}},
    })
    assert response_log_telemetry("agy-claude", usage_log).output_tokens == 12

    # End-to-end dispatch: 429 AGY_ERROR fails once as provider_limit (no retry loop)
    # with provider recorded as agy-claude (not gemini, not claude).
    payload = {
        "task_id": "rev-agy-claude-429",
        "task_type": "review",
        "description": "hits 429",
        "branch": "agent/feature",
        "priority": 2,
        "pr_number": 1249,
        "project": "alpha",
        "context": {
            "risk_tier": 1,
            "reviewed_sha": SHA,
            "implementer_agent": "codex",
            "agent_override": "agy-claude",
        },
    }
    spawn_log, _ = _run_agy_claude_dispatch(
        tmp_db, tmp_path, payload,
        unused_tcp_port=unused_tcp_port,
        exit_code=1,
        output=envelope,
        wait_for_terminal=True,
    )
    assert len(spawn_log) == 1, "429 from agy-claude must not be retried in a loop"
    queue = TaskQueue(tmp_db)
    assert queue.get_task_status("rev-agy-claude-429") == "failed"
    result = queue.get_result("rev-agy-claude-429")
    assert result is not None
    assert result.error_info["kind"] == "provider_limit"
    assert result.error_info["provider_code"] == "resource_exhausted"
    assert result.error_info["provider"] == "agy-claude"
    attr = queue.get_attribution("rev-agy-claude-429")
    assert attr["agent"] == "agy-claude"


@pytest.mark.gemini_policy
def test_agy_claude_tester_override_dispatches_on_agy_runner(
    tmp_db, tmp_path, unused_tcp_port
):
    payload = {
        "task_id": "test-agy-claude-1",
        "task_type": "test",
        "description": "run targeted test",
        "branch": "agent/feature",
        "priority": 2,
        "pr_number": 1249,
        "project": "alpha",
        "context": {
            "risk_tier": 1,
            "reviewed_sha": SHA,
            "agent_override": "agy-claude",
        },
    }
    spawn_log, wt_gemini = _run_agy_claude_dispatch(
        tmp_db, tmp_path, payload,
        unused_tcp_port=unused_tcp_port,
        wait_for_terminal=True,
    )
    assert len(spawn_log) == 1
    cmd, cwd = spawn_log[0]
    assert cmd[0] == "agy"
    assert cmd[cmd.index("--model") + 1] == "Claude Opus 5.5 (High)"
    assert cwd == str(wt_gemini)
    assert TaskQueue(tmp_db).get_attribution("test-agy-claude-1")["agent"] == "agy-claude"


def test_pane_and_worktree_resolution_reuse_gemini_slot(tmp_path):
    state_file, wt_gemini = _setup_dispatch_state(
        tmp_path,
        role_agents={"implementer": "codex", "reviewer": "agy-claude", "tester": "script"},
    )
    wt_map = server._load_worktree_map(str(state_file))
    assert wt_map["reviewer"] == str(wt_gemini)
    assert server._agent_worktree({"gemini": str(wt_gemini)}, "agy-claude") == str(wt_gemini)


def test_queue_dequeue_refuses_agy_claude_review_of_claude_pr_and_claims_codex_pr(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="rev-claude-impl",
        task_type="review",
        description="claude PR",
        branch="agent/a",
        project="alpha",
        context={
            "risk_tier": 1,
            "pr_number": 101,
            "reviewed_sha": SHA,
            "implementer_agent": "claude",
            "agent_override": "agy-claude",
        },
    ))
    assert queue.dequeue(agent="agy-claude", override_task_type="review") is None

    queue.enqueue(TaskRequest(
        task_id="rev-claude-cloud-impl",
        task_type="review",
        description="claude_cloud PR",
        branch="agent/b",
        project="alpha",
        context={
            "risk_tier": 1,
            "pr_number": 102,
            "reviewed_sha": SHA,
            "implementer_agent": "claude_cloud",
            "agent_override": "agy-claude",
        },
    ))
    assert queue.dequeue(agent="agy-claude", override_task_type="review") is None

    queue.enqueue(TaskRequest(
        task_id="rev-codex-impl",
        task_type="review",
        description="codex PR",
        branch="agent/c",
        project="alpha",
        context={
            "risk_tier": 1,
            "pr_number": 103,
            "reviewed_sha": SHA,
            "implementer_agent": "codex",
            "agent_override": "agy-claude",
        },
    ))
    claimed = queue.dequeue(agent="agy-claude", override_task_type="review")
    assert claimed is not None
    assert claimed.task_id == "rev-codex-impl"


@pytest.mark.parametrize("project", ["demo", "athena"])
def test_canary_refuses_implementer_mapping(project):
    roles = {"implementer": "agy-claude", "reviewer": "codex", "tester": "script"}
    with pytest.raises(ValueError, match="agy-claude"):
        validate_explicit_role_agents(roles, project)
    with pytest.raises(RoleResolutionError, match="agy-claude"):
        effective_role_mapping(
            {"roles": [{"role": "implementer", "agent": "agy-claude"}]}, project=project)


@pytest.mark.parametrize("field", ["agent_override", "implementer_agent"])
def test_canary_http_refusal(tmp_path, field):
    with TestClient(_independence_app(tmp_path)) as client:
        resp = client.post("/tasks", headers={"X-Agent-Crew-Project": "demo"}, json={
            "task_id": "impl-1249", "task_type": "implement", "description": "impl",
            "branch": "agent/x", "project": "demo",
            "context": {"risk_tier": 1, field: "agy-claude"}})
    assert resp.status_code == 422, resp.text
    assert "role_policy" in resp.text


@pytest.mark.parametrize("kind,context", [
    ("implement", {"agent_override": "agy-claude", "fix_round": 1, "prev_task_id": "rev"}),
    ("implement", {"implementer_agent": "agy-claude"}),
    ("discuss", {"agent": "agy-claude"}),
])
def test_canary_queue_refusal(tmp_db, kind, context):
    queue = TaskQueue(tmp_db)
    with pytest.raises(RoleResolutionError, match="agy-claude"):
        queue.enqueue(TaskRequest(task_id="blocked", task_type=kind, description="d",
                                  branch="agent/x", context=context))
    assert queue.get_task("blocked") is None


@pytest.mark.parametrize("role,override", [
    ("implementer", False), ("coder", False), ("reviewer", True), (None, True),
])
def test_canary_stale_claim(tmp_db, role, override):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="stale", task_type="implement", description="d",
                              branch="agent/x"))
    if override:
        queue.patch_context("stale", {"agent_override": "agy-claude"})
    queue = TaskQueue(tmp_db)
    assert queue.dequeue(agent="agy-claude", role=role) is None
    assert queue.get_task_status("stale") == "pending"


def test_canary_legacy_pull(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    with TestClient(_independence_app(tmp_path)) as client:
        queue = TaskQueue(str(tmp_path / "tasks.db"))
        queue.enqueue(TaskRequest(task_id="pull", task_type="implement", description="d",
                                  branch="agent/x"))
        resp = client.get("/tasks/next", params={"agent": "agy-claude", "role": "coder"},
                          headers={"X-Agent-Crew-Project": "demo"})
        assert resp.status_code == 200 and resp.json() is None, resp.text
        assert queue.get_task_status("pull") == "pending"


@pytest.mark.parametrize("signal", ["missing", "hold", "unknown"])
def test_canary_pre_spawn(tmp_path, monkeypatch, unused_tcp_port, signal):
    from tests.unit.test_issue_1033_pool_hold import _signal

    _signal(tmp_path, monkeypatch, rule=signal, missing=signal == "missing")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    (tmp_path / "port").write_text(str(unused_tcp_port))
    app = _independence_app(tmp_path)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest(task_id="fix", task_type="implement", description="fix",
                              branch="agent/x", context={"fix_round": 1}))
    queue.patch_context("fix", {"agent_override": "agy-claude"})
    claimed = queue.dequeue(role="implementer")
    with TestClient(app), patch("asyncio.create_subprocess_exec", side_effect=RuntimeError("blocked spawn")) as spawn:
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))
    spawn.assert_not_called()
    assert "role_policy" in queue.get_result("fix").summary


@pytest.mark.parametrize("legacy", [False, True])
def test_canary_http_refuses_configured_implementer(tmp_path, legacy):
    roles = {"implementer": "agy-claude", "reviewer": "codex", "tester": "script"}
    state = {"roles": [{"role": k, "agent": v} for k, v in roles.items()]} if legacy else {
        "role_agents": roles}
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"project": "demo", **state}))
    app = server.create_app(db_path=str(tmp_path / "tasks.db"), state_path=str(path),
                            project="demo", watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        resp = client.post("/tasks", headers={"X-Agent-Crew-Project": "demo"}, json={
            "task_id": "default", "task_type": "implement", "description": "impl",
            "branch": "agent/x", "project": "demo", "context": {"risk_tier": 1}})
    assert resp.status_code == 422, resp.text
    assert "agy-claude" in resp.text
