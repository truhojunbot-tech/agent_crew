"""Tests for #1272: Codex per-task reasoning effort via model_escalation model@effort."""

import asyncio
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.lineage_human_gate import (
    CODEX_REASONING_EFFORTS,
    LineageHumanGateError,
    model_escalation_refusal,
    parse_model_escalation_entry,
)
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue


REPO = "truhojunbot-tech/agent_crew"


def _rca(strategy: str) -> dict:
    return {
        "category": "IMPLEMENTATION",
        "observed": "Previous Codex run missed a subtle edge case.",
        "expected": "Targeted fix addresses the root cause.",
        "root_cause": "Default medium reasoning effort skipped a cross-path invariant.",
        "corrective_strategy": strategy,
        "evidence_ref": "c111",
        "acceptance": "Targeted pytest suite passes and independent review approves.",
    }


def _post(tmp_db: str, payload: dict):
    app = server.create_app(
        tmp_db,
        project="agent_crew",
        pane_map={},
        worktree_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    with TestClient(app) as client:
        return client.post(
            "/tasks",
            json=payload,
            headers={"X-Agent-Crew-Project": "agent_crew"},
        )


def _http_payload(task_id: str, *, task_type: str = "implement", **context) -> dict:
    return {
        "task_id": task_id,
        "task_type": task_type,
        "description": "work",
        "branch": "agent/1272",
        "context": {"risk_tier": 1, "repo": REPO, "issue": 1272, **context},
    }


def _impl(task_id: str, **context) -> TaskRequest:
    return TaskRequest(
        task_id=task_id,
        task_type="implement",
        description="work",
        branch="agent/1272",
        project="p",
        context={"risk_tier": 1, "repo": REPO, "issue": 1272, **context},
    )


def _run_codex_dispatches(
    tmp_path,
    monkeypatch,
    port: int,
    *,
    tasks: list[TaskRequest],
    codex_session: str = "",
    env_pin: str = "",
    mutate_db=None,
):
    """Run real server dispatch_task for Codex tasks; return captured argv, DB, events."""
    worktree = tmp_path / "codex"
    worktree.mkdir(exist_ok=True)
    (worktree / ".git").mkdir(exist_ok=True)
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({
        "worktrees": {"codex": str(worktree)},
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
    }))
    db_path = str(tmp_path / "tasks.db")
    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))

        class Process:
            pid = 4242
            returncode = 0

            async def communicate(self):
                return b"", b""

            async def wait(self):
                return 0

        return Process()

    monkeypatch.delenv("AGENT_CREW_CLAUDE_MODEL", raising=False)
    if env_pin:
        monkeypatch.setenv("AGENT_CREW_CODEX_MODEL", env_pin)
    else:
        monkeypatch.delenv("AGENT_CREW_CODEX_MODEL", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server, "_resolve_pr_head_branch", lambda *_a, **_kw: "agent/1272")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *_a, **_kw: "")
    monkeypatch.setattr(server, "codex_session_for_cwd", lambda *_a, **_kw: codex_session)
    monkeypatch.setattr(
        server,
        "codex_context_exceeds_cap",
        lambda *_a, **_kw: (False, {"provider": "codex", "bytes": 0}),
    )

    app = server.create_app(
        db_path=db_path,
        state_path=str(state_path),
        pane_map={},
        port=port,
        project="p",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    with TestClient(app):
        queue = TaskQueue(db_path)
        for request in tasks:
            queue.enqueue(request)
            if mutate_db is not None:
                mutate_db(db_path, request.task_id)
            claimed = queue.dequeue(role="implementer")
            assert claimed is not None
            asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    events_path = tmp_path / "context_events.jsonl"
    context_events = (
        [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        if events_path.exists()
        else []
    )
    attr_jsonl_path = tmp_path / "attribution.jsonl"
    attr_jsonl = (
        [json.loads(line) for line in attr_jsonl_path.read_text().splitlines() if line.strip()]
        if attr_jsonl_path.exists()
        else []
    )
    return spawned, TaskQueue(db_path), context_events, attr_jsonl


# --- unit: parser & allowlist -------------------------------------------------

@pytest.mark.parametrize("effort", sorted(CODEX_REASONING_EFFORTS))
def test_parse_codex_allowlisted_efforts(effort):
    assert parse_model_escalation_entry("codex", f"gpt-x@{effort}") == ("gpt-x", effort, None)


def test_parse_without_at_preserves_bare_model():
    for family, model in (
        ("codex", "gpt-5.3-codex"),
        ("claude", "claude-fable-5-1"),
        ("gemini", "Gemini 3.8 Flash (Medium)"),
    ):
        assert parse_model_escalation_entry(family, model) == (model, None, None)


@pytest.mark.parametrize("bad_value", [
    "gpt-x@ultra",
    "@high",
    "gpt-x@",
    "gpt-x@high@low",
    "gpt-x@@high",
    "@",
    "gpt-x@HIGH",
    "gpt-x @high",
    "gpt-x@ high",
])
def test_parse_malformed_or_non_allowlisted_codex_effort_refused(bad_value):
    model, effort, refusal = parse_model_escalation_entry("codex", bad_value)
    assert model == ""
    assert effort is None
    assert refusal == "invalid_model_escalation:effort"


@pytest.mark.parametrize("family,value", [
    ("gemini", "m@high"),
    ("gemini", "m@ultra"),
    ("claude", "claude-fable-5-1@high"),
    ("claude", "m@low"),
])
def test_parse_non_codex_effort_refused(family, value):
    model, effort, refusal = parse_model_escalation_entry(family, value)
    assert model == ""
    assert effort is None
    assert refusal == f"invalid_model_escalation:effort_unsupported:{family}"


# --- unit: admission refusal reasons & corrective_strategy --------------------

@pytest.mark.parametrize("bad_value", [
    "gpt-x@ultra",
    "@high",
    "gpt-x@",
    "gpt-x@high@low",
])
def test_admission_refuses_bad_codex_effort_everywhere(tmp_db, monkeypatch, bad_value):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    rca = _rca(f"Escalate codex to {bad_value}.")
    ctx = {"model_escalation": {"codex": bad_value}, "failure_rca": rca}

    # Direct gate check
    assert model_escalation_refusal(ctx, rca) == "invalid_model_escalation:effort"

    # HTTP /tasks boundary
    resp = _post(tmp_db, _http_payload("bad-http", **ctx))
    assert resp.status_code == 422
    assert resp.json()["detail"] == "invalid_model_escalation:effort"

    # Direct TaskQueue.enqueue (implement and non-implement)
    q = TaskQueue(tmp_db)
    with pytest.raises(LineageHumanGateError) as exc_impl:
        q.enqueue(_impl("bad-q-impl", **ctx))
    assert exc_impl.value.reason == "invalid_model_escalation:effort"

    with pytest.raises(LineageHumanGateError) as exc_rev:
        q.enqueue(TaskRequest(
            task_id="bad-q-rev",
            task_type="review",
            description="review",
            branch="agent/1272",
            project="p",
            pr_number=12,
            context={"risk_tier": 1, "repo": REPO, "pr_number": 12, **ctx},
        ))
    assert exc_rev.value.reason == "invalid_model_escalation:effort"


@pytest.mark.parametrize("family", ["gemini", "claude"])
def test_admission_refuses_other_families_with_at(tmp_db, monkeypatch, family):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    value = "m@high"
    rca = _rca(f"Escalate {family} to {value}.")
    ctx = {"model_escalation": {family: value}, "failure_rca": rca}
    expected = f"invalid_model_escalation:effort_unsupported:{family}"

    assert model_escalation_refusal(ctx, rca) == expected
    resp = _post(tmp_db, _http_payload(f"bad-{family}", **ctx))
    assert resp.status_code == 422
    assert resp.json()["detail"] == expected


def _count_dispatch_nonces(db_path: str) -> int:
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM dispatch_nonces").fetchone()[0]


def _corrupt_escalation(db_path: str, task_id: str, escalation: dict) -> None:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT context FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        ctx = json.loads(row[0] or "{}")
        ctx["model_escalation"] = escalation
        conn.execute(
            "UPDATE tasks SET context = ? WHERE task_id = ?",
            (json.dumps(ctx), task_id),
        )
        conn.commit()
    finally:
        conn.close()


def test_corrective_strategy_must_name_full_model_at_effort(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    q = TaskQueue(tmp_db)

    invalid_strategies = [
        # Bare-only strategy (missing @high)
        "Escalate codex to gpt-x for deeper analysis.",
        # Suffix lookalikes (including @high@low)
        "Escalate to gpt-x@highly.",
        "Escalate to gpt-x@high@low.",
        "Escalate to gpt-x@high-extra.",
        "Escalate to gpt-x@high2.",
        "Escalate to gpt-x@high_2.",
        "Escalate to gpt-x@high.1.",
        "Escalate to gpt-x@high/foo.",
        "Escalate to gpt-x@high:foo.",
        # Prefix lookalikes
        "Escalate to mygpt-x@high.",
        "Escalate to other-gpt-x@high.",
        "Escalate to v2.gpt-x@high.",
        "Escalate to openai/gpt-x@high.",
        "Escalate to foo@gpt-x@high.",
    ]
    for idx, strategy in enumerate(invalid_strategies):
        rca = _rca(strategy)
        ctx = {"model_escalation": {"codex": "gpt-x@high"}, "failure_rca": rca}
        assert model_escalation_refusal(ctx, rca) == (
            "invalid_model_escalation:not_in_corrective_strategy"
        ), f"should refuse strategy={strategy!r}"

        http_id = f"bad-strat-http-{idx}"
        bad = _post(tmp_db, _http_payload(http_id, **ctx))
        assert bad.status_code == 422, f"HTTP should refuse {strategy!r}: {bad.text}"
        assert bad.json()["detail"] == "invalid_model_escalation:not_in_corrective_strategy"
        assert q.get_task(http_id) is None

        direct_id = f"bad-strat-q-{idx}"
        with pytest.raises(LineageHumanGateError) as exc:
            q.enqueue(_impl(direct_id, **ctx))
        assert exc.value.reason == "invalid_model_escalation:not_in_corrective_strategy"
        assert q.get_task(direct_id) is None

    assert _count_dispatch_nonces(tmp_db) == 0

    valid_strategies = [
        "Escalate codex to gpt-x@high for deeper analysis.",
        "Escalate codex to gpt-x@high.",
        "Escalate codex to gpt-x@high",
        "Use (gpt-x@high) for this round.",
        "Use 'gpt-x@high', then verify.",
        'Use "gpt-x@high" and re-run.',
        "Escalate to `gpt-x@high`; retry once.",
        "Escalate to [gpt-x@high]!",
        "Escalate to gpt-x@high: deeper analysis.",
    ]
    for idx, strategy in enumerate(valid_strategies):
        rca = _rca(strategy)
        ctx = {"model_escalation": {"codex": "gpt-x@high"}, "failure_rca": rca}
        assert model_escalation_refusal(ctx, rca) is None, f"should allow {strategy!r}"
        good = _post(tmp_db, _http_payload(f"good-strat-{idx}", **ctx))
        assert good.status_code == 201, f"HTTP should admit {strategy!r}: {good.text}"

    # Bare value (without '@') retains existing behavior.
    bare_rca = _rca("Escalate claude to claude-fable-5-1.")
    assert model_escalation_refusal(
        {"model_escalation": {"claude": "claude-fable-5-1"}, "failure_rca": bare_rca},
        bare_rca,
    ) is None


# --- unit: bare model for all _known_model readers ----------------------------

def test_task_model_escalation_helper_exposes_only_bare_model():
    ctx = {"model_escalation": {"codex": "gpt-x@high"}}
    assert server._task_model_escalation(ctx, "codex") == "gpt-x"
    assert server._task_model_escalation_parts(ctx, "codex") == ("gpt-x", "high", None)
    # Non-codex agent reading a task with codex escalation sees empty model & no effort
    assert server._task_model_escalation(ctx, "claude") == ""
    assert server._task_model_escalation_parts(ctx, "claude") == ("", "", None)
    # Malformed effort never leaks raw string
    bad_ctx = {"model_escalation": {"codex": "gpt-x@ultra"}}
    assert server._task_model_escalation(bad_ctx, "codex") == ""
    assert server._task_model_escalation_parts(bad_ctx, "codex") == (
        "", "", "invalid_model_escalation:effort"
    )


# --- dispatch-level: real argv, attribution, events, resume, fail-closed ------

def _assert_effort_readback(queue, task_id, argv):
    event, = [e for e in queue.get_exec_state(task_id)["events"] if e["event"] == "dispatched"]
    effort = event.get("reasoning_effort")
    flags = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-c"]
    assert flags == ([f"model_reasoning_effort={effort}"] if effort else [])


def test_codex_dispatch_with_effort_argv_attribution_and_events(
    tmp_path, monkeypatch, unused_tcp_port
):
    rca = _rca("Escalate codex to gpt-x@high.")
    escalated = _impl(
        "esc-high",
        failure_rca=rca,
        model_escalation={"codex": "gpt-x@high"},
    )
    cmds, queue, context_events, attr_jsonl = _run_codex_dispatches(
        tmp_path,
        monkeypatch,
        unused_tcp_port,
        tasks=[_impl("before"), escalated, _impl("after")],
    )

    # Failure case 3: no '@' -> byte-identical argv to today
    baseline = [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "-",
    ]
    assert cmds[0] == baseline
    assert cmds[2] == baseline

    # Failure case 1: gpt-x@high -> --model gpt-x -c model_reasoning_effort=high
    assert cmds[1] == [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "--model", "gpt-x",
        "-c", "model_reasoning_effort=high",
        "-",
    ]

    _assert_effort_readback(queue, "esc-high", cmds[1])
    # Attribution (DB + JSONL mirror) sees bare model 'gpt-x', never 'gpt-x@high'
    attr = queue.get_attribution("esc-high")
    assert attr is not None
    assert attr["model"] == "gpt-x"
    assert any(row["task_id"] == "esc-high" and row["model"] == "gpt-x" for row in attr_jsonl)
    assert all("@" not in (row.get("model") or "") for row in attr_jsonl)

    # Dispatch event records reasoning_effort next to the dispatch metadata
    dispatched_events = [
        e for e in queue.get_exec_state("esc-high")["events"] if e["event"] == "dispatched"
    ]
    assert len(dispatched_events) == 1
    assert dispatched_events[0]["reasoning_effort"] == "high"

    # Baseline task without '@' omits reasoning_effort from dispatch & task_started events
    before_dispatched = [
        e for e in queue.get_exec_state("before")["events"] if e["event"] == "dispatched"
    ]
    assert len(before_dispatched) == 1
    assert "reasoning_effort" not in before_dispatched[0]

    started_esc = [
        e for e in context_events
        if e.get("event_type") == "task_started" and e.get("task_id") == "esc-high"
    ]
    assert len(started_esc) == 1
    assert started_esc[0]["reasoning_effort"] == "high"

    started_before = [
        e for e in context_events
        if e.get("event_type") == "task_started" and e.get("task_id") == "before"
    ]
    assert len(started_before) == 1
    assert "reasoning_effort" not in started_before[0]


def test_codex_dispatch_without_at_pin_and_bare_escalation_byte_identical(
    tmp_path, monkeypatch, unused_tcp_port
):
    rca = _rca("Escalate codex to gpt-5.3-codex.")
    bare_esc = _impl(
        "esc-bare",
        failure_rca=rca,
        model_escalation={"codex": "gpt-5.3-codex"},
    )
    cmds, queue, _, _ = _run_codex_dispatches(
        tmp_path,
        monkeypatch,
        unused_tcp_port,
        tasks=[_impl("pinned"), bare_esc],
        env_pin="gpt-5.2-codex",
    )
    assert cmds[0] == [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "--model", "gpt-5.2-codex",
        "-",
    ]
    assert cmds[1] == [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "--model", "gpt-5.3-codex",
        "-",
    ]
    assert "-c" not in cmds[0] and "-c" not in cmds[1]
    assert queue.get_attribution("pinned")["model"] == "gpt-5.2-codex"
    _assert_effort_readback(queue, "esc-bare", cmds[1])
    assert queue.get_attribution("esc-bare")["model"] == "gpt-5.3-codex"


def test_codex_resume_path_still_gets_effort_override(
    tmp_path, monkeypatch, unused_tcp_port
):
    """Failure case 5: codex exec resume <id> still gets --model and -c override."""
    rca = _rca("Escalate codex to gpt-x@xhigh on resume.")
    first = _impl("root-1")
    second = _impl(
        "fix-1",
        prev_task_id="root-1",
        lineage_root_task_id="root-1",
        fix_round=1,
        failure_rca=rca,
        model_escalation={"codex": "gpt-x@xhigh"},
    )
    third = _impl(
        "fix-2",
        prev_task_id="fix-1",
        lineage_root_task_id="root-1",
        fix_round=2,
    )
    cmds, queue, _, _ = _run_codex_dispatches(
        tmp_path,
        monkeypatch,
        unused_tcp_port,
        tasks=[first, second, third],
        codex_session="sess-abc123",
    )
    # First task in worktree is fresh (generation 1)
    assert cmds[0] == [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "-",
    ]
    # Second task in same lineage resumes sess-abc123 WITH --model and -c
    assert cmds[1] == [
        "codex", "exec", "resume", "sess-abc123",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "--model", "gpt-x",
        "-c", "model_reasoning_effort=xhigh",
        "-",
    ]
    # Third task in same lineage (no '@') resumes byte-identically without -c
    assert cmds[2] == [
        "codex", "exec", "resume", "sess-abc123",
        "--dangerously-bypass-approvals-and-sandbox", "--json",
        "-",
    ]
    _assert_effort_readback(queue, "fix-1", cmds[1])
    assert queue.get_attribution("fix-1")["model"] == "gpt-x"
    assert queue.get_attribution("fix-2")["model"] == ""
    dispatched = [
        e for e in queue.get_exec_state("fix-1")["events"] if e["event"] == "dispatched"
    ]
    assert len(dispatched) == 1
    assert dispatched[0]["reasoning_effort"] == "xhigh"
    dispatched_third = [
        e for e in queue.get_exec_state("fix-2")["events"] if e["event"] == "dispatched"
    ]
    assert len(dispatched_third) == 1
    assert "reasoning_effort" not in dispatched_third[0]


@pytest.mark.parametrize("bad_escalation,expected_reason", [
    ({"codex": "gpt-x@ultra"}, "invalid_model_escalation:effort"),
    ({"codex": "@high"}, "invalid_model_escalation:effort"),
    ({"codex": "gpt-x@"}, "invalid_model_escalation:effort"),
    ({"codex": "gpt-x@high@low"}, "invalid_model_escalation:effort"),
    ({"gemini": "m@high"}, "invalid_model_escalation:effort_unsupported:gemini"),
])
def test_dispatch_fails_closed_if_malformed_row_reaches_dispatcher(
    tmp_path, monkeypatch, unused_tcp_port, bad_escalation, expected_reason
):
    """Attack target 1: even if a malformed row bypassed admission, it can never launch."""
    def corrupt_row(db_path: str, task_id: str) -> None:
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT context FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            ctx = json.loads(row[0] or "{}")
            ctx["model_escalation"] = bad_escalation
            conn.execute(
                "UPDATE tasks SET context = ? WHERE task_id = ?",
                (json.dumps(ctx), task_id),
            )
            conn.commit()
        finally:
            conn.close()

    cmds, queue, context_events, _ = _run_codex_dispatches(
        tmp_path,
        monkeypatch,
        unused_tcp_port,
        tasks=[_impl("corrupt-1")],
        mutate_db=corrupt_row,
    )
    assert cmds == [], "malformed effort must never spawn a subprocess"
    assert queue.get_task_status("corrupt-1") == "failed"
    assert queue.get_attribution("corrupt-1") is None
    assert [
        e for e in queue.get_exec_state("corrupt-1")["events"] if e["event"] == "dispatched"
    ] == []
    assert not any(
        e.get("event_type") == "task_started" and e.get("task_id") == "corrupt-1"
        for e in context_events
    )
    result = queue.get_result("corrupt-1")
    assert result is not None
    assert result.summary == expected_reason
    assert result.error_info["reason"] == expected_reason
    assert result.error_info["provider_launched"] is False
    assert _count_dispatch_nonces(queue.db_path) == 0


# --- Finding 1: HTTP pull, MCP pull, record_dispatch, absent worktree, fallback ---

def test_http_named_pull_holds_valid_effort_and_refuses_corrupted_rows(
    tmp_path, monkeypatch, unused_tcp_port
):
    """Named HTTP pull cannot apply per-attempt Codex -c effort and must never
    dispatch valid @effort or corrupted escalations; normal/bare tasks still work."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
    }))
    db_path = str(tmp_path / "tasks.db")
    app = server.create_app(
        db_path=db_path,
        state_path=str(state_path),
        pane_map={},
        port=unused_tcp_port,
        project="p",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    headers = {"X-Agent-Crew-Project": "p"}
    q = TaskQueue(db_path)

    with TestClient(app) as client:
        # 1. Valid admitted Codex task with gpt-x@high -> typed hold (needs_human),
        #    HTTP 409, no nonce, no dispatched event.
        q.enqueue(_impl(
            "http-valid-high",
            failure_rca=_rca("Escalate codex to gpt-x@high."),
            model_escalation={"codex": "gpt-x@high"},
        ))
        resp_high = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
        assert resp_high.status_code == 409, resp_high.text
        detail_high = resp_high.json()["detail"]
        assert detail_high["error"] == "invalid_model_escalation:effort_unsupported_channel:api"
        assert detail_high["task_id"] == "http-valid-high"
        assert detail_high["recovered"] is True
        assert detail_high["launch_state"] == "not_launched"
        assert "dispatch_nonce" not in resp_high.text
        assert q.get_task_status("http-valid-high") == "needs_human"
        assert [e for e in q.get_exec_state("http-valid-high")["events"] if e["event"] == "dispatched"] == []
        assert _count_dispatch_nonces(db_path) == 0

        # 2. Persisted row corrupted to gpt-x@ultra -> HTTP 409, failed closed, no nonce/event.
        q.enqueue(_impl("http-corrupt-ultra"))
        _corrupt_escalation(db_path, "http-corrupt-ultra", {"codex": "gpt-x@ultra"})
        resp_ultra = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
        assert resp_ultra.status_code == 409, resp_ultra.text
        assert resp_ultra.json()["detail"]["error"] == "invalid_model_escalation:effort"
        assert resp_ultra.json()["detail"]["recovered"] is True
        assert q.get_task_status("http-corrupt-ultra") == "failed"
        assert [e for e in q.get_exec_state("http-corrupt-ultra")["events"] if e["event"] == "dispatched"] == []
        assert _count_dispatch_nonces(db_path) == 0

        # 3. Persisted row corrupted to unsupported family gemini: m@high -> HTTP 409, failed closed.
        q.enqueue(_impl("http-corrupt-family"))
        _corrupt_escalation(db_path, "http-corrupt-family", {"gemini": "m@high"})
        resp_fam = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
        assert resp_fam.status_code == 409, resp_fam.text
        assert resp_fam.json()["detail"]["error"] == "invalid_model_escalation:effort_unsupported:gemini"
        assert q.get_task_status("http-corrupt-family") == "failed"
        assert [e for e in q.get_exec_state("http-corrupt-family")["events"] if e["event"] == "dispatched"] == []
        assert _count_dispatch_nonces(db_path) == 0

        # 4. Normal bare task & bare model_escalation (no '@') still deliver normally.
        q.enqueue(_impl("http-normal"))
        resp_norm = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
        assert resp_norm.status_code == 200, resp_norm.text
        assert resp_norm.json()["task_id"] == "http-normal"
        assert resp_norm.json()["dispatch_nonce"]
        norm_ev = [e for e in q.get_exec_state("http-normal")["events"] if e["event"] == "dispatched"]
        assert len(norm_ev) == 1 and "reasoning_effort" not in norm_ev[0]

        q.enqueue(_impl(
            "http-bare-esc",
            failure_rca=_rca("Escalate codex to gpt-5.3-codex."),
            model_escalation={"codex": "gpt-5.3-codex"},
        ))
        resp_bare = client.get(
            "/tasks/next", params={"role": "implementer", "agent": "codex"}, headers=headers,
        )
        assert resp_bare.status_code == 200, resp_bare.text
        assert resp_bare.json()["task_id"] == "http-bare-esc"
        assert resp_bare.json()["dispatch_nonce"]


def test_mcp_named_pull_holds_valid_effort_and_refuses_corrupted_rows(tmp_db, monkeypatch):
    """MCP get_next_task & get_next_discuss_task enforce the same dispatch invariant."""
    mcp_server = pytest.importorskip("agent_crew.mcp_server")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    q = TaskQueue(tmp_db)
    try:
        mcp = mcp_server.build_mcp_server(tmp_db)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    get_next = mcp._tool_manager._tools["get_next_task"].fn
    get_next_discuss = mcp._tool_manager._tools["get_next_discuss_task"].fn

    # 1. Valid admitted gpt-x@high -> typed hold (needs_human), no nonce/event/payload.
    q.enqueue(_impl(
        "mcp-valid-high",
        failure_rca=_rca("Escalate codex to gpt-x@high."),
        model_escalation={"codex": "gpt-x@high"},
    ))
    out_high = get_next(agent="codex", role="implementer")
    assert out_high["task_id"] == "mcp-valid-high"
    assert out_high["dispatch_refused"] == "invalid_model_escalation:effort_unsupported_channel:api"
    assert out_high["recovered"] is True
    assert out_high["launch_state"] == "not_launched"
    assert "description" not in out_high and "dispatch_nonce" not in out_high
    assert q.get_task_status("mcp-valid-high") == "needs_human"
    assert [e for e in q.get_exec_state("mcp-valid-high")["events"] if e["event"] == "dispatched"] == []
    assert _count_dispatch_nonces(tmp_db) == 0

    # 2. Corrupted gpt-x@ultra -> failed closed, no nonce/event.
    q.enqueue(_impl("mcp-corrupt-ultra"))
    _corrupt_escalation(tmp_db, "mcp-corrupt-ultra", {"codex": "gpt-x@ultra"})
    out_ultra = get_next(agent="codex", role="implementer")
    assert out_ultra["dispatch_refused"] == "invalid_model_escalation:effort"
    assert out_ultra["recovered"] is True
    assert "description" not in out_ultra and "dispatch_nonce" not in out_ultra
    assert q.get_task_status("mcp-corrupt-ultra") == "failed"
    assert [e for e in q.get_exec_state("mcp-corrupt-ultra")["events"] if e["event"] == "dispatched"] == []
    assert _count_dispatch_nonces(tmp_db) == 0

    # 3. Corrupted unsupported family gemini: m@high -> failed closed, no nonce/event.
    q.enqueue(_impl("mcp-corrupt-family"))
    _corrupt_escalation(tmp_db, "mcp-corrupt-family", {"gemini": "m@high"})
    out_fam = get_next(agent="codex", role="implementer")
    assert out_fam["dispatch_refused"] == "invalid_model_escalation:effort_unsupported:gemini"
    assert q.get_task_status("mcp-corrupt-family") == "failed"
    assert _count_dispatch_nonces(tmp_db) == 0

    # 4. MCP discuss pull with corrupted row -> failed closed, no nonce/event.
    q.enqueue(TaskRequest(
        task_id="mcp-discuss-corrupt",
        task_type="discuss",
        description="discuss",
        branch="main",
        project="p",
        context={"agent": "codex"},
    ))
    _corrupt_escalation(tmp_db, "mcp-discuss-corrupt", {"codex": "gpt-x@ultra"})
    out_disc = get_next_discuss(agent="codex")
    assert out_disc["dispatch_refused"] == "invalid_model_escalation:effort"
    assert out_disc["recovered"] is True
    assert q.get_task_status("mcp-discuss-corrupt") == "failed"
    assert _count_dispatch_nonces(tmp_db) == 0

    # 5. Normal bare task & bare model_escalation still deliver via MCP.
    q.enqueue(_impl(
        "mcp-bare-esc",
        failure_rca=_rca("Escalate codex to gpt-5.3-codex."),
        model_escalation={"codex": "gpt-5.3-codex"},
    ))
    out_bare = get_next(agent="codex", role="implementer")
    assert out_bare["task_id"] == "mcp-bare-esc"
    assert out_bare["dispatch_nonce"]
    assert "dispatch_refused" not in out_bare


def test_queue_record_dispatch_validates_effort_and_channel_before_nonce(tmp_db, monkeypatch):
    """TaskQueue.record_dispatch itself enforces the invariant before nonce mint,
    even when raise_on_error=False."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    q = TaskQueue(tmp_db)

    # 1. Corrupted gpt-x@ultra refused on direct record_dispatch (even raise_on_error=False).
    q.enqueue(_impl("rd-ultra"))
    _corrupt_escalation(tmp_db, "rd-ultra", {"codex": "gpt-x@ultra"})
    with pytest.raises(LineageHumanGateError) as exc_u:
        q.record_dispatch("rd-ultra", channel="codex_exec", agent="codex", target="pid:1")
    assert exc_u.value.reason == "invalid_model_escalation:effort"
    assert [e for e in q.get_exec_state("rd-ultra")["events"] if e["event"] == "dispatched"] == []
    assert _count_dispatch_nonces(tmp_db) == 0

    # 2. Corrupted unsupported family refused on direct record_dispatch.
    q.enqueue(_impl("rd-fam"))
    _corrupt_escalation(tmp_db, "rd-fam", {"gemini": "m@high"})
    with pytest.raises(LineageHumanGateError) as exc_f:
        q.record_dispatch("rd-fam", channel="claude_cloud", agent="claude_cloud", target="pending")
    assert exc_f.value.reason == "invalid_model_escalation:effort_unsupported:gemini"
    assert [e for e in q.get_exec_state("rd-fam")["events"] if e["event"] == "dispatched"] == []
    assert _count_dispatch_nonces(tmp_db) == 0

    # 3. Valid gpt-x@high refused on unsupported channels (api / tmux_pane / unnamed).
    q.enqueue(_impl(
        "rd-valid-high",
        failure_rca=_rca("Escalate codex to gpt-x@high."),
        model_escalation={"codex": "gpt-x@high"},
    ))
    for ch, ag in (("api", "codex"), ("tmux_pane", "codex"), ("api", None)):
        with pytest.raises(LineageHumanGateError) as exc_ch:
            q.record_dispatch("rd-valid-high", channel=ch, agent=ag, target="t")
        assert exc_ch.value.reason == f"invalid_model_escalation:effort_unsupported_channel:{ch}"
    assert [e for e in q.get_exec_state("rd-valid-high")["events"] if e["event"] == "dispatched"] == []
    assert _count_dispatch_nonces(tmp_db) == 0

    # 4. Mismatched caller reasoning_effort on codex_exec refused.
    with pytest.raises(LineageHumanGateError) as exc_mm:
        q.record_dispatch(
            "rd-valid-high", channel="codex_exec", agent="codex", target="pid:1",
            reasoning_effort="low",
        )
    assert exc_mm.value.reason == "invalid_model_escalation:effort"
    assert _count_dispatch_nonces(tmp_db) == 0

    # 5. Alternate executor claiming Codex reasoning_effort refused.
    with pytest.raises(LineageHumanGateError) as exc_alt:
        q.record_dispatch(
            "rd-valid-high", channel="claude_p", agent="claude", target="pid:1",
            reasoning_effort="high",
        )
    assert exc_alt.value.reason == "invalid_model_escalation:effort_unsupported:claude"
    assert _count_dispatch_nonces(tmp_db) == 0

    # 6. Supported codex_exec resolves and binds reasoning_effort="high" even if omitted.
    nonce = q.record_dispatch("rd-valid-high", channel="codex_exec", agent="codex", target="pid:1")
    assert nonce
    dispatched = [e for e in q.get_exec_state("rd-valid-high")["events"] if e["event"] == "dispatched"]
    assert len(dispatched) == 1
    assert dispatched[0]["reasoning_effort"] == "high"

    # 7. Alternate executor (claude_p) without reasoning_effort succeeds and omits effort.
    q.enqueue(_impl(
        "rd-alt-ok",
        failure_rca=_rca("Escalate codex to gpt-x@high."),
        model_escalation={"codex": "gpt-x@high"},
    ))
    nonce_alt = q.record_dispatch("rd-alt-ok", channel="claude_p", agent="claude", target="pid:2")
    assert nonce_alt
    dispatched_alt = [e for e in q.get_exec_state("rd-alt-ok")["events"] if e["event"] == "dispatched"]
    assert len(dispatched_alt) == 1
    assert "reasoning_effort" not in dispatched_alt[0]


def test_headless_absent_codex_override_worktree_holds_without_losing_effort(
    tmp_path, monkeypatch, unused_tcp_port
):
    """When agent_override='codex' with a Codex @effort has no Codex worktree,
    headless dispatch must hold instead of silently falling back to Claude,
    while normal no-@ tasks preserve existing fallback behavior."""
    claude_wt = tmp_path / "claude"
    claude_wt.mkdir()
    (claude_wt / ".git").mkdir()
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({
        "worktrees": {"claude": str(claude_wt)},
        "role_agents": {"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
    }))
    db_path = str(tmp_path / "tasks.db")
    spawned: list[list[str]] = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))

        class Process:
            pid = 4242
            returncode = 0

            async def communicate(self):
                return b"", b""

            async def wait(self):
                return 0

        return Process()

    monkeypatch.delenv("AGENT_CREW_CLAUDE_MODEL", raising=False)
    monkeypatch.delenv("AGENT_CREW_CODEX_MODEL", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(server, "_resolve_pr_head_branch", lambda *_a, **_kw: "agent/1272")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *_a, **_kw: "")

    app = server.create_app(
        db_path=db_path,
        state_path=str(state_path),
        pane_map={},
        port=unused_tcp_port,
        project="p",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    with TestClient(app):
        q = TaskQueue(db_path)

        # 1. Explicit Codex override with @high and absent Codex worktree -> held, no Claude launch.
        effort_task = _impl(
            "absent-wt-high",
            agent_override="codex",
            failure_rca=_rca("Escalate codex to gpt-x@high."),
            model_escalation={"codex": "gpt-x@high"},
        )
        assert app.state.resolve_dispatch_target(effort_task, "implementer") == ("codex", None)
        q.enqueue(effort_task)
        claimed = q.dequeue(agent="codex", role="implementer")
        assert claimed is not None
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

        assert spawned == []
        assert q.get_task_status("absent-wt-high") == "needs_human"
        assert q.get_attribution("absent-wt-high") is None
        assert [e for e in q.get_exec_state("absent-wt-high")["events"] if e["event"] == "dispatched"] == []
        assert _count_dispatch_nonces(db_path) == 0
        res = q.get_result("absent-wt-high")
        assert res is not None
        assert res.error_info["reason"] == "invalid_model_escalation:effort_worktree_absent"
        assert res.error_info["provider_launched"] is False

        # 2. Authorized provider fallback (dispatch_agent='claude') succeeds with distinct
        #    Claude attribution and never claims Codex model or reasoning_effort.
        fallback_task = _impl(
            "auth-fallback-claude",
            agent_override="codex",
            failure_rca=_rca("Escalate codex to gpt-x@high."),
            model_escalation={"codex": "gpt-x@high"},
        )
        q.enqueue(fallback_task)
        claimed_fb = q.dequeue(agent="codex", role="implementer")
        assert claimed_fb is not None
        asyncio.run(app.state.dispatch_task(claimed_fb, "implementer", dispatch_agent="claude"))

        assert len(spawned) == 1
        assert spawned[0][:2] == ["claude", "-p"]
        assert "-c" not in spawned[0]
        assert "gpt-x" not in spawned[0]
        _assert_effort_readback(q, "auth-fallback-claude", spawned[0])
        attr_fb = q.get_attribution("auth-fallback-claude")
        assert attr_fb is not None
        assert attr_fb["agent"] == "claude"
        assert attr_fb["model"] == ""
        fb_dispatched = [
            e for e in q.get_exec_state("auth-fallback-claude")["events"] if e["event"] == "dispatched"
        ]
        assert len(fb_dispatched) == 1
        assert fb_dispatched[0]["agent"] == "claude"
        assert "reasoning_effort" not in fb_dispatched[0]

        # 3. Control: normal no-@ task with absent Codex override worktree preserves
        #    existing fallback behavior to role default Claude.
        normal_task = _impl("absent-wt-normal", agent_override="codex")
        assert app.state.resolve_dispatch_target(normal_task, "implementer") == ("claude", str(claude_wt))
        q.enqueue(normal_task)
        claimed_norm = q.dequeue(agent="codex", role="implementer")
        assert claimed_norm is not None
        asyncio.run(app.state.dispatch_task(claimed_norm, "implementer"))
        assert len(spawned) == 2
        assert spawned[1][:2] == ["claude", "-p"]


def test_script_tester_refuses_corrupted_escalation_without_nonce_or_run(
    tmp_path, monkeypatch, unused_tcp_port
):
    """Script tester is not a provider invocation, yet must still fail closed on
    corrupted model_escalation rows before nonce mint or test execution."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").mkdir()
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({
        "worktrees": {"claude": str(wt)},
        "role_agents": {"implementer": "claude", "reviewer": "chatgpt", "tester": "script"},
    }))
    db_path = str(tmp_path / "tasks.db")
    ran = []

    monkeypatch.setattr(
        server._script_tester, "run_script_test",
        lambda *_a, **_kw: ran.append(True),
    )
    app = server.create_app(
        db_path=db_path,
        state_path=str(state_path),
        pane_map={},
        port=unused_tcp_port,
        project="p",
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    with TestClient(app):
        q = TaskQueue(db_path)
        q.enqueue(TaskRequest(
            task_id="script-corrupt",
            task_type="test",
            description="run tests",
            branch="agent/1272",
            project="p",
            pr_number=12,
            context={"risk_tier": 1, "repo": REPO, "pr_number": 12},
        ))
        _corrupt_escalation(db_path, "script-corrupt", {"codex": "gpt-x@ultra"})
        claimed = q.dequeue(agent=server._script_tester.SCRIPT_TESTER, role="tester")
        assert claimed is not None
        asyncio.run(app.state.dispatch_task(claimed, "tester"))

        assert ran == []
        assert q.get_task_status("script-corrupt") == "failed"
        assert [e for e in q.get_exec_state("script-corrupt")["events"] if e["event"] == "dispatched"] == []
        assert _count_dispatch_nonces(db_path) == 0
        res = q.get_result("script-corrupt")
        assert res is not None
        assert res.error_info["reason"] == "invalid_model_escalation:effort"
        assert res.error_info["provider_launched"] is False


def _pin(value):
    return {"model_escalation": {"codex": value},
            "failure_rca": _rca(f"Escalate to {value}.")}


@pytest.mark.parametrize("before,after", [
    ("gpt-x", "gpt-x@high"),
    ("gpt-x@high", "gpt-x"),
    ("gpt-x@high", "gpt-y@high"),
    (None, "gpt-x"),
])
def test_headless_dispatch_rejects_pin_drift(tmp_path, monkeypatch, unused_tcp_port, before, after):
    original = TaskQueue.record_dispatch

    def race(queue, task_id, **kwargs):
        queue.patch_context(task_id, _pin(after))
        return original(queue, task_id, **kwargs)

    monkeypatch.setattr(TaskQueue, "record_dispatch", race)
    spawned, queue, events, _ = _run_codex_dispatches(
        tmp_path, monkeypatch, unused_tcp_port,
        tasks=[_impl("drift", **(_pin(before) if before else {}))])
    assert not spawned
    assert _count_dispatch_nonces(queue._db_path) == 0
    assert not any(e["event"] == "dispatched" for e in queue.get_exec_state("drift")["events"])
    assert not any(e["event_type"] == "task_started" for e in events)
    error = queue.get_result("drift").error_info
    assert error["reason"].startswith("invalid_model_escalation:")
    assert error["provider_launched"] is False


@pytest.mark.parametrize("kwargs", [
    {"reasoning_effort": ""},
    {"expected_model": ""},
    {"expected_model": "gpt-y", "reasoning_effort": "high"},
    {"context_patch": _pin("gpt-y@high")},
    {"context_patch": {"failure_rca": None}},
    {"context_patch": {"technical_extra_round": {"failure_rca": {}}}},
])
def test_dispatch_rejects_pair_mismatch_or_authority_patch(tmp_db, kwargs):
    queue = TaskQueue(tmp_db)
    queue.enqueue(_impl("patch", **_pin("gpt-x@high")))
    with pytest.raises(LineageHumanGateError):
        queue.record_dispatch("patch", agent="codex", channel="codex_exec", **kwargs)
    assert _count_dispatch_nonces(tmp_db) == 0
    assert not any(e["event"] == "dispatched" for e in queue.get_exec_state("patch")["events"])
    assert queue.get_task_context("patch")["model_escalation"] == {"codex": "gpt-x@high"}


def test_headless_rechecks_before_attribution(tmp_path, monkeypatch, unused_tcp_port):
    original = TaskQueue.record_attribution

    def race(queue, **kwargs):
        queue.patch_context(kwargs["task_id"], _pin("gpt-y@high"))
        return original(queue, **kwargs)

    monkeypatch.setattr(TaskQueue, "record_attribution", race)
    spawned, queue, _, _ = _run_codex_dispatches(
        tmp_path, monkeypatch, unused_tcp_port, tasks=[_impl("prep", **_pin("gpt-x@high"))])
    assert not spawned
    assert queue.get_attribution("prep") is None
    assert queue.get_result("prep").error_info["reason"] == "invalid_model_escalation:changed"
    assert _count_dispatch_nonces(queue.db_path) == 0


def test_shadow_rechecks_rca_with_unchanged_pin(tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest(task_id="shadow", task_type="review", description="Review",
                              branch="agent/test", project="p", context=_pin("gpt-x@high")))
    task = queue.dequeue(role="reviewer")
    queue.patch_context("shadow", {"failure_rca": _rca("Use gpt-x@low.")})
    assert not queue.reserve_cloud_shadow_launch("shadow", claimed_context=task.context)
    assert "cloud_shadow_launch_reserved_at" not in queue.get_task_context("shadow")


def test_valid_shadow_precedes_separate_codex_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent_crew import claude_cloud as cloud
    from threading import Event

    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest(
        task_id="comparison", task_type="review", description="Review",
        branch="agent/test", project="agent_crew",
        context={"pr_number": 1273, "reviewed_sha": "a" * 40, "repo": REPO,
                 "implementer_agent": "claude", **_pin("gpt-x@high")}))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", ".02")
    monkeypatch.setenv("AGENT_CREW_CLOUD_ENABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CLOUD_SHADOW", "1")
    monkeypatch.setattr(server, "_WORKTREE_SYNC_DISABLED", True)
    monkeypatch.setattr(server, "_ensure_role_protocol", lambda *a, **kw: True)
    monkeypatch.setattr(cloud, "_validated_cloud_checkout", lambda *a: ("/fixture/claude", REPO))
    monkeypatch.setattr(cloud, "reconcile_shadow_reviews", lambda *a, **kw: None)
    monkeypatch.setattr(cloud, "read_cloud_credit_used", lambda: None)
    launches = []
    spawned = Event()

    def run(argv, **kwargs):
        if "--help" in argv:
            return SimpleNamespace(returncode=0, stdout="  --cloud  Run remotely\n")
        launches.append(("cloud", argv))
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "session_id": "session_abc12345", "url": "https://claude.ai/code/session_abc12345"}))

    async def fake_exec(*cmd, **kwargs):
        launches.append(("local", cmd))
        spawned.set()
        raise OSError("test stops at spawn")

    monkeypatch.setattr(cloud, "_default_run", run)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fake_exec)
    wt = tmp_path / "codex"
    (wt / ".git").mkdir(parents=True)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"project": "agent_crew", "role_agents": {
        "implementer": "claude", "reviewer": "codex", "tester": "script"}}))
    app = server.create_app(queue.db_path, state_path=str(state),
                            worktree_map={"reviewer": str(wt)},
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        assert spawned.wait(10)
    assert [provider for provider, _ in launches] == ["cloud", "local"]
    assert queue.get_attribution("cloud-shadow:comparison")["agent"] == "claude_cloud"
    assert queue.get_attribution("comparison")["agent"] == "codex"
    _assert_effort_readback(queue, "comparison", launches[1][1])
