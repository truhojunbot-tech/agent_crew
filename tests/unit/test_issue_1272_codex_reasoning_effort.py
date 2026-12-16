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


def test_corrective_strategy_must_name_full_model_at_effort(tmp_db, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    bare_only_rca = _rca("Escalate codex to gpt-x for deeper analysis.")
    full_rca = _rca("Escalate codex to gpt-x@high for deeper analysis.")

    # Naming only bare model is refused
    bad = _post(
        tmp_db,
        _http_payload(
            "bare-strategy",
            model_escalation={"codex": "gpt-x@high"},
            failure_rca=bare_only_rca,
        ),
    )
    assert bad.status_code == 422
    assert bad.json()["detail"] == "invalid_model_escalation:not_in_corrective_strategy"

    # Naming full model@effort is admitted
    good = _post(
        tmp_db,
        _http_payload(
            "full-strategy",
            model_escalation={"codex": "gpt-x@high"},
            failure_rca=full_rca,
        ),
    )
    assert good.status_code == 201, good.text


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
