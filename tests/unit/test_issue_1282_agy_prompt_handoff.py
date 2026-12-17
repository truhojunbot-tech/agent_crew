"""#1282: deliver agy prompts via the #1026 stdin file and guard oversized argv."""
import asyncio
import errno
import json
import os
import stat
import sys

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.lineage_human_gate import _project_rows, superseded_cap_history
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

LARGE_MESSAGE = (
    "Full agy prompt header\n"
    + "large task payload 日本語 0123456789\n" * 7000
    + "END_MARKER_1282\n"
)
SMALL_MESSAGE = "Small agy prompt: reply OK\nEND_SMALL_1282\n"


def _setup_cli_dispatch(
    tmp_path,
    monkeypatch,
    unused_tcp_port,
    *,
    agent: str,
    binary_name: str,
    message: str,
    task_id: str = "t1282",
    task_type: str = "implement",
    role: str = "implementer",
    project: str = "athena",
    context: dict | None = None,
    extra_tasks: list[tuple[TaskRequest, TaskResult | None]] | None = None,
    notify_fn=None,
):
    wt = tmp_path / "wt"
    wt.mkdir(exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    capture = tmp_path / "capture.json"
    db = str(tmp_path / "tasks.db")
    binary = bin_dir / binary_name
    binary.write_text(f"""#!{sys.executable}
import json, os, stat, sys, sqlite3
from pathlib import Path
CAPTURE = Path({str(capture)!r})
DB = {db!r}
st = os.fstat(0)
data = sys.stdin.buffer.read().decode("utf-8")
CAPTURE.write_text(json.dumps({{
    "argv": sys.argv,
    "stdin": data,
    "path": os.readlink("/proc/self/fd/0"),
    "mode": stat.S_IMODE(st.st_mode),
}}))
with sqlite3.connect(DB) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", ({task_id!r},))
print('{{"event":"result","result":{{"status":"SUCCESS","num_turns":1}}}}', flush=True)
""")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "3600")
    monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL", raising=False)
    state = tmp_path / "state.json"
    other_reviewer = "claude" if agent != "claude" else "codex"
    state.write_text(json.dumps({
        "role_agents": {
            "implementer": agent if role == "implementer" else "codex",
            "reviewer": agent if role == "reviewer" else other_reviewer,
            "tester": "script",
        },
        "worktrees": {agent: str(wt)},
    }))
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **k: message)
    app = server.create_app(
        db_path=db,
        state_path=str(state),
        project=project,
        port=unused_tcp_port,
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=notify_fn,
    )
    queue = TaskQueue(db)
    for req, res in extra_tasks or []:
        queue.enqueue(req)
        if res is not None:
            queue.dequeue(role="implementer" if req.task_type == "implement" else "reviewer")
            queue.submit_result(req.task_id, res)
    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type=task_type,
        description="issue 1282 prompt handoff",
        branch="agent/1282-test",
        project=project,
        context=context or {},
    ))
    task = queue.dequeue(role=role)
    assert task is not None and task.task_id == task_id
    return app, queue, task, capture, tmp_path / "dispatch_prompts"


@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_gemini_large_prompt_delivers_full_bytes_via_stdin_file(
    tmp_path, monkeypatch, unused_tcp_port, agent
):
    assert len(LARGE_MESSAGE.encode("utf-8")) > 200_000
    app, queue, task, capture, prompt_dir = _setup_cli_dispatch(
        tmp_path, monkeypatch, unused_tcp_port,
        agent=agent, binary_name="agy", message=LARGE_MESSAGE,
        task_id=f"large-{agent}",
    )
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, "implementer"))

    stored = queue.get_task(task.task_id)
    assert capture.exists(), (
        f"agy never spawned (status={stored.status}, error_info={stored.error_info})"
    )
    recorded = json.loads(capture.read_text())
    assert recorded["stdin"] == LARGE_MESSAGE
    assert recorded["stdin"].endswith("END_MARKER_1282\n")
    assert os.path.basename(recorded["argv"][0]) == "agy"
    assert "-p" not in recorded["argv"]
    assert all(len(arg.encode("utf-8")) < 128 * 1024 for arg in recorded["argv"])
    assert LARGE_MESSAGE not in recorded["argv"]
    assert "--dangerously-skip-permissions" in recorded["argv"]
    assert recorded["argv"][recorded["argv"].index("--output-format") + 1] == "stream-json"
    assert recorded["mode"] == 0o600
    assert recorded["path"].startswith(str(prompt_dir) + os.sep)
    assert not os.path.exists(recorded["path"])
    assert stored.status == "completed"
    delivery = queue.get_task_context(task.task_id)["memory_delivery"]
    assert delivery["transport"] == "stdin_file"
    assert delivery["state"] == "delivered"


def test_gemini_small_prompt_works_as_before(tmp_path, monkeypatch, unused_tcp_port):
    app, queue, task, capture, prompt_dir = _setup_cli_dispatch(
        tmp_path, monkeypatch, unused_tcp_port,
        agent="gemini", binary_name="agy", message=SMALL_MESSAGE,
        task_id="small-gemini",
    )
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, "implementer"))

    assert capture.exists(), "agy never spawned for small prompt"
    recorded = json.loads(capture.read_text())
    assert recorded["stdin"] == SMALL_MESSAGE
    assert os.path.basename(recorded["argv"][0]) == "agy"
    assert "-p" not in recorded["argv"]
    assert SMALL_MESSAGE not in recorded["argv"]
    assert recorded["mode"] == 0o600
    assert recorded["path"].startswith(str(prompt_dir) + os.sep)
    assert not os.path.exists(recorded["path"])
    assert queue.get_task("small-gemini").status == "completed"


def test_argv_size_guard_typed_refusal_one_notice_no_slot_consumed(
    tmp_path, monkeypatch, unused_tcp_port
):
    notices: list[str] = []
    spawn_calls: list[tuple] = []

    def record_notice(msg: str) -> bool:
        notices.append(msg)
        return True

    async def fail_if_spawned(*args, **kwargs):
        spawn_calls.append(args)
        raise AssertionError("subprocess must not spawn when argv exceeds the limit")

    root_req = TaskRequest(
        task_id="root-1282",
        task_type="implement",
        description="root",
        branch="agent/1282-test",
        project="athena",
        context={"repo": "truhojunbot-tech/agent_crew", "issue": 1282, "risk_tier": 2},
    )
    root_res = TaskResult(
        task_id="root-1282",
        status="completed",
        summary="done",
        branch="agent/1282-test",
        commit="a" * 40,
        pr_number=42,
    )
    rev_req = TaskRequest(
        task_id="rev-1282",
        task_type="review",
        description="review",
        branch="agent/1282-test",
        project="athena",
        context={
            "prev_task_id": "root-1282",
            "lineage_root_task_id": "root-1282",
            "repo": "truhojunbot-tech/agent_crew",
            "issue": 1282,
            "pr_number": 42,
            "reviewed_sha": "a" * 40,
            "risk_tier": 2,
        },
    )
    rev_res = TaskResult(
        task_id="rev-1282",
        status="completed",
        summary="needs fix",
        verdict="request_changes",
        findings=["fix bug"],
        pr_number=42,
    )
    oversized_arg = "m" * 200_000
    app, queue, task, capture, _ = _setup_cli_dispatch(
        tmp_path, monkeypatch, unused_tcp_port,
        agent="gemini", binary_name="agy", message=SMALL_MESSAGE,
        task_id="fix-rev-1282-r1",
        context={
            "prev_task_id": "rev-1282",
            "lineage_root_task_id": "root-1282",
            "fix_round": 1,
            "repo": "truhojunbot-tech/agent_crew",
            "issue": 1282,
            "pr_number": 42,
            "reviewed_sha": "a" * 40,
            "risk_tier": 2,
        },
        extra_tasks=[(root_req, root_res), (rev_req, rev_res)],
        notify_fn=record_notice,
    )
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(server, "_resolve_gemini_model", lambda: oversized_arg)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fail_if_spawned)

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, "implementer"))

    assert spawn_calls == []
    assert not capture.exists()
    stored = queue.get_task("fix-rev-1282-r1")
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_info["reason"] == "prompt_too_large_for_argv"
    assert stored.error_info["reason"] != "dispatcher_exception"
    assert stored.error_info["size"] == len(oversized_arg.encode("utf-8"))
    assert stored.error_info["limit"] == server._MAX_ARGV_ELEMENT_BYTES
    assert stored.error_info["provider_launched"] is False
    assert stored.error_info["launch_state"] == "not_launched"
    assert stored.error_info["not_run"] is True
    assert stored.error_info["kind"] == "config_error"

    # Exactly one coordinator notice carrying the typed reason.
    assert len(notices) == 1
    assert "reason_code=prompt_too_large_for_argv" in notices[0]
    assert "dispatcher_exception" not in notices[0]

    # Not counted as a provider attempt.
    attr = queue.get_attribution("fix-rev-1282-r1")
    assert attr is not None
    assert attr["outcome"] == "not_run"
    ctx = queue.get_task_context("fix-rev-1282-r1")
    assert ctx["memory_delivery"]["state"] != "delivered"
    assert ctx.get("retry_attempt", 0) == 0
    assert ctx.get("transient_retry_attempt", 0) == 0

    # No dispatch slot leaked and no fix/successor slot consumed.
    assert "fix-rev-1282-r1" not in app.state.active_dispatch_processes
    assert queue.has_successor("fix-rev-1282-r1") is False
    conn = queue._connect()
    try:
        parsed = _project_rows(conn, "athena")
        by_id = {row["task_id"]: (row, row_ctx) for row, row_ctx, *_ in parsed}
        history, _ = superseded_cap_history(conn, parsed, by_id, {"root-1282"})
    finally:
        conn.close()
    assert history["fix_rounds"] == 0


def test_e2big_oserror_fallback_yields_typed_refusal_not_dispatcher_exception(
    tmp_path, monkeypatch, unused_tcp_port
):
    notices: list[str] = []

    def record_notice(msg: str) -> bool:
        notices.append(msg)
        return True

    async def raise_e2big(*args, **kwargs):
        raise OSError(errno.E2BIG, "Argument list too long")

    app, queue, task, _, prompt_dir = _setup_cli_dispatch(
        tmp_path, monkeypatch, unused_tcp_port,
        agent="gemini", binary_name="agy", message=SMALL_MESSAGE,
        task_id="e2big-fallback",
        notify_fn=record_notice,
    )
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", raise_e2big)

    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, "implementer"))

    stored = queue.get_task("e2big-fallback")
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_info["reason"] == "prompt_too_large_for_argv"
    assert stored.error_info["provider_launched"] is False
    assert stored.error_info["not_run"] is True
    assert len(notices) == 1
    assert "reason_code=prompt_too_large_for_argv" in notices[0]
    assert not (prompt_dir.exists() and list(prompt_dir.iterdir()))


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_claude_and_codex_dispatch_unchanged(tmp_path, monkeypatch, unused_tcp_port, agent):
    app, queue, task, capture, prompt_dir = _setup_cli_dispatch(
        tmp_path, monkeypatch, unused_tcp_port,
        agent=agent, binary_name=agent, message=LARGE_MESSAGE,
        task_id=f"unchanged-{agent}",
    )
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, "implementer"))

    assert capture.exists(), f"{agent} never spawned"
    recorded = json.loads(capture.read_text())
    assert recorded["stdin"] == LARGE_MESSAGE
    assert all(len(arg.encode("utf-8")) < 128 * 1024 for arg in recorded["argv"])
    assert recorded["mode"] == 0o600
    assert recorded["path"].startswith(str(prompt_dir) + os.sep)
    assert not os.path.exists(recorded["path"])
    if agent == "claude":
        assert os.path.basename(recorded["argv"][0]) == "claude"
        assert recorded["argv"][1:3] == ["-p", "--dangerously-skip-permissions"]
    else:
        assert os.path.basename(recorded["argv"][0]) == "codex"
        assert recorded["argv"][1] == "exec"
        assert recorded["argv"][-1] == "-"
    assert queue.get_task(task.task_id).status == "completed"


def test_oversized_argv_element_boundary():
    limit = server._MAX_ARGV_ELEMENT_BYTES
    assert limit == 128 * 1024 - 1
    assert server._oversized_argv_element(["agy", "a" * limit]) is None
    assert server._oversized_argv_element(["agy", "a" * (limit + 1)]) == (limit + 1, limit)
    # Multi-byte UTF-8: fewer chars than limit, but byte length exceeds limit.
    utf8_arg = "日" * (limit // 3 + 1)
    assert len(utf8_arg) < limit
    assert len(utf8_arg.encode("utf-8")) > limit
    assert server._oversized_argv_element(["agy", utf8_arg]) == (
        len(utf8_arg.encode("utf-8")), limit
    )
