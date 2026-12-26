"""#1282: deliver agy prompts via the #1026 stdin file and guard oversized argv."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    _lineage_admissions,
    _project_rows,
    superseded_cap_history,
)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    exhausted,
    extra,
    q as q,
    refuse,
    review,
    signed_queue,
)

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


def _force_argv_refusal(monkeypatch):
    # Keep the model routable through the pool gate. Make a real agy flag
    # exceed the test limit independently of how dispatch resolves the model.
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "Gemini 4 Neon (High)")
    flag = "--dangerously-skip-permissions"
    monkeypatch.setattr(server, "_MAX_ARGV_ELEMENT_BYTES", len(os.fsencode(flag)) - 1)
    return flag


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
    oversized_arg = _force_argv_refusal(monkeypatch)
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


HEAD_A = "a" * 40


@pytest.fixture
def argv_queue(q, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    return q


def _fail_argv_refused(queue: TaskQueue, task_id: str, *, dispatcher=True, **flags) -> None:
    claimed = queue.dequeue()
    assert claimed is not None and claimed.task_id == task_id
    queue.record_dispatch(task_id, channel="gemini_cli", agent="gemini",
                          target="gemini:pending", lease_owner="gemini:pending",
                          raise_on_error=True)
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status="failed",
            summary=f"prompt_too_large_for_argv (size=200000, limit={server._MAX_ARGV_ELEMENT_BYTES})",
            error_info={
                "reason": "prompt_too_large_for_argv",
                "final": True,
                "size": 200_000,
                "limit": server._MAX_ARGV_ELEMENT_BYTES,
                "provider": "gemini",
                "launch_state": "not_launched",
                "provider_launched": False,
                "not_run": True,
                "kind": "config_error",
                **flags,
            },
        ),
        expected_status="in_progress",
        dispatcher_failed=dispatcher,
    )


def _lineage_cap_state(queue: TaskQueue, project: str = "agent_crew", root: str = "root"):
    conn = queue._connect()
    try:
        admissions = _lineage_admissions(conn, {root})
        parsed = _project_rows(conn, project)
        by_id = {row["task_id"]: (row, row_ctx) for row, row_ctx, *_ in parsed}
        history, _ = superseded_cap_history(conn, parsed, by_id, {root})
        return admissions, history
    finally:
        conn.close()


def _admitted_event_rows(queue: TaskQueue, root: str = "root") -> list[tuple[int, dict]]:
    conn = queue._connect()
    try:
        rows = conn.execute(
            "SELECT event_id, fields FROM task_exec_events "
            "WHERE task_id=? AND event='lineage_extra_round_admitted' ORDER BY event_id",
            (root,),
        ).fetchall()
        return [(row["event_id"], json.loads(row["fields"])) for row in rows]
    finally:
        conn.close()


def test_argv_refused_extra_round_releases_admission_and_grants_same_finding_replacement(argv_queue):
    q = argv_queue
    assert q.enqueue(extra("extra1")) == "extra1"
    events_before = _admitted_event_rows(q)
    assert len(events_before) == 1
    first_event_id, first_fields = events_before[0]
    assert first_fields["admitted_task_id"] == "extra1"

    admissions, history = _lineage_cap_state(q)
    assert [a["admitted_task_id"] for a in admissions] == ["extra1"]
    assert history["extra_rounds"] == 1

    _fail_argv_refused(q, "extra1")

    # _lineage_admissions and superseded_cap_history treat the unlaunched refusal as released.
    admissions, history = _lineage_cap_state(q)
    assert admissions == []
    assert history["extra_rounds"] == 0

    # Reusing the refused task_id is still blocked; replacement must be a distinct attempt.
    with pytest.raises(LineageHumanGateError, match="released_task_id_requires_distinct_attempt"):
        q.enqueue(extra("extra1"))

    # A same-finding replacement is granted and records replaces_admission_event_id.
    assert q.enqueue(extra("extra1-replacement")) == "extra1-replacement"
    events_after = _admitted_event_rows(q)
    assert len(events_after) == 2
    assert events_after[-1][1]["admitted_task_id"] == "extra1-replacement"
    assert events_after[-1][1]["replaces_admission_event_id"] == first_event_id

    admissions, history = _lineage_cap_state(q)
    assert [a["admitted_task_id"] for a in admissions] == ["extra1-replacement"]
    assert history["extra_rounds"] == 1

    # Once replaced, the review is spent again and cannot admit a duplicate.
    err = denied(q, extra("extra1-dup"), "review_already_used")
    assert err.admitted_task_id == "extra1-replacement"

    # The refused attempt did not consume a slot from the 2-round lineage budget.
    review(q, "extra1-replacement", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("extra2", "review2", "c222")) == "extra2"
    review(q, "extra2", "review3")
    refuse(q, "review3")
    denied(q, extra("extra3", "review3", "c333"), "extra_rounds_exhausted")


def test_argv_refused_extra_round_denies_different_finding_replacement(argv_queue):
    q = argv_queue
    assert q.enqueue(extra("extra1", finding="c7207904048")) == "extra1"
    _fail_argv_refused(q, "extra1")

    denied(
        q,
        extra("extra1-wrong-finding", finding="c9999999999"),
        "released_admission_finding_mismatch",
    )
    assert len(_admitted_event_rows(q)) == 1

    # Same-finding replacement remains admissible after the mismatched attempt is rejected.
    assert q.enqueue(extra("extra1-same-finding", finding="c7207904048")) == "extra1-same-finding"


@pytest.mark.parametrize(
    "error_info",
    [
        pytest.param(
            {"reason": "dispatcher_exception", "final": True, "provider_launched": False, "not_run": True},
            id="dispatcher_exception_unlaunched",
        ),
        pytest.param(
            {"reason": "provider_error", "final": True, "provider_launched": True},
            id="provider_error_launched",
        ),
        pytest.param(
            {"reason": "config_error", "final": True, "provider_launched": False},
            id="config_error_unlaunched",
        ),
        pytest.param(
            {"reason": "prompt_too_large_for_argv", "final": True, "provider_launched": True},
            id="argv_reason_but_provider_launched",
        ),
        pytest.param(
            {"reason": "prompt_too_large_for_argv", "final": True},
            id="argv_reason_missing_provider_launched",
        ),
    ],
)
def test_non_argv_refusal_failure_still_counts_against_extra_round_admission(q, error_info):
    exhausted(q)
    assert q.enqueue(extra("extra1")) == "extra1"
    claimed = q.dequeue()
    assert claimed is not None and claimed.task_id == "extra1"
    q.submit_result(
        "extra1",
        TaskResult(task_id="extra1", status="failed", summary="failed", error_info=error_info),
        expected_status="in_progress",
        dispatcher_failed=True,
    )

    admissions, history = _lineage_cap_state(q)
    assert [a["admitted_task_id"] for a in admissions] == ["extra1"]
    assert history["extra_rounds"] == 1

    err = denied(q, extra("extra1-replacement"), "review_already_used")
    assert err.admitted_task_id == "extra1"


@pytest.mark.parametrize("scenario", ["guard", "e2big", "retry_e2big"])
def test_dispatched_argv_guard_refusal_releases_only_unspent_admission(
    argv_queue, tmp_path, monkeypatch, unused_tcp_port, scenario
):
    retry = scenario == "retry_e2big"
    q = argv_queue
    assert q.enqueue(extra("xr1", fix_round=1)) == "xr1"
    if retry:
        assert q.dequeue(role="implementer").task_id == "xr1"
        reservation = q.record_dispatch("xr1", channel="gemini_cli", agent="gemini", reserve_target=True)
        q.bind_dispatch_target("xr1", reservation=reservation, target="pid:12345", lease_owner="gemini:pid:12345")
        assert q.start_execution("xr1", reservation.nonce)["go"]
        q.patch_context("xr1", {"transient_retry_attempt": 1})
        q.requeue("xr1")

    wt = tmp_path / "wt"
    wt.mkdir(exist_ok=True)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "gemini", "reviewer": "claude", "tester": "script"},
        "worktrees": {"gemini": str(wt)},
    }))
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "3600")
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **k: SMALL_MESSAGE)
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **k: "a" * 40)
    if scenario == "guard":
        _force_argv_refusal(monkeypatch)

    async def fail_if_spawned(*args, **kwargs):
        if scenario != "guard":
            raise OSError(errno.E2BIG, "Argument list too long")
        raise AssertionError("subprocess must not spawn when argv exceeds the limit")

    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", fail_if_spawned)
    app = server.create_app(
        db_path=q.db_path,
        state_path=str(state),
        project="agent_crew",
        port=unused_tcp_port,
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda _msg: True,
    )
    claimed = q.dequeue(role="implementer")
    assert claimed is not None and claimed.task_id == "xr1"
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    stored = q.get_task("xr1")
    assert stored is not None and stored.status == "failed"
    assert stored.error_info["reason"] == "prompt_too_large_for_argv"
    assert stored.error_info["provider_launched"] is False

    if retry:
        assert q.get_dispatch_attempt("xr1")[0] == 2
        _assert_spent(q)
        # A signed exception still spends a second round and remains single use.
        from tests.unit.test_issue_1296_successor_identity import BINDING, named

        signed = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
        assert signed.enqueue(named()) == "rep"
        assert _lineage_cap_state(signed)[1]["extra_rounds"] == 2
        denied(q, extra("another", replaces_task_id="xr1"), "replaces_task_id_already_used")
        return
    _assert_counts(q, 0)
    q = TaskQueue(q.db_path)
    _assert_counts(q, 0)
    denied(
        q,
        extra("extra1-wrong-finding", finding="c9999999999"),
        "released_admission_finding_mismatch",
    )
    assert q.enqueue(extra("extra1-replacement")) == "extra1-replacement"


def _assert_counts(queue, expected):
    admissions, history = _lineage_cap_state(queue)
    assert (history["fix_rounds"], history["extra_rounds"]) == (expected, expected)
    assert len(admissions) == expected


def _assert_spent(queue):
    for current in (queue, TaskQueue(queue.db_path)):
        _assert_counts(current, 1)
        denied(current, extra("plain"), "review_already_used")


@pytest.mark.parametrize("case", [
    "moved", "unknown_live", "unstamped", "conflicting_pr", "missing_pr",
    "missing_repo", "other_repo", "other_pr",
])
def test_implicit_argv_transfer_requires_verified_identity(argv_queue, monkeypatch, case):
    q = argv_queue
    if case == "unstamped":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
    q.enqueue(extra("xr1", fix_round=1))
    _fail_argv_refused(q, "xr1")
    live = {"moved": "b" * 40, "unknown_live": ""}.get(case, HEAD_A)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: live)
    edits = {
        "conflicting_pr": "pr_number=2222",
        "missing_pr": "pr_number=NULL, context=json_remove(context,'$.pr_number')",
        "missing_repo": "context=json_remove(context,'$.repo')",
        "other_repo": "context=json_set(context,'$.repo','other/repo')",
    }
    if case in edits:
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET " + edits[case] + " WHERE task_id='xr1'")
    q = TaskQueue(q.db_path)
    _assert_counts(q, 0)
    denied(q, extra("plain", pr_number=2222 if case == "other_pr" else 1090))
    assert len(_admitted_event_rows(q)) == 1
    _assert_counts(q, 0)


def test_implicit_argv_transfer_has_one_winner_after_restart(argv_queue):
    argv_queue.enqueue(extra("xr1", fix_round=1))
    _fail_argv_refused(argv_queue, "xr1")
    q = TaskQueue(argv_queue.db_path)

    def attempt(name):
        try:
            return TaskQueue(q.db_path).enqueue(extra(name, fix_round=1))
        except LineageHumanGateError as exc:
            assert exc.reason == "review_already_used"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ("left", "right")))
    assert results.count(None) == 1
    first, second = _admitted_event_rows(q)
    assert second[1]["replaces_admission_event_id"] == first[0]
    assert second[1]["admitted_task_id"] in results
    _assert_spent(q)


@pytest.mark.parametrize("case", [
    "worker", "numeric_false", "numeric_true", "launched", "started", "late_result",
    "commit", "pid", "missing_dispatch", "missing_failure", "wrong_attempt",
    "used_nonce", "delivered",
])
def test_argv_release_requires_dispatcher_proof_and_no_work(argv_queue, case):
    q = argv_queue
    q.enqueue(extra("extra1", fix_round=1))
    flags = {
        "numeric_false": {"provider_launched": 0},
        "numeric_true": {"not_run": 1},
        "launched": {"launch_state": "launched"},
    }
    _fail_argv_refused(q, "extra1", dispatcher=case != "worker", **flags.get(case, {}))
    if case in ("started", "late_result"):
        q.record_exec_event("extra1", case)
    elif case == "commit":
        q.patch_context("extra1", {"commit_sha": HEAD_A})
    elif case == "pid":
        # Simulate inconsistent historical evidence. Ended leases cannot be rebound.
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET dispatch_target='pid:12345' WHERE task_id='extra1'")
    elif case == "delivered":
        q.patch_context("extra1", {"memory_delivery": {"state": "delivered"}})
    elif case == "used_nonce":
        with q._connect() as conn:
            assert conn.execute(
                "UPDATE dispatch_nonces SET used_at='spent' WHERE receipt_id="
                "(SELECT receipt_id FROM tasks WHERE task_id='extra1')").rowcount == 1
    elif case == "wrong_attempt":
        with q._connect() as conn:
            assert conn.execute(
                "UPDATE task_exec_events SET fields=json_set(fields,'$.argv_refusal_attempt',2) "
                "WHERE task_id='extra1' AND event='dispatcher_failed'").rowcount == 1
    elif case in ("missing_dispatch", "missing_failure"):
        event = "dispatched" if case == "missing_dispatch" else "dispatcher_failed"
        with q._connect() as conn:
            conn.execute("DELETE FROM task_exec_events WHERE task_id='extra1' AND event=?", (event,))
    _assert_spent(q)
