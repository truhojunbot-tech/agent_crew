"""#1274: runtime_swap carries restart-safe push/pull leases and fails closed on orphans."""

from io import BytesIO
import json
import os
import sqlite3
import time
from types import SimpleNamespace
import urllib.error

from fastapi.testclient import TestClient
import pytest

import scripts.runtime_swap as swap
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_runtime_swap import _ready_go, _swap_fixture


def _orphan_payload(tasks, *, lease_tracking=True, in_progress=None, listed=None):
    return {
        "lease_tracking": lease_tracking,
        "in_progress": len(tasks) if in_progress is None else in_progress,
        "listed": len(tasks) if listed is None else listed,
        "orphans": sum(1 for row in tasks if row.get("orphan")),
        "older_than": 0.0,
        "tasks": tasks,
    }


def _lease_row(task_id, claim_source, *, task_type="review", idle_s=120.5,
               agent_override="chatgpt", has_dispatcher_lease=False, orphan=False):
    row = {
        "task_id": task_id,
        "task_type": task_type,
        "idle_s": idle_s,
        "agent_override": agent_override,
        "has_dispatcher_lease": has_dispatcher_lease,
        "orphan": orphan,
    }
    if claim_source is not _OMIT:
        row["claim_source"] = claim_source
    return row


_OMIT = object()


def test_require_no_running_work_carries_chatgpt_push_and_other_push_pull_leases():
    tasks = [
        {"task_id": f"rev-{i}", "status": "in_progress", "task_type": "review"}
        for i in range(6, 0, -1)
    ]
    leases = _orphan_payload([
        _lease_row(f"rev-{i}", "chatgpt_push", idle_s=float(i * 1000))
        for i in range(6, 0, -1)
    ])
    carried = swap.require_no_running_work(tasks, leases)
    assert [row["task_id"] for row in carried] == [f"rev-{i}" for i in range(1, 7)]
    assert all(row["claim_source"] == "chatgpt_push" for row in carried)
    assert carried[0]["idle_s"] == 1000.0

    mixed_sources = [
        ("t-cg", "chatgpt_push", "review"),
        ("t-cloud", "cloud_push", "implement"),
        ("t-http", "http_poll", "implement"),
        ("t-mcp", "mcp", "discuss"),
    ]
    mixed_tasks = [
        {"task_id": tid, "status": "in_progress", "task_type": ttype}
        for tid, _, ttype in mixed_sources
    ]
    mixed_leases = _orphan_payload([
        _lease_row(tid, source, task_type=ttype, agent_override=None)
        for tid, source, ttype in mixed_sources
    ])
    carried_mixed = swap.require_no_running_work(mixed_tasks, mixed_leases)
    assert [(row["task_id"], row["claim_source"]) for row in carried_mixed] == sorted(
        [(tid, source) for tid, source, _ in mixed_sources]
    )


@pytest.mark.parametrize("claim_source,has_lease,orphan", [
    ("dispatcher", True, False),
    ("dispatcher", False, True),   # mid-flight dispatcher claim before active_tasks lease
    ("dispatcher", None, False),   # dispatcher row while lease_tracking is off
    ("script_tester", False, False),
    ("unknown", False, False),     # /tasks/orphans representation of empty claim_source
    ("", False, False),
    (None, False, False),
    (_OMIT, False, False),
    ("local_custom_worker", False, False),
    ("CHATGPT_PUSH", False, False),
    (123, False, False),
])
def test_require_no_running_work_refuses_blocking_or_unknown_claim_sources(
    claim_source, has_lease, orphan,
):
    tasks = [
        {"task_id": "cg-1", "status": "in_progress", "task_type": "review"},
        {"task_id": "block-1", "status": "in_progress", "task_type": "implement"},
    ]
    leases = _orphan_payload([
        _lease_row("cg-1", "chatgpt_push"),
        _lease_row("block-1", claim_source, task_type="implement",
                   has_dispatcher_lease=has_lease, orphan=orphan),
    ], lease_tracking=has_lease is not None)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
        swap.require_no_running_work(tasks, leases)


def test_require_no_running_work_fails_closed_on_mid_flight_and_mismatched_leases():
    # Row seen in /tasks?status=in_progress but missing from /tasks/orphans (even if /tasks had claim_source).
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*missing_lease"):
        swap.require_no_running_work(
            [{"task_id": "gone-1", "status": "in_progress"}],
            _orphan_payload([]),
        )
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*missing_lease"):
        swap.require_no_running_work(
            [{"task_id": "gone-2", "status": "in_progress", "claim_source": "chatgpt_push"}],
            _orphan_payload([]),
        )

    # Mid-flight dispatcher claim appearing in /tasks/orphans after /tasks?status=in_progress.
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*mid-1"):
        swap.require_no_running_work(
            [{"task_id": "cg-1", "status": "in_progress"}],
            _orphan_payload([
                _lease_row("cg-1", "chatgpt_push"),
                _lease_row("mid-1", "dispatcher", has_dispatcher_lease=False, orphan=True),
            ]),
        )

    # Dispatcher lease or orphan signal overrides even a carryable claim_source label.
    for extra in ({"has_dispatcher_lease": True}, {"orphan": True}):
        with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
            swap.require_no_running_work(
                [{"task_id": "cg-1", "status": "in_progress"}],
                _orphan_payload([_lease_row("cg-1", "chatgpt_push", **extra)]),
            )

    # Conflicting claim_source between /tasks and /tasks/orphans.
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*conflict"):
        swap.require_no_running_work(
            [{"task_id": "t-1", "status": "in_progress", "claim_source": "dispatcher"}],
            _orphan_payload([_lease_row("t-1", "chatgpt_push")]),
        )

    # Truncated/filtered /tasks/orphans response (in_progress != listed).
    with pytest.raises(RuntimeError, match="lease response incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cg-1", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-1", "chatgpt_push")], in_progress=2, listed=1),
        )

    # Missing task_id cannot be carried even with carryable claim_source.
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
        swap.require_no_running_work(
            [{"task_id": "", "status": "in_progress", "claim_source": "chatgpt_push"}],
        )

    # Malformed lease payloads.
    for bad in ("bad", {"tasks": "bad"}, {"tasks": [None]},
                {"in_progress": True, "listed": 1, "tasks": [_lease_row("cg-1", "chatgpt_push")]},
                _orphan_payload([_lease_row("cg-1", "chatgpt_push"),
                                 _lease_row("cg-1", "chatgpt_push")])):
        with pytest.raises(RuntimeError, match="lease response malformed"):
            swap.require_no_running_work(
                [{"task_id": "cg-1", "status": "in_progress"}], bad,
            )


def test_preflight_go_and_post_carry_chatgpt_push_leases_and_print_receipt(
    tmp_path, monkeypatch, capsys,
):
    swap_mod, directory, db = _swap_fixture(tmp_path, monkeypatch)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, status, task_type) VALUES ('rev-1', 'in_progress', 'review')"
        )
        conn.execute(
            "INSERT INTO tasks (task_id, status, task_type) VALUES ('rev-2', 'in_progress', 'review')"
        )
    monkeypatch.setattr(swap_mod.os, "readlink", lambda _path: str(tmp_path))

    in_progress_tasks = [
        {"task_id": "rev-1", "status": "in_progress", "task_type": "review"},
        {"task_id": "rev-2", "status": "in_progress", "task_type": "review"},
    ]
    orphan_leases = _orphan_payload([
        _lease_row("rev-1", "chatgpt_push", idle_s=13000.0),
        _lease_row("rev-2", "chatgpt_push", idle_s=34200.0),
    ])

    def fake_api(port, path, project, **_kwargs):
        if path == "/health":
            return {"stop": {"paused": True}, "build": {"commit": "a" * 40}, "project": "demo"}
        if path == "/tasks?status=in_progress":
            return in_progress_tasks
        if path == "/tasks/orphans":
            return orphan_leases
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr(swap_mod, "api", fake_api)

    # 1. preflight carries the leases and prints + records them.
    assert swap_mod.main(["demo", "a" * 40, "preflight"]) == 0
    preflight_out = capsys.readouterr().out
    assert "CARRIED_LEASES count=2" in preflight_out
    assert "task_id=rev-1 claim_source=chatgpt_push" in preflight_out
    assert "task_id=rev-2 claim_source=chatgpt_push" in preflight_out
    assert "PREFLIGHT_OK" in preflight_out

    evidence = tmp_path / ".sev0-evidence" / "crew-swap-demo-aaaaaaa"
    preflight_doc = json.loads((evidence / "preflight.json").read_text())
    assert [row["task_id"] for row in preflight_doc["carried_leases"]] == ["rev-1", "rev-2"]
    assert all(row["claim_source"] == "chatgpt_push" for row in preflight_doc["carried_leases"])

    # 2. go carries the leases through, writes carried_leases.pre.json, and prints them.
    calls = iter([os.getpid(), None])

    def listener(_port):
        value = next(calls, None)
        if value is None:
            raise RuntimeError("no listener")
        return value

    monkeypatch.setattr(swap_mod, "listener_pid", listener)
    monkeypatch.setattr(swap_mod.os, "kill", lambda *_args: None)
    monkeypatch.setattr(swap_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(swap_mod, "process_alive", lambda _pid: True)
    monkeypatch.setattr(
        swap_mod.subprocess, "run",
        lambda command, **_kw: SimpleNamespace(stdout="" if "--probe-broker" in command else "43210\n"),
    )

    assert swap_mod.main(["demo", "a" * 40, "go", "--decision-id", "T0-TEST"]) == 0
    go_out = capsys.readouterr().out
    assert "CARRIED_LEASES count=2" in go_out
    assert "task_id=rev-1 claim_source=chatgpt_push" in go_out
    assert "task_id=rev-2 claim_source=chatgpt_push" in go_out
    assert "GO_DONE" in go_out

    go_carried = json.loads((evidence / "carried_leases.pre.json").read_text())
    assert [row["task_id"] for row in go_carried] == ["rev-1", "rev-2"]

    # 3. post succeeds with the same 2 carried in_progress rows unchanged.
    monkeypatch.setattr(swap_mod, "listener_pid", lambda _port: os.getpid())
    assert swap_mod.main(["demo", "a" * 40, "post"]) == 0
    post_out = capsys.readouterr().out
    assert "CARRIED_LEASES count=2" in post_out
    assert "POST_OK" in post_out
    post_carried = json.loads((evidence / "carried_leases.post.json").read_text())
    assert [row["task_id"] for row in post_carried] == ["rev-1", "rev-2"]


@pytest.mark.parametrize("bad_row", [
    _lease_row("disp-1", "dispatcher", task_type="implement", has_dispatcher_lease=True, orphan=False),
    _lease_row("disp-mid", "dispatcher", task_type="implement", has_dispatcher_lease=False, orphan=True),
    _lease_row("missing-1", "unknown", task_type="implement", has_dispatcher_lease=False, orphan=False),
])
def test_go_refuses_before_sigterm_when_dispatcher_or_missing_claim_source_present(
    tmp_path, monkeypatch, bad_row,
):
    swap_mod, _, _, _ = _ready_go(tmp_path, monkeypatch)
    signalled = []
    monkeypatch.setattr(swap_mod.os, "kill", lambda *args: signalled.append(args))

    def fake_api(port, path, project, **_kwargs):
        if path == "/health":
            return {"stop": {"paused": True}, "build": {"commit": "b" * 40}, "project": "demo"}
        if path == "/tasks?status=in_progress":
            return [
                {"task_id": "rev-1", "status": "in_progress", "task_type": "review"},
                {"task_id": bad_row["task_id"], "status": "in_progress", "task_type": "implement"},
            ]
        if path == "/tasks/orphans":
            return _orphan_payload([_lease_row("rev-1", "chatgpt_push"), bad_row])
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr(swap_mod, "api", fake_api)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
        swap_mod.main(["demo", "a" * 40, "go", "--decision-id", "T0-TEST"])
    assert signalled == []


def _snapshot_task_row(queue: TaskQueue, task_id: str) -> dict:
    return {
        "status": queue.get_task_status(task_id),
        "claim_source": queue.get_task_claim_source(task_id),
        "execution": queue.get_exec_state(task_id),
    }


def test_live_server_swap_and_restart_preserves_chatgpt_push_leases_through_requeue_orphans(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")

    real_api = swap.api
    swap_mod, directory, _ = _swap_fixture(tmp_path, monkeypatch)
    db_path = str(directory / "tasks.db")
    os.unlink(db_path)
    (directory / "pause.json").unlink(missing_ok=True)
    (directory / "state.json").write_text(json.dumps({
        "port": 8765,
        "db": db_path,
        "role_agents": {"implementer": "codex", "reviewer": "chatgpt", "tester": "script"},
    }))

    queue = TaskQueue(db_path)
    queue.enqueue(TaskRequest(
        task_id="cg-rev-1", task_type="review", description="review PR 1",
        branch="agent/pr-1", project="demo",
        context={"agent_override": "chatgpt", "pr_number": 1, "reviewed_sha": "a" * 40},
    ))
    queue.enqueue(TaskRequest(
        task_id="cg-rev-2", task_type="review", description="review PR 2",
        branch="agent/pr-2", project="demo",
        context={"agent_override": "chatgpt", "pr_number": 2, "reviewed_sha": "b" * 40},
    ))
    queue.enqueue(TaskRequest(
        task_id="pull-1", task_type="implement", description="pull worker",
        branch="agent/pull-1", project="demo",
    ))
    queue.enqueue(TaskRequest(
        task_id="orphan-unknown", task_type="implement", description="legacy",
        branch="agent/orphan-unknown", project="demo",
    ))
    queue.enqueue(TaskRequest(
        task_id="disp-1", task_type="implement", description="local dispatcher",
        branch="agent/disp-1", project="demo",
    ))

    now = time.time() - 3600
    for tid in ("cg-rev-1", "cg-rev-2"):
        claimed = queue.dequeue(
            agent="chatgpt", role="reviewer", claimed_via="chatgpt_push",
            role_to_agent={"reviewer": "chatgpt"},
        )
        assert claimed is not None and claimed.task_id == tid
        queue.record_dispatch(
            tid, channel="chatgpt_review", agent="chatgpt",
            target="org/repo#10", lease_owner=f"chatgpt:{tid}",
            lease_seconds=14400, ts=now,
        )
    pulled = queue.dequeue(agent="codex", role="implementer", claimed_via="http_poll")
    assert pulled is not None and pulled.task_id == "pull-1"

    # Pause STOP via DB authority so the live server reports paused=True.
    queue.set_stop_epoch(True, incident="swap-test", note="test pause")

    before_cg1 = _snapshot_task_row(queue, "cg-rev-1")
    before_cg2 = _snapshot_task_row(queue, "cg-rev-2")
    before_pull = _snapshot_task_row(queue, "pull-1")
    assert before_cg1["status"] == "in_progress"
    assert before_cg1["claim_source"] == "chatgpt_push"
    assert before_cg1["execution"]["lease_owner"] == "chatgpt:cg-rev-1"
    assert before_pull["claim_source"] == "http_poll"

    # First server instance: verify real /tasks?status=in_progress + /tasks/orphans behavior.
    app1 = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app1) as client:
        # Confirm real /tasks?status=in_progress does NOT expose claim_source,
        # while real /tasks/orphans DOES expose it.
        tasks_resp = client.get("/tasks?status=in_progress",
                                headers={"X-Agent-Crew-Project": "demo"})
        assert tasks_resp.status_code == 200
        tasks_json = tasks_resp.json()
        assert len(tasks_json) == 3
        assert all("claim_source" not in row for row in tasks_json)

        orphans_resp = client.get("/tasks/orphans",
                                  headers={"X-Agent-Crew-Project": "demo"})
        assert orphans_resp.status_code == 200
        orphans_json = orphans_resp.json()
        assert orphans_json["in_progress"] == 3
        assert {r["task_id"]: r["claim_source"] for r in orphans_json["tasks"]} == {
            "cg-rev-1": "chatgpt_push",
            "cg-rev-2": "chatgpt_push",
            "pull-1": "http_poll",
        }

        def urlopen(request, timeout):
            resp = client.get(request.full_url, headers=dict(request.header_items()))
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(
                    request.full_url, resp.status_code, resp.text, resp.headers, None
                )
            return BytesIO(resp.content)

        monkeypatch.setattr(swap_mod, "api", real_api)
        monkeypatch.setattr(swap_mod.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(swap_mod.os, "readlink", lambda _path: str(tmp_path))
        monkeypatch.setattr(swap_mod, "review_inventory", lambda _db: [])

        served_sha = client.get("/health", headers={"X-Agent-Crew-Project": "demo"}).json()["build"]["commit"]

        # Preflight against the real server succeeds and prints/records carried leases.
        assert swap_mod.main(["demo", served_sha, "preflight"]) == 0
        out = capsys.readouterr().out
        assert "CARRIED_LEASES count=3" in out
        assert "task_id=cg-rev-1 claim_source=chatgpt_push" in out
        assert "task_id=cg-rev-2 claim_source=chatgpt_push" in out
        assert "task_id=pull-1 claim_source=http_poll" in out

        # Go against the real server succeeds with only chatgpt_push + http_poll in_progress.
        calls = iter([os.getpid(), None])

        def listener(_port):
            value = next(calls, None)
            if value is None:
                raise RuntimeError("no listener")
            return value

        monkeypatch.setattr(swap_mod, "listener_pid", listener)
        monkeypatch.setattr(swap_mod.os, "kill", lambda *_args: None)
        monkeypatch.setattr(swap_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(swap_mod, "process_alive", lambda _pid: True)
        real_subprocess_run = swap_mod.subprocess.run

        def fake_subprocess_run(command, **kwargs):
            if any("spawn_from_env.py" in str(part) for part in command):
                return SimpleNamespace(stdout="" if "--probe-broker" in command else "43210\n")
            return real_subprocess_run(command, **kwargs)

        monkeypatch.setattr(swap_mod.subprocess, "run", fake_subprocess_run)
        assert swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"]) == 0
        go_out = capsys.readouterr().out
        assert "CARRIED_LEASES count=3" in go_out
        assert "task_id=cg-rev-1 claim_source=chatgpt_push" in go_out
        assert "GO_DONE" in go_out

        # Re-run preflight so env.pre.nul exists for the refusal checks below.
        monkeypatch.setattr(swap_mod, "listener_pid", lambda _port: os.getpid())
        assert swap_mod.main(["demo", served_sha, "preflight"]) == 0
        capsys.readouterr()

        # Transition orphan-unknown to in_progress with empty claim_source ->
        # real /tasks/orphans reports "unknown" -> go refuses!
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE tasks SET status = 'in_progress', claim_source = '' "
                "WHERE task_id = 'orphan-unknown'"
            )
        signalled = []
        monkeypatch.setattr(swap_mod.os, "kill", lambda *args: signalled.append(args))
        with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*orphan-unknown:unknown"):
            swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"])
        assert signalled == []

        # Restore orphan-unknown to pending and mark disp-1 as dispatcher in_progress ->
        # real /tasks/orphans reports "dispatcher" -> go refuses!
        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE tasks SET status = 'pending' WHERE task_id = 'orphan-unknown'")
            conn.execute(
                "UPDATE tasks SET status = 'in_progress', claim_source = 'dispatcher' "
                "WHERE task_id = 'disp-1'"
            )
        with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*disp-1:dispatcher"):
            swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"])
        assert signalled == []

    # Simulated restart: second server instance boots with AGENT_CREW_DISPATCHER=1,
    # running _requeue_orphans() in lifespan.
    app2 = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app2) as client2:
        # Verify _requeue_orphans() reset the dispatcher row, while leaving chatgpt_push
        # and http_poll rows completely untouched (same status, claim, and lease).
        assert queue.get_task_status("disp-1") == "pending"
        assert queue.get_task_claim_source("disp-1") == ""
        assert _snapshot_task_row(queue, "cg-rev-1") == before_cg1
        assert _snapshot_task_row(queue, "cg-rev-2") == before_cg2
        assert _snapshot_task_row(queue, "pull-1") == before_pull

        # Post against the restarted real server verifies counts + pending + carried leases.
        def urlopen2(request, timeout):
            resp = client2.get(request.full_url, headers=dict(request.header_items()))
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(
                    request.full_url, resp.status_code, resp.text, resp.headers, None
                )
            return BytesIO(resp.content)

        monkeypatch.setattr(swap_mod.urllib.request, "urlopen", urlopen2)
        monkeypatch.setattr(swap_mod, "listener_pid", lambda _port: os.getpid())
        assert swap_mod.main(["demo", served_sha, "post"]) == 0
        post_out = capsys.readouterr().out
        assert "CARRIED_LEASES count=3" in post_out
        assert "POST_OK" in post_out
