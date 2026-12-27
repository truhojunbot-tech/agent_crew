"""#1274: runtime_swap carries verified push/pull leases and fails closed on orphans/unbound claims."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import json
import os
import sqlite3
import time
from types import SimpleNamespace
import urllib.error

from fastapi.testclient import TestClient
import pytest

import scripts.runtime_swap as swap
from agent_crew import chatgpt_review as cr
from agent_crew import claude_cloud as cc
from agent_crew.protocol import TaskRequest
from agent_crew.queue import AdmissionRefused, TaskQueue
from agent_crew.server import create_app
from tests.unit.test_runtime_swap import _ready_go, _swap_fixture


_OMIT = object()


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


def _bound_chatgpt_detail(
    task_id: str,
    *,
    pr_number: int = 10,
    sha: str = "a" * 40,
    target_repo: str = "org/repo",
    target_number: int = 10,
    comment_id: int = 5001,
    attempt: int = 1,
    now: float = 1700000000.0,
    mode: str = "posted",
) -> dict:
    """Synthetic GET /tasks/{id} payload for a verified chatgpt_push handoff."""
    target = f"{target_repo}#{target_number}"
    thread = {"repo": target_repo, "number": target_number}
    events = [
        {"event_id": 1, "event": "claimed", "at": now - 10, "via": "chatgpt_push"},
        {
            "event_id": 2,
            "event": "dispatched",
            "at": now - 5,
            "channel": "chatgpt_review",
            "agent": "chatgpt",
            "target": target,
            "attempt": attempt,
            "lease_owner": f"chatgpt:{task_id}",
        },
    ]
    context = {
        "agent_override": "chatgpt",
        "pr_number": pr_number,
        "reviewed_sha": sha,
        "repo": target_repo,
    }
    push_at = 0.0
    if mode == "posted":
        events.append({
            "event_id": 3,
            "event": "chatgpt_request_posted",
            "at": now,
            "sha": sha,
            "request_comment_id": comment_id,
            "thread": thread,
        })
        events.append({"event_id": 4, "event": "pushed", "at": now})
        context.update({
            "chatgpt_thread": thread,
            "chatgpt_request_comment_id": comment_id,
            "chatgpt_request_pending_sha": sha,
            "chatgpt_request_pending_thread": thread,
        })
        push_at = now
    elif mode == "legacy_pushed":
        events.append({"event_id": 3, "event": "pushed", "at": now})
        context.update({
            "chatgpt_thread": thread,
            "chatgpt_request_comment_id": comment_id,
            "chatgpt_requested_at": now,
        })
        push_at = now
    else:
        raise ValueError(f"unknown mode {mode}")

    return {
        "task_id": task_id,
        "task_type": "review",
        "status": "in_progress",
        "pr_number": pr_number,
        "context": context,
        "execution": {
            "push_at": push_at,
            "claimed_at": now - 10,
            "claimed_via": "chatgpt_push",
            "dispatched_at": now - 5,
            "dispatch_channel": "chatgpt_review",
            "dispatch_agent": "chatgpt",
            "dispatch_target": target,
            "dispatch_attempt": attempt,
            "lease_owner": f"chatgpt:{task_id}",
            "lease_expires_at": now + 14400,
            "events": events,
        },
    }


def _bound_cloud_detail(
    task_id: str,
    *,
    session_id: str = "session_01TESTCLOUD",
    attempt: int = 1,
    now: float = 1700000000.0,
) -> dict:
    """Synthetic GET /tasks/{id} payload for a verified cloud_push handoff."""
    return {
        "task_id": task_id,
        "task_type": "implement",
        "status": "in_progress",
        "pr_number": None,
        "context": {
            "repo": "org/repo",
            "cloud_session_id": session_id,
            "cloud_session_url": f"https://claude.ai/code/{session_id}",
            "cloud_launched_at": now,
        },
        "execution": {
            "push_at": now,
            "claimed_at": now - 10,
            "claimed_via": "cloud_push",
            "dispatched_at": now - 5,
            "dispatch_channel": "claude_cloud",
            "dispatch_agent": "claude_cloud",
            "dispatch_target": "pending",
            "dispatch_attempt": attempt,
            "lease_owner": f"cloud:{task_id}",
            "lease_expires_at": None,
            "events": [
                {"event_id": 1, "event": "claimed", "at": now - 10, "via": "cloud_push"},
                {
                    "event_id": 2,
                    "event": "dispatched",
                    "at": now - 5,
                    "channel": "claude_cloud",
                    "agent": "claude_cloud",
                    "target": "pending",
                    "attempt": attempt,
                    "lease_owner": f"cloud:{task_id}",
                },
                {"event_id": 3, "event": "pushed", "at": now},
            ],
        },
    }


class _FakeGh:
    """Minimal deterministic GhClient fake for real dispatch_chatgpt_review runs."""

    def __init__(self, *, base_sha: str = "b" * 40, viewer: str = "crew-bot", now: float = 1700000000.0):
        self.base_sha = base_sha
        self.viewer = viewer
        self.now = now
        self._next_comment_id = 7000
        self.posted: list[dict] = []

    def pull(self, repo: str, pr_number: int):
        return {
            "base": {"sha": self.base_sha},
            "html_url": f"https://github.com/{repo}/pull/{pr_number}",
            "body": "",
        }

    def pull_files(self, repo: str, pr_number: int):
        return [{"filename": "scripts/runtime_swap.py", "patch": "@@ -1 +1 @@\n-a\n+b\n"}]

    def viewer_login(self):
        return self.viewer

    def comments(self, repo: str, number: int):
        return list(self.posted)

    def post_comment(self, repo: str, number: int, body: str):
        self._next_comment_id += 1
        ts = datetime.fromtimestamp(self.now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row = {
            "id": self._next_comment_id,
            "html_url": f"https://github.com/{repo}/issues/{number}#issuecomment-{self._next_comment_id}",
            "issue_url": f"https://api.github.com/repos/{repo}/issues/{number}",
            "body": body,
            "user": {"login": self.viewer},
            "created_at": ts,
            "updated_at": ts,
        }
        self.posted.append(row)
        return row


def _dispatch_valid_chatgpt_reviews(
    queue: TaskQueue,
    *,
    count: int = 6,
    now: float = 1700000000.0,
    prefix: str = "cg-rev",
) -> list[str]:
    """Create and fully dispatch ``count`` bound chatgpt_push review rows."""
    gh = _FakeGh(now=now)
    task_ids = []
    for idx in range(1, count + 1):
        tid = f"{prefix}-{idx}"
        sha = f"{idx:040x}"
        queue.enqueue(TaskRequest(
            task_id=tid,
            task_type="review",
            description=f"review PR {idx}",
            branch=f"agent/pr-{idx}",
            project="demo",
            context={
                "agent_override": "chatgpt",
                "pr_number": idx,
                "reviewed_sha": sha,
                "repo": "org/repo",
            },
        ))
        outcome = cr.dispatch_chatgpt_review(
            queue,
            role_to_agent={"reviewer": "chatgpt"},
            repo="org/repo",
            gh=gh,
            now=now,
        )
        assert outcome.task_id == tid
        assert outcome.action == "dispatched", outcome
        task_ids.append(tid)
    return task_ids


def _dispatch_valid_cloud_task(
    queue: TaskQueue,
    task_id: str,
    *,
    session_id: str = "session_01ABCDEF123456",
    now: float = 1700000000.0,
) -> None:
    """Create and bind a valid cloud_push implement task on ``queue``."""
    queue.enqueue(TaskRequest(
        task_id=task_id,
        task_type="implement",
        description="cloud implement",
        branch=f"agent/{task_id}",
        project="demo",
        context={"agent_override": "claude_cloud", "repo": "org/repo"},
    ))
    claimed = queue.dequeue(
        agent=cc.CLOUD_PROVIDER_NAME,
        role="implementer",
        claimed_via="cloud_push",
        role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
    )
    assert claimed is not None and claimed.task_id == task_id
    queue.record_dispatch(
        task_id,
        channel=cc.DISPATCH_CHANNEL,
        agent=cc.CLOUD_PROVIDER_NAME,
        target="pending",
        lease_owner=f"cloud:{task_id}",
        ts=now,
    )
    queue.patch_context(task_id, {
        "cloud_session_id": session_id,
        "cloud_session_url": f"https://claude.ai/code/{session_id}",
        "cloud_launched_at": now,
    })
    queue.set_push_at(task_id, ts=now, pane_id=f"cloud:{session_id}")


def _make_admission_refused() -> AdmissionRefused:
    gate = SimpleNamespace(
        point=SimpleNamespace(value="dispatch"),
        outcome=SimpleNamespace(value="BLOCK"),
        reason="cea_dispatch_denied",
        receipt_id="rcpt-denied",
    )
    return AdmissionRefused(gate)


def _setup_live_swap_env(tmp_path, monkeypatch):
    """Initialize a real TaskQueue-backed project directory wired for TestClient swaps."""
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "60")
    monkeypatch.setenv("AGENT_CREW_CHATGPT_REVIEW_CARRIER", "intake")
    monkeypatch.setenv("AGENT_CREW_CHATGPT_REVIEW_INTAKE", "org/repo#10")

    real_api = swap.api
    swap_mod, directory, _ = _swap_fixture(tmp_path, monkeypatch)
    db_path = str(directory / "tasks.db")
    os.unlink(db_path)
    (directory / "pause.json").unlink(missing_ok=True)
    (directory / "state.json").write_text(json.dumps({
        "port": 8765,
        "db": db_path,
        "role_agents": {"implementer": "claude_cloud", "reviewer": "chatgpt", "tester": "script"},
    }))
    queue = TaskQueue(db_path)
    return swap_mod, directory, db_path, queue, real_api


def _bind_testclient_to_swap(swap_mod, real_api, client, tmp_path, monkeypatch):
    def urlopen(request, timeout):
        resp = client.get(request.full_url, headers=dict(request.header_items()))
        if resp.status_code >= 400:
            raise urllib.error.HTTPError(
                request.full_url, resp.status_code, resp.text, resp.headers, None,
            )
        return BytesIO(resp.content)

    monkeypatch.setattr(swap_mod, "api", real_api)
    monkeypatch.setattr(swap_mod.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(swap_mod.os, "readlink", lambda _path: str(tmp_path))
    monkeypatch.setattr(swap_mod, "review_inventory", lambda _db: [])


def test_require_no_running_work_carries_chatgpt_push_and_other_push_pull_leases():
    tasks = [
        {"task_id": f"rev-{i}", "status": "in_progress", "task_type": "review"}
        for i in range(6, 0, -1)
    ]
    leases = _orphan_payload([
        _lease_row(f"rev-{i}", "chatgpt_push", idle_s=float(i * 1000))
        for i in range(6, 0, -1)
    ])
    details = {
        f"rev-{i}": _bound_chatgpt_detail(f"rev-{i}", pr_number=i, sha=f"{i:040x}")
        for i in range(1, 7)
    }
    carried = swap.require_no_running_work(tasks, leases, task_details=details)
    assert [row["task_id"] for row in carried] == [f"rev-{i}" for i in range(1, 7)]
    assert all(row["claim_source"] == "chatgpt_push" for row in carried)
    assert carried[0]["idle_s"] == 1000.0

    mixed_sources = [
        ("t-cg-posted", "chatgpt_push", "review"),
        ("t-cg-legacy", "chatgpt_push", "review"),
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
    mixed_details = {
        "t-cg-posted": _bound_chatgpt_detail("t-cg-posted", mode="posted"),
        "t-cg-legacy": _bound_chatgpt_detail("t-cg-legacy", mode="legacy_pushed"),
        "t-cloud": _bound_cloud_detail("t-cloud"),
    }
    carried_mixed = swap.require_no_running_work(
        mixed_tasks, mixed_leases, task_details=mixed_details,
    )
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
    details = {"cg-1": _bound_chatgpt_detail("cg-1")}
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
        swap.require_no_running_work(tasks, leases, task_details=details)


def test_require_no_running_work_refuses_unverified_unbound_and_stale_push_claims():
    # 1. Missing execution details for chatgpt_push and cloud_push must fail closed.
    for tid, source in (("cg-no-detail", "chatgpt_push"), ("cl-no-detail", "cloud_push")):
        with pytest.raises(RuntimeError, match=f"queue not idle: 1 in-progress task.*{tid}:missing_execution_state"):
            swap.require_no_running_work(
                [{"task_id": tid, "status": "in_progress"}],
                _orphan_payload([_lease_row(tid, source)]),
            )

    # 2. chatgpt_push paused before record_dispatch (NULL channel/lease_owner).
    unbound_cg = _bound_chatgpt_detail("cg-pre-rd")
    unbound_cg["execution"].update({
        "dispatch_channel": None,
        "lease_owner": None,
        "dispatched_at": None,
        "dispatch_attempt": None,
        "dispatch_target": None,
        "push_at": 0.0,
        "events": [{"event_id": 1, "event": "claimed", "at": 100.0, "via": "chatgpt_push"}],
    })
    unbound_cg["context"].pop("chatgpt_request_comment_id", None)
    unbound_cg["context"].pop("chatgpt_thread", None)
    unbound_cg["context"].pop("chatgpt_request_pending_sha", None)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cg-pre-rd:unbound_push"):
        swap.require_no_running_work(
            [{"task_id": "cg-pre-rd", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-pre-rd", "chatgpt_push")]),
            task_details={"cg-pre-rd": unbound_cg},
        )

    # 3. chatgpt_push after record_dispatch but before freeze/post/push.
    mid_cg = _bound_chatgpt_detail("cg-mid-rd")
    mid_cg["execution"]["push_at"] = 0.0
    mid_cg["execution"]["events"] = mid_cg["execution"]["events"][:2]
    for key in ("chatgpt_request_comment_id", "chatgpt_thread",
                "chatgpt_request_pending_sha", "chatgpt_request_pending_thread"):
        mid_cg["context"].pop(key, None)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cg-mid-rd:handoff_incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cg-mid-rd", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-mid-rd", "chatgpt_push")]),
            task_details={"cg-mid-rd": mid_cg},
        )

    # 4. chatgpt_push with stale prior-attempt metadata even if lease_owner remained set:
    # latest claimed event is AFTER the only dispatched event.
    stale_cg = _bound_chatgpt_detail("cg-stale-ev")
    stale_cg["execution"]["events"].extend([
        {"event_id": 5, "event": "requeued", "at": 1700000100.0},
        {"event_id": 6, "event": "claimed", "at": 1700000200.0, "via": "chatgpt_push"},
    ])
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cg-stale-ev:stale_dispatch"):
        swap.require_no_running_work(
            [{"task_id": "cg-stale-ev", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-stale-ev", "chatgpt_push")]),
            task_details={"cg-stale-ev": stale_cg},
        )

    # 5. chatgpt_push attempt 2 re-dispatched for a NEW sha while only old sha was posted.
    new_sha_cg = _bound_chatgpt_detail("cg-new-sha", sha="a" * 40, attempt=1)
    new_sha_cg["context"]["reviewed_sha"] = "c" * 40
    new_sha_cg["execution"]["dispatch_attempt"] = 2
    new_sha_cg["execution"]["events"].extend([
        {"event_id": 5, "event": "requeued", "at": 1700000100.0},
        {"event_id": 6, "event": "claimed", "at": 1700000200.0, "via": "chatgpt_push"},
        {
            "event_id": 7,
            "event": "dispatched",
            "at": 1700000205.0,
            "channel": "chatgpt_review",
            "agent": "chatgpt",
            "target": "org/repo#10",
            "attempt": 2,
            "lease_owner": "chatgpt:cg-new-sha",
        },
    ])
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cg-new-sha:handoff_incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cg-new-sha", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-new-sha", "chatgpt_push")]),
            task_details={"cg-new-sha": new_sha_cg},
        )

    # 6. cloud_push paused after record_dispatch(target='pending') before session launch/push.
    mid_cloud = _bound_cloud_detail("cl-mid")
    mid_cloud["execution"]["push_at"] = 0.0
    mid_cloud["execution"]["events"] = mid_cloud["execution"]["events"][:2]
    mid_cloud["context"].pop("cloud_session_id", None)
    mid_cloud["context"].pop("cloud_launched_at", None)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cl-mid:handoff_incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cl-mid", "status": "in_progress"}],
            _orphan_payload([_lease_row("cl-mid", "cloud_push", task_type="implement")]),
            task_details={"cl-mid": mid_cloud},
        )

    # 7. cloud_push with stale prior-attempt cloud_session_id/push_at: attempt 2 dispatched
    # but has no post-dispatch pushed event yet.
    stale_cloud = _bound_cloud_detail("cl-stale-a2", attempt=1)
    stale_cloud["execution"]["dispatch_attempt"] = 2
    stale_cloud["execution"]["events"].extend([
        {"event_id": 4, "event": "requeued", "at": 1700000100.0},
        {"event_id": 5, "event": "claimed", "at": 1700000200.0, "via": "cloud_push"},
        {
            "event_id": 6,
            "event": "dispatched",
            "at": 1700000205.0,
            "channel": "claude_cloud",
            "agent": "claude_cloud",
            "target": "pending",
            "attempt": 2,
            "lease_owner": "cloud:cl-stale-a2",
        },
    ])
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*cl-stale-a2:handoff_incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cl-stale-a2", "status": "in_progress"}],
            _orphan_payload([_lease_row("cl-stale-a2", "cloud_push", task_type="implement")]),
            task_details={"cl-stale-a2": stale_cloud},
        )


def test_require_no_running_work_fails_closed_on_mid_flight_and_mismatched_leases():
    cg_detail = {"cg-1": _bound_chatgpt_detail("cg-1")}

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
            task_details={"gone-2": _bound_chatgpt_detail("gone-2")},
        )

    # Mid-flight dispatcher claim appearing in /tasks/orphans after /tasks?status=in_progress.
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*mid-1"):
        swap.require_no_running_work(
            [{"task_id": "cg-1", "status": "in_progress"}],
            _orphan_payload([
                _lease_row("cg-1", "chatgpt_push"),
                _lease_row("mid-1", "dispatcher", has_dispatcher_lease=False, orphan=True),
            ]),
            task_details=cg_detail,
        )

    # Dispatcher lease or orphan signal overrides even a carryable claim_source label.
    for extra in ({"has_dispatcher_lease": True}, {"orphan": True}):
        with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
            swap.require_no_running_work(
                [{"task_id": "cg-1", "status": "in_progress"}],
                _orphan_payload([_lease_row("cg-1", "chatgpt_push", **extra)]),
                task_details=cg_detail,
            )

    # Conflicting claim_source between /tasks and /tasks/orphans.
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task.*conflict"):
        swap.require_no_running_work(
            [{"task_id": "t-1", "status": "in_progress", "claim_source": "dispatcher"}],
            _orphan_payload([_lease_row("t-1", "chatgpt_push")]),
            task_details={"t-1": _bound_chatgpt_detail("t-1")},
        )

    # Truncated/filtered /tasks/orphans response (in_progress != listed).
    with pytest.raises(RuntimeError, match="lease response incomplete"):
        swap.require_no_running_work(
            [{"task_id": "cg-1", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-1", "chatgpt_push")], in_progress=2, listed=1),
            task_details=cg_detail,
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
                task_details=cg_detail,
            )

    # Malformed task_details container.
    with pytest.raises(RuntimeError, match="task detail response malformed"):
        swap.require_no_running_work(
            [{"task_id": "cg-1", "status": "in_progress"}],
            _orphan_payload([_lease_row("cg-1", "chatgpt_push")]),
            task_details=["not-a-dict"],
        )


def test_preflight_go_and_post_carry_chatgpt_push_leases_and_print_receipt(
    tmp_path, monkeypatch, capsys,
):
    swap_mod, directory, db_path, queue, _ = _setup_live_swap_env(tmp_path, monkeypatch)
    _dispatch_valid_chatgpt_reviews(queue, count=2, prefix="rev")
    queue.set_stop_epoch(True, incident="swap-test", note="test pause")
    monkeypatch.setattr(swap_mod.os, "readlink", lambda _path: str(tmp_path))
    monkeypatch.setattr(swap_mod, "review_inventory", lambda _db: [])

    in_progress_tasks = [
        {"task_id": "rev-1", "status": "in_progress", "task_type": "review"},
        {"task_id": "rev-2", "status": "in_progress", "task_type": "review"},
    ]
    orphan_leases = _orphan_payload([
        _lease_row("rev-1", "chatgpt_push", idle_s=13000.0),
        _lease_row("rev-2", "chatgpt_push", idle_s=34200.0),
    ])

    def _real_detail(tid: str) -> dict:
        task = queue.get_task(tid)
        assert task is not None
        return {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "status": task.status,
            "pr_number": task.pr_number,
            "context": task.context,
            "execution": queue.get_exec_state(tid),
        }

    def fake_api(port, path, project, **_kwargs):
        if path == "/health":
            return {"stop": {"paused": True}, "build": {"commit": "a" * 40}, "project": "demo"}
        if path == "/tasks?status=in_progress":
            return in_progress_tasks
        if path == "/tasks/orphans":
            return orphan_leases
        if path in ("/tasks/rev-1", "/tasks/rev-2"):
            return _real_detail(path.split("/")[-1])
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

    # 2. go carries the leases through (revalidating against tasks.db.pre), writes receipt, prints them.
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
    rev1_detail = _bound_chatgpt_detail("rev-1")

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
        if path == "/tasks/rev-1":
            return rev1_detail
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr(swap_mod, "api", fake_api)
    with pytest.raises(RuntimeError, match="queue not idle: 1 in-progress task"):
        swap_mod.main(["demo", "a" * 40, "go", "--decision-id", "T0-TEST"])
    assert signalled == []


@pytest.mark.parametrize("scenario,expected_reason", [
    ("paused_before_record_dispatch", "unbound_push"),
    ("admission_refused", "unbound_push"),
    ("freeze_before_post", "handoff_incomplete"),
    ("failed_post_empty_readback", "handoff_incomplete"),
    ("legacy_pending", "handoff_incomplete"),
    ("lost_binding", "handoff_incomplete"),
    ("paused_after_record_dispatch_before_handoff", "handoff_incomplete"),
    ("stale_prior_attempt_before_record_dispatch", "unbound_push"),
    ("stale_prior_attempt_new_sha_after_record_dispatch", "handoff_incomplete"),
])
def test_go_refuses_without_signal_for_unresolved_chatgpt_push_alongside_six_valid_reviews(
    tmp_path, monkeypatch, scenario, expected_reason,
):
    swap_mod, _, db_path, queue, real_api = _setup_live_swap_env(tmp_path, monkeypatch)
    valid_ids = _dispatch_valid_chatgpt_reviews(queue, count=6, now=1700000000.0)
    assert len(queue.list_in_progress_by_dispatch_channel(cr.DISPATCH_CHANNEL)) == 6

    bad_id = "cg-bad-7"
    sha_v1 = "d" * 40
    sha_v2 = "e" * 40
    queue.enqueue(TaskRequest(
        task_id=bad_id,
        task_type="review",
        description="seventh review",
        branch="agent/pr-7",
        project="demo",
        context={
            "agent_override": "chatgpt",
            "pr_number": 7,
            "reviewed_sha": sha_v1,
            "repo": "org/repo",
        },
    ))

    if scenario == "paused_before_record_dispatch":
        claimed = queue.dequeue(
            agent="chatgpt", role="reviewer", claimed_via="chatgpt_push",
            role_to_agent={"reviewer": "chatgpt"},
        )
        assert claimed is not None and claimed.task_id == bad_id
        assert bad_id not in {t.task_id for t in queue.list_in_progress_by_dispatch_channel(cr.DISPATCH_CHANNEL)}
    elif scenario == "admission_refused":
        orig_rd = queue.record_dispatch
        try:
            queue.record_dispatch = lambda *a, **kw: (_ for _ in ()).throw(_make_admission_refused())
            outcome = cr.dispatch_chatgpt_review(
                queue, role_to_agent={"reviewer": "chatgpt"},
                repo="org/repo", gh=_FakeGh(now=1700000100.0), now=1700000100.0,
            )
            assert outcome.task_id == bad_id and outcome.action == "admission_refused"
        finally:
            queue.record_dispatch = orig_rd
        assert queue.get_task_status(bad_id) == "in_progress"
        assert queue.get_task_claim_source(bad_id) == "chatgpt_push"
        assert bad_id not in {t.task_id for t in queue.list_in_progress_by_dispatch_channel(cr.DISPATCH_CHANNEL)}
    elif scenario in {"freeze_before_post", "failed_post_empty_readback", "legacy_pending", "lost_binding"}:
        gh = _FakeGh(now=1700000100.0)

        def dispatch():
            return cr.dispatch_chatgpt_review(
                queue, role_to_agent={"reviewer": "chatgpt"},
                repo="org/repo", gh=gh, now=gh.now,
            )

        with monkeypatch.context() as patch:
            if scenario == "freeze_before_post":
                def interrupt(*args):
                    raise InterruptedError("before POST")

                patch.setattr(gh, "post_comment", interrupt)
                with pytest.raises(InterruptedError, match="before POST"):
                    dispatch()
            elif scenario == "lost_binding":
                def fail_bind(*args, **kwargs):
                    raise OSError("binding write lost")

                patch.setattr(queue, "bind_review_request", fail_bind)
                assert dispatch().action == "request_state_unrecorded"
            else:
                patch.setattr(gh, "post_comment", lambda *args: None)
                assert dispatch().action == "request_unconfirmed"
        assert len(gh.posted) == int(scenario == "lost_binding")
        _, frozen, binding = queue.review_request_state(bad_id, sha_v1)
        assert frozen and not binding
        assert not queue.get_exec_state(bad_id)["push_at"]
        if scenario == "legacy_pending":
            with sqlite3.connect(db_path) as conn:
                conn.execute("DELETE FROM task_exec_events WHERE task_id=? AND event='chatgpt_request_frozen'",
                             (bad_id,))
    elif scenario == "paused_after_record_dispatch_before_handoff":
        claimed = queue.dequeue(
            agent="chatgpt", role="reviewer", claimed_via="chatgpt_push",
            role_to_agent={"reviewer": "chatgpt"},
        )
        assert claimed is not None and claimed.task_id == bad_id
        queue.record_dispatch(
            bad_id, channel=cr.DISPATCH_CHANNEL, agent="chatgpt",
            target="org/repo#10", lease_owner=f"chatgpt:{bad_id}",
            lease_seconds=14400, ts=1700000100.0,
        )
    elif scenario == "stale_prior_attempt_before_record_dispatch":
        # Complete attempt 1 fully so dispatch_channel, dispatched_at, push_at,
        # chatgpt_request_comment_id, chatgpt_request_frozen & posted exist on the row.
        outcome1 = cr.dispatch_chatgpt_review(
            queue, role_to_agent={"reviewer": "chatgpt"},
            repo="org/repo", gh=_FakeGh(now=1700000050.0), now=1700000050.0,
        )
        assert outcome1.task_id == bad_id and outcome1.action == "dispatched"
        queue.requeue(bad_id, reason="retry_attempt_2")
        # Attempt 2 dequeues and pauses before record_dispatch; prior-attempt metadata remains.
        claimed2 = queue.dequeue(
            agent="chatgpt", role="reviewer", claimed_via="chatgpt_push",
            role_to_agent={"reviewer": "chatgpt"},
        )
        assert claimed2 is not None and claimed2.task_id == bad_id
        es = queue.get_exec_state(bad_id)
        assert es["dispatch_channel"] == cr.DISPATCH_CHANNEL
        assert es["lease_owner"] is None
    elif scenario == "stale_prior_attempt_new_sha_after_record_dispatch":
        outcome1 = cr.dispatch_chatgpt_review(
            queue, role_to_agent={"reviewer": "chatgpt"},
            repo="org/repo", gh=_FakeGh(now=1700000050.0), now=1700000050.0,
        )
        assert outcome1.task_id == bad_id and outcome1.action == "dispatched"
        queue.requeue(bad_id, reason="new_head_sha")
        queue.patch_context(bad_id, {"reviewed_sha": sha_v2})
        claimed2 = queue.dequeue(
            agent="chatgpt", role="reviewer", claimed_via="chatgpt_push",
            role_to_agent={"reviewer": "chatgpt"},
        )
        assert claimed2 is not None and claimed2.task_id == bad_id
        queue.record_dispatch(
            bad_id, channel=cr.DISPATCH_CHANNEL, agent="chatgpt",
            target="org/repo#10", lease_owner=f"chatgpt:{bad_id}",
            lease_seconds=14400, ts=1700000200.0,
        )

    queue.set_stop_epoch(True, incident="swap-test", note="test pause")
    app = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app) as client:
        _bind_testclient_to_swap(swap_mod, real_api, client, tmp_path, monkeypatch)
        served_sha = client.get("/health", headers={"X-Agent-Crew-Project": "demo"}).json()["build"]["commit"]

        # Seed matching preflight evidence so go exercises the real live gate before signalling.
        evidence = tmp_path / ".sev0-evidence" / f"crew-swap-demo-{served_sha[:7]}"
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "preflight.json").write_text(json.dumps({
            "sha": served_sha, "project": "demo", "port": 8765, "pid": os.getpid(),
        }))
        (evidence / "env.pre.nul").write_bytes(b"HOME=/tmp\0")
        (evidence / "cwd.pre").write_text(str(tmp_path))
        (evidence / "health.pre.json").write_text(json.dumps({"build": {"commit": served_sha}}))

        signalled = []
        monkeypatch.setattr(swap_mod.os, "kill", lambda *args: signalled.append(args))
        with pytest.raises(RuntimeError, match=f"queue not idle: 1 in-progress task.*{bad_id}:{expected_reason}"):
            swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"])
        assert signalled == []
        assert len(valid_ids) == 6

        if scenario == "lost_binding":
            cr.reconcile_chatgpt_review(queue, queue.get_task(bad_id), gh=gh, now=gh.now + 130)
            binding = queue.review_request_state(bad_id, sha_v1)[2]
            assert binding["request_comment_id"] == gh.posted[0]["id"]
            assert binding["via"] == "recover"
            assert len(gh.posted) == 1
            assert swap_mod.main(["demo", served_sha, "preflight"]) == 0
            carried = json.loads((evidence / "preflight.json").read_text())["carried_leases"]
            assert len(swap_mod.revalidate_carried_leases_snapshot(Path(db_path), carried)) == 7
            assert signalled == []


@pytest.mark.parametrize("scenario,expected_reason", [
    ("paused_before_record_dispatch", "unbound_push"),
    ("admission_refused", "unbound_push"),
    ("paused_after_record_dispatch_before_launch", "handoff_incomplete"),
    ("stale_prior_attempt_after_requeue_before_rd", "unbound_push"),
    ("stale_prior_attempt_after_rd_before_push", "handoff_incomplete"),
])
def test_go_refuses_without_signal_for_unresolved_cloud_push_claims(
    tmp_path, monkeypatch, scenario, expected_reason,
):
    swap_mod, _, db_path, queue, real_api = _setup_live_swap_env(tmp_path, monkeypatch)
    _dispatch_valid_cloud_task(queue, "cloud-ok-1", session_id="session_01VALID")

    bad_id = "cloud-bad-2"
    queue.enqueue(TaskRequest(
        task_id=bad_id,
        task_type="implement",
        description="cloud task 2",
        branch="agent/cloud-bad-2",
        project="demo",
        context={"agent_override": "claude_cloud", "repo": "org/repo"},
    ))

    if scenario == "paused_before_record_dispatch":
        claimed = queue.dequeue(
            agent=cc.CLOUD_PROVIDER_NAME, role="implementer", claimed_via="cloud_push",
            role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
        )
        assert claimed is not None and claimed.task_id == bad_id
    elif scenario == "admission_refused":
        monkeypatch.setattr(cc, "probe_cloud_cli", lambda *_a, **_kw: cc.CloudCapability(True, "ok"))
        monkeypatch.setattr(cc, "cloud_dispatch_enabled", lambda: True)
        monkeypatch.setattr(cc, "cloud_max_concurrency", lambda: 4)
        monkeypatch.setattr(cc, "cloud_max_per_day", lambda: None)
        monkeypatch.setattr(cc, "cloud_max_usd_per_day", lambda: None)
        orig_rd = queue.record_dispatch
        try:
            queue.record_dispatch = lambda *a, **kw: (_ for _ in ()).throw(_make_admission_refused())
            out = cc.dispatch_cloud_for_role(
                queue, role="implementer", task_type="implement",
                repo="org/repo", role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
            )
            assert out.task_id == bad_id and out.skipped_reason == "admission_refused"
        finally:
            queue.record_dispatch = orig_rd
        assert queue.get_task_status(bad_id) == "in_progress"
        assert queue.get_task_claim_source(bad_id) == "cloud_push"
    elif scenario == "paused_after_record_dispatch_before_launch":
        claimed = queue.dequeue(
            agent=cc.CLOUD_PROVIDER_NAME, role="implementer", claimed_via="cloud_push",
            role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
        )
        assert claimed is not None and claimed.task_id == bad_id
        queue.record_dispatch(
            bad_id, channel=cc.DISPATCH_CHANNEL, agent=cc.CLOUD_PROVIDER_NAME,
            target="pending", lease_owner=f"cloud:{bad_id}", ts=1700000100.0,
        )
    elif scenario in ("stale_prior_attempt_after_requeue_before_rd",
                      "stale_prior_attempt_after_rd_before_push"):
        # Attempt 1 completed full cloud launch.
        claimed1 = queue.dequeue(
            agent=cc.CLOUD_PROVIDER_NAME, role="implementer", claimed_via="cloud_push",
            role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
        )
        assert claimed1 is not None and claimed1.task_id == bad_id
        queue.record_dispatch(
            bad_id, channel=cc.DISPATCH_CHANNEL, agent=cc.CLOUD_PROVIDER_NAME,
            target="pending", lease_owner=f"cloud:{bad_id}", ts=1700000050.0,
        )
        queue.patch_context(bad_id, {
            "cloud_session_id": "session_01STALE",
            "cloud_session_url": "https://claude.ai/code/session_01STALE",
            "cloud_launched_at": 1700000055.0,
        })
        queue.set_push_at(bad_id, ts=1700000056.0, pane_id="cloud:session_01STALE")
        queue.requeue(bad_id, reason="retry_cloud")
        claimed2 = queue.dequeue(
            agent=cc.CLOUD_PROVIDER_NAME, role="implementer", claimed_via="cloud_push",
            role_to_agent={"implementer": cc.CLOUD_PROVIDER_NAME},
        )
        assert claimed2 is not None and claimed2.task_id == bad_id
        if scenario == "stale_prior_attempt_after_rd_before_push":
            queue.record_dispatch(
                bad_id, channel=cc.DISPATCH_CHANNEL, agent=cc.CLOUD_PROVIDER_NAME,
                target="pending", lease_owner=f"cloud:{bad_id}", ts=1700000200.0,
            )

    queue.set_stop_epoch(True, incident="swap-test", note="test pause")
    app = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app) as client:
        _bind_testclient_to_swap(swap_mod, real_api, client, tmp_path, monkeypatch)
        served_sha = client.get("/health", headers={"X-Agent-Crew-Project": "demo"}).json()["build"]["commit"]
        evidence = tmp_path / ".sev0-evidence" / f"crew-swap-demo-{served_sha[:7]}"
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "preflight.json").write_text(json.dumps({
            "sha": served_sha, "project": "demo", "port": 8765, "pid": os.getpid(),
        }))
        (evidence / "env.pre.nul").write_bytes(b"HOME=/tmp\0")
        (evidence / "cwd.pre").write_text(str(tmp_path))
        (evidence / "health.pre.json").write_text(json.dumps({"build": {"commit": served_sha}}))

        signalled = []
        monkeypatch.setattr(swap_mod.os, "kill", lambda *args: signalled.append(args))
        with pytest.raises(RuntimeError, match=f"queue not idle: 1 in-progress task.*{bad_id}:{expected_reason}"):
            swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"])
        assert signalled == []


@pytest.mark.parametrize("mid_go_mutation,expected_pattern", [
    ("binding_lost", r"queue not idle \(go snapshot\): 1 in-progress task.*cg-rev-7:handoff_incomplete"),
    ("posted_event_lost", r"queue not idle \(go snapshot\): 1 in-progress task.*cg-rev-7:handoff_incomplete"),
    ("new_unbound_chatgpt", r"queue not idle \(go snapshot\): 1 in-progress task.*late-cg-7:new_since_check"),
    ("stale_reclaimed_existing", r"queue not idle \(go snapshot\): 1 in-progress task.*cg-rev-1:unbound_push"),
    ("new_dispatcher_claim", r"queue not idle \(go snapshot\): 1 in-progress task.*late-disp:dispatcher"),
])
def test_go_revalidates_against_snapshot_and_refuses_without_signal_on_mid_go_change(
    tmp_path, monkeypatch, mid_go_mutation, expected_pattern,
):
    swap_mod, _, db_path, queue, real_api = _setup_live_swap_env(tmp_path, monkeypatch)
    lose_binding = mid_go_mutation in {"binding_lost", "posted_event_lost"}
    _dispatch_valid_chatgpt_reviews(queue, count=7 if lose_binding else 6, now=1700000000.0)
    queue.enqueue(TaskRequest(
        task_id="late-cg-7", task_type="review", description="late review",
        branch="agent/pr-7", project="demo",
        context={"agent_override": "chatgpt", "pr_number": 7, "reviewed_sha": "f" * 40, "repo": "org/repo"},
    ))
    queue.enqueue(TaskRequest(
        task_id="late-disp", task_type="implement", description="late dispatcher",
        branch="agent/late-disp", project="demo",
    ))
    queue.set_stop_epoch(True, incident="swap-test", note="test pause")

    app = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app) as client:
        _bind_testclient_to_swap(swap_mod, real_api, client, tmp_path, monkeypatch)
        served_sha = client.get("/health", headers={"X-Agent-Crew-Project": "demo"}).json()["build"]["commit"]

        real_subprocess_run = swap_mod.subprocess.run
        mutated = {"done": False}

        def subprocess_with_mid_go_mutation(command, **kwargs):
            if any("--probe-broker" in str(part) for part in command):
                if mutated["done"]:
                    # Mutate SQLite AFTER go's live API check and BEFORE tasks.db.pre backup.
                    if lose_binding:
                        with sqlite3.connect(db_path) as conn:
                            conn.execute("DELETE FROM task_exec_events WHERE task_id='cg-rev-7' "
                                         "AND event='chatgpt_request_posted'")
                            if mid_go_mutation == "binding_lost":
                                conn.execute("DELETE FROM task_exec_events WHERE task_id='cg-rev-7' "
                                             "AND event='pushed'")
                                conn.execute("UPDATE tasks SET push_at=0, context=json_remove(context, "
                                             "'$.chatgpt_request_comment_id', '$.chatgpt_thread') "
                                             "WHERE task_id='cg-rev-7'")
                    elif mid_go_mutation == "new_unbound_chatgpt":
                        with sqlite3.connect(db_path) as conn:
                            conn.execute(
                                "UPDATE tasks SET status = 'in_progress', claim_source = 'chatgpt_push', "
                                "claimed_via = 'chatgpt_push', claimed_at = ? WHERE task_id = 'late-cg-7'",
                                (time.time(),),
                            )
                            conn.execute(
                                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                                "VALUES ('late-cg-7', 'claimed', ?, ?)",
                                (time.time(), json.dumps({"via": "chatgpt_push"})),
                            )
                    elif mid_go_mutation == "stale_reclaimed_existing":
                        queue.requeue("cg-rev-1", reason="mid_go_requeue")
                        with sqlite3.connect(db_path) as conn:
                            conn.execute(
                                "UPDATE tasks SET status = 'in_progress', claim_source = 'chatgpt_push' "
                                "WHERE task_id = 'cg-rev-1'"
                            )
                    elif mid_go_mutation == "new_dispatcher_claim":
                        with sqlite3.connect(db_path) as conn:
                            conn.execute(
                                "UPDATE tasks SET status = 'in_progress', claim_source = 'dispatcher' "
                                "WHERE task_id = 'late-disp'"
                            )
                return SimpleNamespace(stdout="")
            return real_subprocess_run(command, **kwargs)

        monkeypatch.setattr(swap_mod.subprocess, "run", subprocess_with_mid_go_mutation)
        assert swap_mod.main(["demo", served_sha, "preflight"]) == 0
        mutated["done"] = True

        signalled = []
        monkeypatch.setattr(swap_mod.os, "kill", lambda *args: signalled.append(args))
        with pytest.raises(RuntimeError, match=expected_pattern):
            swap_mod.main(["demo", served_sha, "go", "--decision-id", "T0-TEST"])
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
    swap_mod, _, db_path, queue, real_api = _setup_live_swap_env(tmp_path, monkeypatch)

    # 6 valid bound ChatGPT push reviews + 1 bound cloud_push + 1 http_poll + 1 mcp.
    cg_ids = _dispatch_valid_chatgpt_reviews(queue, count=6, now=time.time() - 3600)
    _dispatch_valid_cloud_task(queue, "cloud-1", session_id="session_01BOUND", now=time.time() - 1800)

    queue.enqueue(TaskRequest(
        task_id="pull-http-1", task_type="implement", description="http pull worker",
        branch="agent/pull-http-1", project="demo",
    ))
    queue.enqueue(TaskRequest(
        task_id="pull-mcp-1", task_type="implement", description="mcp pull worker",
        branch="agent/pull-mcp-1", project="demo",
        # #1102/#1171: Gemini only claims implement tasks explicitly bound via agent_override.
        context={"agent_override": "gemini"},
    ))
    queue.enqueue(TaskRequest(
        task_id="orphan-unknown", task_type="implement", description="legacy",
        branch="agent/orphan-unknown", project="demo",
    ))
    queue.enqueue(TaskRequest(
        task_id="disp-1", task_type="implement", description="local dispatcher",
        branch="agent/disp-1", project="demo",
    ))

    pulled_http = queue.dequeue(agent="codex", role="implementer", claimed_via="http_poll")
    assert pulled_http is not None and pulled_http.task_id == "pull-http-1"
    pulled_mcp = queue.dequeue(agent="gemini", role="implementer", claimed_via="mcp")
    assert pulled_mcp is not None and pulled_mcp.task_id == "pull-mcp-1"
    queue.set_stop_epoch(True, incident="swap-test", note="test pause")

    expected_carried_ids = sorted([*cg_ids, "cloud-1", "pull-http-1", "pull-mcp-1"])
    before_snapshots = {tid: _snapshot_task_row(queue, tid) for tid in expected_carried_ids}
    assert before_snapshots["cg-rev-1"]["status"] == "in_progress"
    assert before_snapshots["cg-rev-1"]["claim_source"] == "chatgpt_push"
    assert before_snapshots["cg-rev-1"]["execution"]["lease_owner"] == "chatgpt:cg-rev-1"
    assert before_snapshots["cloud-1"]["execution"]["lease_owner"] == "cloud:cloud-1"
    assert before_snapshots["pull-http-1"]["claim_source"] == "http_poll"
    assert before_snapshots["pull-mcp-1"]["claim_source"] == "mcp"
    assert len(queue.list_in_progress_by_dispatch_channel(cr.DISPATCH_CHANNEL)) == 6
    assert len(queue.list_in_progress_by_dispatch_channel(cc.DISPATCH_CHANNEL)) == 1

    # First server instance: verify real /tasks?status=in_progress + /tasks/orphans + /tasks/{id}.
    app1 = create_app(
        db_path, project="demo", identity_required=True,
        pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app1) as client:
        tasks_resp = client.get("/tasks?status=in_progress",
                                headers={"X-Agent-Crew-Project": "demo"})
        assert tasks_resp.status_code == 200
        tasks_json = tasks_resp.json()
        assert len(tasks_json) == 9
        assert all("claim_source" not in row for row in tasks_json)

        orphans_resp = client.get("/tasks/orphans",
                                  headers={"X-Agent-Crew-Project": "demo"})
        assert orphans_resp.status_code == 200
        orphans_json = orphans_resp.json()
        assert orphans_json["in_progress"] == 9
        assert {r["task_id"]: r["claim_source"] for r in orphans_json["tasks"]} == {
            **{tid: "chatgpt_push" for tid in cg_ids},
            "cloud-1": "cloud_push",
            "pull-http-1": "http_poll",
            "pull-mcp-1": "mcp",
        }

        _bind_testclient_to_swap(swap_mod, real_api, client, tmp_path, monkeypatch)
        served_sha = client.get("/health", headers={"X-Agent-Crew-Project": "demo"}).json()["build"]["commit"]

        # Preflight against the real server succeeds and prints/records all 9 carried leases.
        assert swap_mod.main(["demo", served_sha, "preflight"]) == 0
        out = capsys.readouterr().out
        assert "CARRIED_LEASES count=9" in out
        assert "task_id=cg-rev-1 claim_source=chatgpt_push" in out
        assert "task_id=cloud-1 claim_source=cloud_push" in out
        assert "task_id=pull-http-1 claim_source=http_poll" in out
        assert "task_id=pull-mcp-1 claim_source=mcp" in out

        # Go against the real server succeeds (including tasks.db.pre snapshot revalidation).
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
        assert "CARRIED_LEASES count=9" in go_out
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
        # Verify _requeue_orphans() reset the dispatcher row, while leaving all bound
        # chatgpt_push, cloud_push, http_poll, and mcp rows completely untouched.
        assert queue.get_task_status("disp-1") == "pending"
        assert queue.get_task_claim_source("disp-1") == ""
        for tid in expected_carried_ids:
            assert _snapshot_task_row(queue, tid) == before_snapshots[tid]
        assert sorted(t.task_id for t in queue.list_in_progress_by_dispatch_channel(cr.DISPATCH_CHANNEL)) == sorted(cg_ids)
        assert [t.task_id for t in queue.list_in_progress_by_dispatch_channel(cc.DISPATCH_CHANNEL)] == ["cloud-1"]

        # Post against the restarted real server verifies counts + pending + carried leases.
        _bind_testclient_to_swap(swap_mod, real_api, client2, tmp_path, monkeypatch)
        monkeypatch.setattr(swap_mod, "listener_pid", lambda _port: os.getpid())
        assert swap_mod.main(["demo", served_sha, "post"]) == 0
        post_out = capsys.readouterr().out
        assert "CARRIED_LEASES count=9" in post_out
        assert "POST_OK" in post_out
