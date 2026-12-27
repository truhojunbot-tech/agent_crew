"""#1459: named replacement of non-final timed_out rows and WIP stash restore via replaces_task_id."""
from __future__ import annotations

import asyncio
import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew import server
from agent_crew.cea import wiring
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    LateResultRejected,
    TaskQueue,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    denied,
    exhausted,
    extra,
    signed_queue,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)
from tests.unit.test_issue_1296_successor_identity import BINDING, HEAD_A, named


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _worktree(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    _git(wt, "init", "-q", "-b", "main")
    _git(wt, "config", "user.email", "t@example.com")
    _git(wt, "config", "user.name", "t")
    (wt / "app.py").write_text("value = 1\n")
    _git(wt, "add", "app.py")
    _git(wt, "commit", "-qm", "base")
    return wt


def _stash(wt, task_id):
    (wt / "app.py").write_text("value = 2\n")
    (wt / "wip_note.py").write_text("saved = True\n")
    sha = server._stash_dirty_worktree(str(wt), task_id)
    assert sha
    assert not (wt / "wip_note.py").exists()
    return sha


def _simulate_timeout(
    queue: TaskQueue,
    task_id: str,
    *,
    status: str = "timed_out",
    kind: str = "timeout",
    reason: str = "dispatcher_idle_timeout",
    final: object = False,
    summary: str | None = None,
    worktree_base_sha: str | None = HEAD_A,
    dispatcher_failed: bool = False,
    agent: str = "codex",
    extra_error_info: dict | None = None,
) -> None:
    """Reproduce a dispatched attempt ended by the dispatcher on timeout."""
    claimed = queue.dequeue(agent=agent, role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == task_id
    patch = {"worktree_base_sha": worktree_base_sha} if worktree_base_sha else None
    queue.record_dispatch(
        task_id, channel="subprocess", agent=agent, target="pid:14590",
        context_patch=patch,
    )
    error_info = {"kind": kind, "reason": reason}
    if final is not None:
        error_info["final"] = final
    if extra_error_info:
        error_info.update(extra_error_info)
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status=status,
            summary=summary if summary is not None else f"{reason} (last output 600.1s ago)",
            error_info=error_info,
        ),
        expected_status="in_progress",
        dispatcher_failed=dispatcher_failed,
    )


def _setup_xr1(q, monkeypatch, head=HEAD_A):
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    exhausted(q)
    q.enqueue(extra("xr1"))


@pytest.mark.parametrize("kind,reason", [
    ("timeout", "dispatcher_idle_timeout"),
    ("timeout", "dispatcher_timeout"),
    ("agent_failed", "dispatcher_idle_timeout"),
])
def test_non_final_timed_out_row_admits_named_replacement(q, tmp_path, monkeypatch, kind, reason):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(q, "xr1", kind=kind, reason=reason, final=False)

    # Confirm the row really carries the server-written timed_out result event.
    state = q.get_exec_state("xr1")
    result_events = [e for e in state["events"] if e["event"] == "result"]
    assert len(result_events) == 1
    assert result_events[0]["outcome"] == "timed_out"

    # Without a signed named grant (plain replaces_task_id), timed_out stays refused.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-plain", replaces_task_id="xr1"))

    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    assert queue.enqueue(named()) == "rep"
    admissions = [
        e for e in q.get_exec_state("root")["events"]
        if e["event"] == "lineage_extra_round_admitted"
    ]
    assert admissions[-1]["replacement_kind"] == "named_post_spawn"
    assert admissions[-1]["replaces_task_id"] == "xr1"
    assert admissions[-1]["admitted_task_id"] == "rep"


def test_non_final_timed_out_child_can_be_evidence_ref(q, tmp_path, monkeypatch):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(q, "xr1", kind="timeout", reason="dispatcher_idle_timeout", final=False)

    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    req = named()
    req.context["technical_extra_round"] = {
        **req.context["technical_extra_round"],
        "failure_rca": {
            **req.context["technical_extra_round"]["failure_rca"],
            "evidence_ref": "xr1",
        },
    }
    assert queue.enqueue(req) == "rep"


@pytest.mark.parametrize("status,kind,reason,final,dispatcher_failed", [
    ("timed_out", "timeout", "dispatcher_idle_timeout", True, False),
    ("timed_out", "timeout", "dispatcher_idle_timeout", None, False),
    ("timed_out", "timeout", "dispatcher_timeout", True, False),
    ("failed", "timeout", "transient_max_retries", True, True),
    ("failed", "timeout", "dispatcher_idle_timeout", True, True),
])
def test_final_or_unspecified_timeout_stays_refused(
    q, tmp_path, monkeypatch, status, kind, reason, final, dispatcher_failed
):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(
        q, "xr1", status=status, kind=kind, reason=reason,
        final=final, dispatcher_failed=dispatcher_failed,
    )
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    denied(queue, named(), "invalid_replacement_target:final_timeout")
    assert queue.get_task("rep") is None


def test_non_final_failed_timeout_admits_named_replacement(q, tmp_path, monkeypatch):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(
        q, "xr1", status="failed", kind="timeout", reason="dispatcher_idle_timeout",
        final=False, dispatcher_failed=True,
    )
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    assert queue.enqueue(named()) == "rep"


@pytest.mark.parametrize("tamper,expected_refusal", [
    ("context_commit", "commit_recorded"),
    ("summary_commit", "commit_recorded"),
    ("late_result", "worker_result_or_commit"),
    ("result_posted_event", "worker_result_or_commit"),
    ("second_result_event", "worker_result_or_commit"),
    ("mismatched_result_at", "worker_result_or_commit"),
    ("completed_outcome", "worker_result_or_commit"),
])
def test_timed_out_with_worker_result_or_commit_stays_refused(
    q, tmp_path, monkeypatch, tamper, expected_refusal
):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(
        q, "xr1",
        summary=("pushed abcdef1234567" if tamper == "summary_commit" else None),
    )
    if tamper == "context_commit":
        q.patch_context("xr1", {"commit": "c" * 40})
    elif tamper == "late_result":
        with pytest.raises(LateResultRejected):
            q.submit_result("xr1", TaskResult(task_id="xr1", status="failed", summary="late worker"))
    elif tamper == "result_posted_event":
        q.record_exec_event("xr1", "result_posted")
    elif tamper == "second_result_event":
        q.record_exec_event("xr1", "result", status="failed", outcome="failed")
    elif tamper == "mismatched_result_at":
        with q._connect() as conn:
            conn.execute(
                "UPDATE task_exec_events SET at = at - 5.0 "
                "WHERE task_id='xr1' AND event='result'"
            )
    elif tamper == "completed_outcome":
        with q._connect() as conn:
            conn.execute(
                "UPDATE task_exec_events SET fields = ? "
                "WHERE task_id='xr1' AND event='result'",
                (json.dumps({"status": "completed", "outcome": "completed"}),),
            )

    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])
    denied(queue, named(), expected_refusal)
    assert queue.get_task("rep") is None


def test_same_review_and_finding_cannot_be_admitted_twice(q, tmp_path, monkeypatch):
    _setup_xr1(q, monkeypatch)
    _simulate_timeout(q, "xr1", final=False)

    first_dir = tmp_path / "first"
    first_dir.mkdir()
    queue = signed_queue(q, first_dir, binding=BINDING, principals=["alfred"])
    assert queue.enqueue(named()) == "rep"

    # Second replacement targeting the same timed-out row is refused even with its own DR.
    second_dir = tmp_path / "second"
    second_dir.mkdir()
    second_binding = ("replace", REPO, "1081", "root", "review", "7207904048", "xr1", "rep-2")
    signed2 = signed_queue(q, second_dir, binding=second_binding, principals=["alfred"])
    queue2 = TaskQueue(q.db_path, cea_providers=signed2._cea_providers)
    req2 = named()
    req2.task_id = "rep-2"
    denied(queue2, req2, "replaces_task_id_already_used")

    # Plain extra round and second replacement stay refused after rep completes.
    q.submit_result("rep", TaskResult(task_id="rep", status="completed", summary="done"))
    denied(queue2, req2, "replaces_task_id_already_used")
    denied(q, extra("xr-dup"), "review_already_used")


def test_restore_task_wip_uses_replaces_task_id_when_retry_of_absent(tmp_path):
    wt = _worktree(tmp_path)
    sha = _stash(wt, "impl-timed-out")
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="impl-timed-out", task_type="implement", description="work",
        branch="main", project="demo", context={},
    ))
    queue.annotate_error_info("impl-timed-out", {"wip_stash": sha})
    queue.enqueue(TaskRequest(
        task_id="impl-replacement", task_type="implement", description="resume",
        branch="main", project="demo", context={"replaces_task_id": "impl-timed-out"},
    ))
    replacement = queue.get_task("impl-replacement")
    restored = server._restore_task_wip(queue, replacement, str(wt))

    assert restored == sha
    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "wip_note.py").read_text() == "saved = True\n"
    assert queue.get_task("impl-replacement").error_info["wip_restored"] == sha
    events = [
        e for e in queue.get_exec_state("impl-replacement")["events"]
        if e["event"] == "wip_restored"
    ]
    assert len(events) == 1
    assert events[0]["wip_stash"] == sha
    assert events[0]["source_task_id"] == "impl-timed-out"


def test_restore_task_wip_prefers_retry_of_and_skips_already_restored_source(tmp_path):
    wt = _worktree(tmp_path)
    sha_replace = _stash(wt, "src-replace")
    (wt / "app.py").write_text("value = 3\n")
    sha_retry = server._stash_dirty_worktree(str(wt), "src-retry")
    assert sha_retry and sha_retry != sha_replace

    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    for tid, sha in (("src-replace", sha_replace), ("src-retry", sha_retry)):
        queue.enqueue(TaskRequest(
            task_id=tid, task_type="implement", description="work",
            branch="main", project="demo", context={},
        ))
        queue.annotate_error_info(tid, {"wip_stash": sha})

    queue.enqueue(
        TaskRequest(
            task_id="impl-both", task_type="implement", description="resume",
            branch="main", project="demo",
            context={"retry_of": "src-retry", "replaces_task_id": "src-replace"},
        ),
        ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    )
    assert server._restore_task_wip(queue, queue.get_task("impl-both"), str(wt)) == sha_retry
    assert (wt / "app.py").read_text() == "value = 3\n"

    # If the replaces_task_id source already restored its stash, skip re-applying it.
    _git(wt, "reset", "--hard", "HEAD")
    _git(wt, "clean", "-fd")
    queue.annotate_error_info("src-replace", {"wip_restored": sha_replace})
    queue.enqueue(TaskRequest(
        task_id="impl-already-restored", task_type="implement", description="resume",
        branch="main", project="demo",
        context={"replaces_task_id": "src-replace"},
    ))
    assert server._restore_task_wip(queue, queue.get_task("impl-already-restored"), str(wt)) == ""
    assert (wt / "app.py").read_text() == "value = 1\n"


def test_e2e_timed_out_replacement_over_http_restores_wip_stash(q, tmp_path, monkeypatch):
    wt = _worktree(tmp_path)
    head_sha = _git(wt, "rev-parse", "HEAD")
    _setup_xr1(q, monkeypatch, head=head_sha)

    # Worker edits worktree, then times out with non-final dispatcher_idle_timeout and stash saved.
    sha = _stash(wt, "xr1")
    _simulate_timeout(
        q, "xr1", kind="timeout", reason="dispatcher_idle_timeout",
        final=False, worktree_base_sha=head_sha,
        extra_error_info={"wip_stash": sha, "wip_worktree": str(wt)},
    )
    assert (wt / "app.py").read_text() == "value = 1\n"
    assert not (wt / "wip_note.py").exists()

    # Configure HTTP server with signed authority for `rep` replacing `xr1`.
    providers = signed_queue(q, tmp_path, binding=BINDING, principals=["alfred"])._cea_providers
    monkeypatch.setattr(wiring, "install_from_env", lambda **kw: wiring.Wiring(providers=providers))
    monkeypatch.setenv("AGENT_CREW_DELIVERY", "push")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setattr(server, "_resolve_tmux_pane_target", lambda target: target)
    monkeypatch.setattr(server, "_pane_alive_for_push", lambda pane: True)

    def prepare(*args, **kwargs):
        _git(wt, "reset", "--hard", "HEAD")
        _git(wt, "clean", "-fd")
        return head_sha

    monkeypatch.setattr(server, "_prepare_worktree_for_task", prepare)
    app = server.create_app(
        db_path=str(q.db_path),
        pane_map={"implementer": "%1459", "gemini": "%1459", "codex": "%1459"},
        worktree_map={"implementer": str(wt)},
        push_fn=lambda *args: None,
        watchdog_disabled=True,
        anomaly_disabled=True,
        project="agent_crew",
    )

    class ProviderBoundary(Exception):
        pass

    with TestClient(app) as client:
        req = named()
        assert "retry_of" not in req.context
        resp = client.post(
            "/tasks", json=req.__dict__,
            headers={"X-Agent-Crew-Project": "agent_crew"},
        )
        assert resp.status_code == 201, resp.text

        # Second admission for the same review/finding is refused.
        dup = named()
        dup.task_id = "rep-dup"
        resp_dup = client.post(
            "/tasks", json=dup.__dict__,
            headers={"X-Agent-Crew-Project": "agent_crew"},
        )
        assert resp_dup.status_code == 409
        assert resp_dup.json()["detail"]["reason"] == "replaces_task_id_already_used"

        # Dispatch replacement and stop right at provider launch boundary.
        dispatched_task = q.dequeue(role="implementer")
        assert dispatched_task is not None and dispatched_task.task_id == "rep"
        with monkeypatch.context() as patcher:
            patcher.setattr(
                server, "_ensure_role_protocol",
                lambda *a, **k: (_ for _ in ()).throw(ProviderBoundary()),
            )
            with pytest.raises(ProviderBoundary):
                asyncio.run(app.state.dispatch_task(dispatched_task, "implementer"))

    assert (wt / "app.py").read_text() == "value = 2\n"
    assert (wt / "wip_note.py").read_text() == "saved = True\n"
    rep_row = q.get_task("rep")
    assert rep_row.error_info["wip_restored"] == sha
    wip_events = [
        e for e in q.get_exec_state("rep")["events"]
        if e["event"] == "wip_restored"
    ]
    assert len(wip_events) == 1
    assert wip_events[0]["wip_stash"] == sha
    assert wip_events[0]["source_task_id"] == "xr1"
