"""Successor slots require the same PR and signed, single-use named grants."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew.cea import wiring
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    GRANT,
    REPO,
    exhausted,
    extra,
    signed_queue,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose the shared pytest fixture
)

HEAD_A = "a" * 40
HEAD_B = "b" * 40
BINDING = ("replace", REPO, "1081", "root", "review", "7207904048", "xr1", "rep")


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)


def _simulate_post_spawn_failure(
    queue: TaskQueue,
    task_id: str,
    *,
    kind: str = "provider_limit",
    reason: str | None = None,
    worktree_base_sha: str | None = HEAD_A,
    agent: str = "codex",
) -> None:
    """Reproduce a live claimed -> dispatched -> dispatcher_failed attempt."""
    reason = reason or kind
    claimed = queue.dequeue(agent=agent, role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == task_id
    patch = {"worktree_base_sha": worktree_base_sha} if worktree_base_sha else None
    queue.record_dispatch(
        task_id, channel="subprocess", agent=agent, target="pid:12345",
        context_patch=patch,
    )
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status="failed",
            summary=reason,
            error_info={"kind": kind, "reason": reason, "final": True},
        ),
        expected_status="in_progress",
        dispatcher_failed=True,
    )


def test_predispatch_force_failed_no_artifact_unchanged_head_releases_slot(q, monkeypatch):
    """Pending force_failed/no_artifact releases ONLY with verified unchanged head."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    assert q.force_fail_pending(
        "xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"}
    ) == "implement"
    assert q.enqueue(extra("xr1-rep", replaces_task_id="xr1")) == "xr1-rep"


def test_predispatch_moved_head_retains_slot(q, monkeypatch):
    """D: pre-dispatch failure where PR head moved since admission retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending("xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"})

    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


@pytest.mark.parametrize("admit_head,live_head", [
    ("", HEAD_A),
    (HEAD_A, ""),
    ("", ""),
])
def test_predispatch_unknown_head_retains_slot(q, monkeypatch, admit_head, live_head):
    """Verdict finding 1: unknown admission head or unknown live head retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: admit_head)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending("xr1", "no_artifact", {"kind": "no_artifact", "reason": "no_artifact"})

    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: live_head)
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_predispatch_posted_result_retains_slot(q, monkeypatch):
    """E: pre-dispatch failure with a posted worker result retains slot."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.submit_result("xr1", TaskResult(task_id="xr1", status="failed", summary="failed"))

    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_predispatch_single_use_even_after_replacement_voids(q, monkeypatch):
    """G + verdict finding 2: a second cited replacement for the same void row
    is refused even after the first replacement itself becomes void_predispatch."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    q.force_fail_pending(
        "xr1", "provider_limit", {"kind": "provider_limit", "reason": "provider_limit"}
    )
    assert q.enqueue(extra("xr1-rep1", replaces_task_id="xr1")) == "xr1-rep1"

    # First replacement also fails pre-dispatch.
    q.force_fail_pending(
        "xr1-rep1", "provider_limit", {"kind": "provider_limit", "reason": "provider_limit"}
    )

    # Re-citing xr1 must STILL be refused durably.
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_already_used"):
        q.enqueue(extra("xr1-rep2", replaces_task_id="xr1"))

    # Chaining another auto-void onto the replacement itself is also refused.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep3", replaces_task_id="xr1-rep1"))


def test_post_spawn_quota_exit_stays_spent_without_named_grant(q, monkeypatch):
    """B + reconciliation item 1: any dispatched attempt stays spent regardless
    of provider_limit, no commit, and unchanged head."""
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    _simulate_post_spawn_failure(q, "xr1", kind="provider_limit")

    # Even citing context.replaces_task_id without grant.replaces_task_id is refused.
    with pytest.raises(gate.LineageHumanGateError, match="review_already_used"):
        q.enqueue(extra("xr1-rep", replaces_task_id="xr1"))


def test_http_admission_rejects_client_spoofed_admission_head_sha(q):
    with TestClient(create_app(str(q.db_path), project="agent_crew")) as client:
        req = task("spoof", admission_head_sha=HEAD_A)
        resp = client.post(
            "/tasks", json=req.__dict__,
            headers={"X-Agent-Crew-Project": "agent_crew"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"] == "reserved_context_key:admission_head_sha"


def named(**context):
    grant = dict(GRANT, authorizer="agent_crew", replaces_task_id="xr1")
    return task("rep", prev_task_id="review", technical_extra_round=grant,
                capability_id="lineage_design_round", replaces_task_id="xr1", **context)


def failed_child(q, monkeypatch, dispatched=True):
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    q.enqueue(extra("xr1"))
    if dispatched:
        _simulate_post_spawn_failure(q, "xr1")
    else:
        q.force_fail_pending("xr1", "no_artifact", {"kind": "no_artifact"})


@pytest.mark.parametrize("dispatched", [False, True])
@pytest.mark.parametrize("case", ["other_pr", "moved", "unknown_repo", "other_repo",
                                  "unknown_pr", "conflict", "incoming_conflict"])
def test_identity(q, monkeypatch, tmp_path, dispatched, case):
    failed_child(q, monkeypatch, dispatched)
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])
    pr = 2222 if case in ("other_pr", "moved") else 1090
    if case == "moved":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head",
                            lambda self, t, ctx: HEAD_B if ctx["pr_number"] == 1090 else HEAD_A)
    edits = {
        "unknown_repo": "context=json_remove(context,'$.repo')",
        "other_repo": "context=json_set(context,'$.repo','another/repo')",
        "unknown_pr": "pr_number=NULL, context=json_remove(context,'$.pr_number')",
        "conflict": "pr_number=2222",
    }
    if case in edits:
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET " + edits[case] + " WHERE task_id='xr1'")
    req = named(pr_number=pr) if dispatched else extra("rep", replaces_task_id="xr1", pr_number=pr)
    if case == "incoming_conflict":
        req.pr_number = 2222
        with pytest.raises(ValueError, match="task pr_number differs"):
            queue.enqueue(req)
    else:
        with pytest.raises(gate.LineageHumanGateError):
            queue.enqueue(req)
    assert queue.get_task("rep") is None


@pytest.mark.parametrize("index", range(1, 8))
def test_wrong_signed_binding(q, monkeypatch, tmp_path, index):
    failed_child(q, monkeypatch)
    binding = list(BINDING)
    binding[index] = "other"
    queue = signed_queue(q, tmp_path, binding=binding, principals=["agent_crew"])
    with pytest.raises(gate.LineageHumanGateError, match="design_authority"):
        queue.enqueue(named())


def test_wrong_principal(q, monkeypatch, tmp_path):
    failed_child(q, monkeypatch)
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["coordinator"])
    with pytest.raises(gate.LineageHumanGateError, match="design_authority"):
        queue.enqueue(named())


def test_malformed_context_blocks_replacement_without_spending_grant(q, tmp_path, monkeypatch):
    failed_child(q, monkeypatch)
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
            "project, receipt_id) VALUES ('broken', 'implement', 'd', 'not json', 'completed', "
            "1.0, 'agent_crew', 'r-broken')"
        )

    request = named()
    receipt = queue.authorize_task(request).receipt
    with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
        queue.enqueue_with_receipt(request, receipt)
    assert queue.get_task("rep") is None

    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context='{}' WHERE task_id='broken'")
    assert queue.enqueue_with_receipt(request, receipt) == "rep"


def test_signed_once(q, tmp_path, monkeypatch):
    failed_child(q, monkeypatch)
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])

    # Race the grant after all four queues have committed their receipts.
    # Otherwise setup writes can exhaust the admission snapshot retries.
    ready = Barrier(4, timeout=30)
    enqueue_with_receipt = TaskQueue.enqueue_with_receipt

    def race(self, *args, **kwargs):
        ready.wait()
        return enqueue_with_receipt(self, *args, **kwargs)

    def attempt(_):
        local = TaskQueue(q.db_path, cea_providers=queue._cea_providers)
        try:
            return local.enqueue(named())
        except gate.LineageHumanGateError as exc:
            return exc.reason

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=4) as pool:
        patch.setattr(TaskQueue, "enqueue_with_receipt", race)
        results = list(pool.map(attempt, range(4)))
    assert results.count("rep") == 1
    assert results.count("replaces_task_id_already_used") == 3
    assert attempt(None) == "replaces_task_id_already_used"


@pytest.mark.parametrize("verified", [False, True])
def test_http_authority(q, monkeypatch, tmp_path, verified):
    failed_child(q, monkeypatch)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    # Historical dispatched rows may have only a worktree baseline.
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context, '$.admission_head_sha') "
                     "WHERE task_id='xr1'")
    providers = {}
    if verified:
        providers = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])._cea_providers
    monkeypatch.setattr(wiring, "install_from_env", lambda **kw: wiring.Wiring(providers=providers))
    with TestClient(create_app(str(q.db_path), project="agent_crew")) as client:
        def post(req):
            return client.post("/tasks", json=req.__dict__,
                               headers={"X-Agent-Crew-Project": "agent_crew"})

        response = post(named())
        if not verified:
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "design_authority:unverified"
            assert q.get_task("rep") is None
            return
        assert response.status_code == 201, response.text
        retry = named()
        retry.task_id = "another"
        response = post(retry)
        assert response.status_code == 409
        assert response.json()["detail"]["reason"] == "replaces_task_id_already_used"


def test_named_moved_head(q, monkeypatch, tmp_path):
    failed_child(q, monkeypatch)
    queue = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)
    with pytest.raises(gate.LineageHumanGateError, match="unknown_or_moved_pr_head"):
        queue.enqueue(named())


def test_wrong_target(q, monkeypatch, tmp_path):
    failed_child(q, monkeypatch)
    signed = signed_queue(q, tmp_path, binding=BINDING, principals=["agent_crew"])
    queue = TaskQueue(q.db_path, cea_providers=signed._cea_providers)
    req = named()
    req.context["technical_extra_round"]["replaces_task_id"] = "other"
    with pytest.raises(gate.LineageHumanGateError, match="replaces_task_id_mismatch"):
        queue.enqueue(req)
    req.task_id = "wrong-child"
    req.context["replaces_task_id"] = "other"
    with pytest.raises(gate.LineageHumanGateError, match="invalid_replaces_task_id"):
        queue.enqueue(req)
