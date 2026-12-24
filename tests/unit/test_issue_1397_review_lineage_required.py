"""#1397: an HTTP review must name the implement/fix row it reviews.

athena#1552/#1553/#1557 were review rows posted with no ``prev_task_id``.
No implementer lineage owned them, so their results drove cascades nothing
bounded. POST /tasks now refuses such a review with 422
``REVIEW_WITHOUT_LINEAGE``. Server-created reviews (cascade, re-review at a
new head) are enqueued in-process and keep passing.
"""

import pytest
from fastapi.testclient import TestClient

from agent_crew import pipeline
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app

pytestmark = pytest.mark.review_lineage

PR = 1397
REPO = "truhojunbot-tech/agent_crew"
HEAD = "a" * 40


def _open(pr):
    return "open"


@pytest.fixture
def q(tmp_db):
    return TaskQueue(tmp_db)


@pytest.fixture
def client(tmp_db):
    with TestClient(create_app(db_path=tmp_db, watchdog_disabled=True,
                               anomaly_disabled=True,
                               push_fn=lambda *a, **k: None)) as c:
        yield c


def _impl(q, task_id="impl-1397", *, pr=PR, repo=REPO, context=None):
    ctx = {"risk_tier": 1, "repo": repo, **(context or {})}
    q.enqueue(TaskRequest(task_id=task_id, task_type="implement",
                          description="implement", branch="agent/1397", context=ctx))
    q.submit_result(task_id, TaskResult(task_id=task_id, status="completed",
                                        summary="done", pr_number=pr))
    return task_id


def _post_review(client, task_id="review-manual", *, prev=None, pr=PR, repo=REPO):
    ctx = {"reviewed_sha": HEAD, "repo": repo}
    if prev is not None:
        ctx["prev_task_id"] = prev
    return client.post("/tasks", json={
        "task_id": task_id, "task_type": "review", "description": "review",
        "branch": "agent/1397", "priority": 3, "pr_number": pr,
        "context": ctx, "project": ""})


def _assert_refused(r, q, task_id="review-manual"):
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["error"] == "REVIEW_WITHOUT_LINEAGE"
    assert q.get_task(task_id) is None


def test_manual_review_without_prev_is_refused(client, q):
    """The athena#1553 shape: a bare review row on a PR."""
    _assert_refused(_post_review(client), q)


def test_review_with_missing_prev_row_is_refused(client, q):
    _assert_refused(_post_review(client, prev="impl-does-not-exist"), q)


@pytest.mark.parametrize("task_type", ["test", "review"])
def test_review_whose_prev_is_not_implement_is_refused(client, q, task_type):
    q.enqueue(TaskRequest(task_id=f"{task_type}-parent", task_type=task_type,
                          description="d", branch="agent/1397", pr_number=PR,
                          context={"risk_tier": 1, "pr_number": PR, "repo": REPO}))
    _assert_refused(_post_review(client, prev=f"{task_type}-parent"), q)


def test_review_whose_prev_is_on_another_pr_is_refused(client, q):
    _impl(q, pr=PR + 1)
    _assert_refused(_post_review(client, prev="impl-1397"), q)


def test_review_whose_prev_is_on_another_repo_is_refused(client, q):
    _impl(q, repo="truhojunbot-tech/athena")
    _assert_refused(_post_review(client, prev="impl-1397"), q)


def test_review_whose_prev_has_no_known_pr_is_refused(client, q):
    """An implement row with no PR anywhere cannot be shown to be this PR's."""
    q.enqueue(TaskRequest(task_id="impl-no-pr", task_type="implement",
                          description="d", branch="agent/1397",
                          context={"risk_tier": 1, "repo": REPO}))
    _assert_refused(_post_review(client, prev="impl-no-pr"), q)


def test_review_of_its_implement_row_is_admitted(client, q):
    """The loop.enqueue_review HTTP shape: prev is the implement on this PR."""
    _impl(q)
    r = _post_review(client, prev="impl-1397")
    assert r.status_code == 201, r.text
    assert q.get_task("review-manual").context["prev_task_id"] == "impl-1397"


def test_cascade_review_fix_and_rereview_keep_lineage(client, q):
    """Server-created rows are unchanged under the gate, and a fix row is a
    valid parent for an HTTP review on the same PR."""
    impl = _impl(q)
    review = pipeline.auto_enqueue_review(q, impl, PR, pr_state_fn=_open)
    assert isinstance(review, str)
    assert q.get_task(review).context["prev_task_id"] == impl
    q.submit_result(review, TaskResult(
        task_id=review, status="completed", summary="request_changes: fix it",
        verdict="request_changes", findings=["HIGH a.py:1 - broken"], pr_number=PR))
    fix = pipeline.auto_enqueue_fix(q, review, pr_state_fn=_open)
    assert isinstance(fix, str) and q.get_task(fix).task_type == "implement"
    q.submit_result(fix, TaskResult(task_id=fix, status="completed",
                                    summary="fixed", pr_number=PR))

    r = _post_review(client, prev=fix)
    assert r.status_code == 201, r.text

    # Re-review at a new head keeps the superseded review as its parent and
    # is not routed through HTTP admission, so the gate does not refuse it.
    rereview = pipeline.requeue_review_at_head(
        q, "review-manual", PR, "b" * 40, q.get_task("review-manual").context,
        project=q.queue_project)
    assert isinstance(rereview, str)
    assert q.get_task(rereview).context["prev_task_id"] == "review-manual"


def test_flag_off_restores_old_behaviour(client, q, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "0")
    r = _post_review(client)
    assert r.status_code == 201, r.text
    assert q.get_task("review-manual") is not None


def test_review_without_pr_is_not_this_gate(client, q):
    """A review with no PR is refused earlier, by the pr_number requirement."""
    r = client.post("/tasks", json={
        "task_id": "review-no-pr", "task_type": "review", "description": "d",
        "branch": "agent/1397", "context": {"risk_tier": 1}, "project": ""})
    assert r.status_code == 422
    assert r.json()["detail"] == "review/test requires pr_number"


# ── review round 1 (review-impl-1397-review-lineage-cx-r0) ──────────────


@pytest.mark.parametrize("prev", ["", "   ", 123])
def test_blank_or_non_string_prev_is_refused(client, q, prev):
    _assert_refused(_post_review(client, prev=prev), q)


def test_quarantined_parent_is_refused_not_a_500(client, q, tmp_db):
    import sqlite3
    _impl(q)
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("UPDATE tasks SET quarantine_field='context' WHERE task_id='impl-1397'")
    _assert_refused(_post_review(client, prev="impl-1397"), q)


@pytest.mark.parametrize("review_repo,prev_repo", [
    ("truhojunbot-tech/athena/", REPO),     # unparseable on the review side
    ("athena", REPO),
    (REPO, "athena"),                       # unparseable on the parent side
    (REPO, ""),                             # declared repo, parent names none
])
def test_unverifiable_repo_is_refused(client, q, review_repo, prev_repo):
    _impl(q, repo=prev_repo)
    _assert_refused(_post_review(client, prev="impl-1397", repo=review_repo), q)


def test_review_without_repo_is_checked_on_pr_only(client, q):
    """crew enqueue review names no repo; the PR match is still required."""
    _impl(q)
    r = _post_review(client, prev="impl-1397", repo="")
    assert r.status_code == 201, r.text


def test_pr_only_in_contexts_on_both_sides_is_admitted(client, q):
    q.enqueue(TaskRequest(task_id="impl-ctx-pr", task_type="implement",
                          description="d", branch="agent/1397",
                          context={"risk_tier": 1, "repo": REPO, "pr_number": PR}))
    r = client.post("/tasks", json={
        "task_id": "review-manual", "task_type": "review", "description": "review",
        "branch": "agent/1397", "priority": 3, "project": "",
        "context": {"reviewed_sha": HEAD, "repo": REPO, "pr_number": PR,
                    "prev_task_id": "impl-ctx-pr"}})
    assert r.status_code == 201, r.text


def _intent_app(db):
    return TestClient(create_app(str(db), project="agent_crew", pane_map={},
                                 watchdog_disabled=True, anomaly_disabled=True,
                                 identity_required=False,
                                 coordinator_notify_fn=lambda message: True))


def _intent(task, op="op-1397"):
    return {"external_operation_id": op, "project": "agent_crew", "repo": REPO,
            "issue": 1397, "coordinator_identity": "coordinator",
            "coordinator_session": "session-1", "priority": 3, "risk_tier": 2,
            "execution_slo_s": 10, "task": task}


def _intent_review(prev=None):
    ctx = {"reviewed_sha": HEAD, "issue": 1397, "risk_tier": 2}
    if prev is not None:
        ctx["prev_task_id"] = prev
    return {"task_id": "review-intent", "task_type": "review", "description": "review",
            "branch": "agent/1397", "project": "agent_crew", "pr_number": PR,
            "context": ctx}


def test_work_intent_review_without_lineage_is_refused(tmp_path):
    db = tmp_path / "tasks.db"
    with _intent_app(db) as c:
        r = c.post("/work-intents/admit", json=_intent(_intent_review()))
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["error"] == "REVIEW_WITHOUT_LINEAGE"
    assert TaskQueue(str(db)).get_task("review-intent") is None


def test_work_intent_review_is_checked_against_the_intent_repo(tmp_path):
    """The intent's repo is the review's repo: a parent on another repo fails."""
    db = tmp_path / "tasks.db"
    with _intent_app(db) as c:
        _impl(TaskQueue(str(db)), repo="truhojunbot-tech/athena")
        r = c.post("/work-intents/admit", json=_intent(_intent_review(prev="impl-1397")))
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["error"] == "REVIEW_WITHOUT_LINEAGE"
