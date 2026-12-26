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


# ── review chain walking (PR #1398 delta review 6512174162 / #1425) ────


def _seed_review(q, task_id, *, prev=None, pr=PR, repo=REPO,
                 include_pr=True, include_repo=True, reviewed_sha=None,
                 complete=True, context=None):
    import hashlib
    sha = reviewed_sha or hashlib.sha1(task_id.encode()).hexdigest()
    ctx = {"risk_tier": 1, "reviewed_sha": sha}
    if include_pr and pr is not None:
        ctx["pr_number"] = pr
    if include_repo:
        ctx["repo"] = repo
    if prev is not None:
        ctx["prev_task_id"] = prev
    if context:
        ctx.update(context)
    q.enqueue(TaskRequest(
        task_id=task_id, task_type="review", description="prior review",
        branch="agent/1397", pr_number=pr if include_pr else None, context=ctx))
    if complete:
        q.submit_result(task_id, TaskResult(
            task_id=task_id, status="completed", summary="approved",
            verdict="approve", findings=[],
            pr_number=pr if include_pr else None))
    return task_id


def _seed_test_row(q, task_id="test-1397", *, prev="impl-1397", pr=PR, repo=REPO):
    ctx = {"risk_tier": 1, "pr_number": pr, "repo": repo}
    if prev is not None:
        ctx["prev_task_id"] = prev
    q.enqueue(TaskRequest(
        task_id=task_id, task_type="test", description="test run",
        branch="agent/1397", pr_number=pr, context=ctx))
    return task_id


def _post_review_on_endpoint(endpoint, db, *, task_id="review-delta",
                             prev=None, pr=PR, repo=REPO, op="op-1397-chain"):
    if endpoint == "tasks":
        with TestClient(create_app(db_path=str(db), watchdog_disabled=True,
                                   anomaly_disabled=True,
                                   push_fn=lambda *a, **k: None)) as c:
            return _post_review(c, task_id=task_id, prev=prev, pr=pr, repo=repo)
    assert endpoint == "work_intents"
    ctx = {"reviewed_sha": HEAD, "issue": 1397, "risk_tier": 1}
    if prev is not None:
        ctx["prev_task_id"] = prev
    task = {
        "task_id": task_id, "task_type": "review", "description": "delta review",
        "branch": "agent/1397", "project": "agent_crew", "pr_number": pr,
        "context": ctx,
    }
    intent = _intent(task, op=op)
    intent["repo"] = repo
    intent["risk_tier"] = 1
    with TestClient(create_app(str(db), project="agent_crew", pane_map={},
                               watchdog_disabled=True, anomaly_disabled=True,
                               identity_required=False,
                               push_fn=lambda *a, **k: None,
                               coordinator_notify_fn=lambda message: True)) as c:
        return c.post("/work-intents/admit", json=intent)


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
def test_single_hop_delta_review_is_admitted(tmp_path, monkeypatch, endpoint):
    """#1425 shape: delta/base-sync review -> prior review -> implement."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "fix-1397-xr1-cl")
    _seed_review(q, "review-fix-1397-xr1-cl-r1", prev="fix-1397-xr1-cl")

    r = _post_review_on_endpoint(
        endpoint, db, task_id="review-fix-1397-xr1-cl-r1-bs1",
        prev="review-fix-1397-xr1-cl-r1")
    assert r.status_code == 201, r.text
    stored = q.get_task("review-fix-1397-xr1-cl-r1-bs1")
    assert stored is not None
    assert stored.context["prev_task_id"] == "review-fix-1397-xr1-cl-r1"


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
def test_multi_hop_delta_review_is_admitted(tmp_path, monkeypatch, endpoint):
    """Multi-hop base-sync review chain descending from an implement row."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "impl-1397")
    _seed_review(q, "review-r1", prev="impl-1397")
    _seed_review(q, "review-r1-bs1", prev="review-r1")
    _seed_review(q, "review-r1-bs2", prev="review-r1-bs1")

    r = _post_review_on_endpoint(
        endpoint, db, task_id="review-r1-bs3", prev="review-r1-bs2")
    assert r.status_code == 201, r.text
    stored = q.get_task("review-r1-bs3")
    assert stored is not None
    assert stored.context["prev_task_id"] == "review-r1-bs2"


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("missing_tail", [False, True])
def test_orphan_review_chain_is_refused(tmp_path, monkeypatch, endpoint, missing_tail):
    """A chain of reviews with no implement ancestor stays refused."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _seed_review(q, "review-orphan-1", prev="impl-missing" if missing_tail else None)
    _seed_review(q, "review-orphan-2", prev="review-orphan-1")

    r = _post_review_on_endpoint(endpoint, db, prev="review-orphan-2")
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("cycle_kind", ["self_incoming", "self_stored", "two_hop"])
def test_review_cycle_is_refused(tmp_path, monkeypatch, endpoint, cycle_kind):
    """Cycles in prev_task_id never loop and are refused."""
    import json
    import sqlite3
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    if cycle_kind == "self_incoming":
        prev = "review-delta"
    elif cycle_kind == "self_stored":
        _seed_review(q, "review-self", prev="review-self")
        prev = "review-self"
    else:
        _seed_review(q, "review-cyc-a", prev="review-cyc-b")
        _seed_review(q, "review-cyc-b", prev="review-cyc-a")
        with sqlite3.connect(db) as conn:
            row = conn.execute(
                "SELECT context FROM tasks WHERE task_id='review-cyc-a'").fetchone()
            ctx = json.loads(row[0])
            ctx["prev_task_id"] = "review-cyc-b"
            conn.execute("UPDATE tasks SET context=? WHERE task_id='review-cyc-a'",
                         (json.dumps(ctx),))
        prev = "review-cyc-b"

    r = _post_review_on_endpoint(endpoint, db, task_id="review-delta", prev=prev)
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("chained", [False, True])
def test_test_parent_direct_or_chained_is_refused(tmp_path, monkeypatch, endpoint, chained):
    """A test row is never a valid direct parent or intermediate ancestor."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "impl-1397")
    _seed_test_row(q, "test-1397", prev="impl-1397")
    if chained:
        _seed_review(q, "review-over-test", prev="test-1397")
        prev = "review-over-test"
    else:
        prev = "test-1397"

    r = _post_review_on_endpoint(endpoint, db, prev=prev)
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("where", ["intermediate_other_pr", "ancestor_other_pr", "intermediate_no_pr"])
def test_cross_pr_hop_in_review_chain_is_refused(tmp_path, monkeypatch, endpoint, where):
    """Every hop in a review chain must belong to the same PR."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    if where == "intermediate_other_pr":
        _impl(q, "impl-1397", pr=PR)
        _seed_review(q, "review-r1", prev="impl-1397", pr=PR + 1)
    elif where == "ancestor_other_pr":
        _impl(q, "impl-1397", pr=PR + 1)
        _seed_review(q, "review-r1", prev="impl-1397", pr=PR)
    else:
        _impl(q, "impl-1397", pr=PR)
        _seed_review(q, "review-r1", prev="impl-1397", include_pr=False)

    r = _post_review_on_endpoint(endpoint, db, prev="review-r1")
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("where", [
    "intermediate_other_repo",
    "ancestor_other_repo",
    "intermediate_missing_repo",
    "intermediate_unparseable_repo",
])
def test_cross_repo_hop_in_review_chain_is_refused(tmp_path, monkeypatch, endpoint, where):
    """Every hop in a review chain must verify against the declared repo."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    if where == "intermediate_other_repo":
        _impl(q, "impl-1397", repo=REPO)
        _seed_review(q, "review-r1", prev="impl-1397", repo="truhojunbot-tech/athena")
    elif where == "ancestor_other_repo":
        _impl(q, "impl-1397", repo="truhojunbot-tech/athena")
        _seed_review(q, "review-r1", prev="impl-1397", repo=REPO)
    elif where == "intermediate_missing_repo":
        _impl(q, "impl-1397", repo=REPO)
        _seed_review(q, "review-r1", prev="impl-1397", repo="")
    else:
        _impl(q, "impl-1397", repo=REPO)
        _seed_review(q, "review-r1", prev="impl-1397", repo="athena")

    r = _post_review_on_endpoint(endpoint, db, prev="review-r1")
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("bad_link", ["", "   ", 123])
def test_blank_or_non_string_hop_link_is_refused(tmp_path, monkeypatch, endpoint, bad_link):
    """A blank or non-string prev_task_id on an intermediate review is refused."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _seed_review(q, "review-bad-link", prev=bad_link)

    r = _post_review_on_endpoint(endpoint, db, prev="review-bad-link")
    _assert_refused(r, q, task_id="review-delta")


@pytest.mark.parametrize("endpoint", ["tasks", "work_intents"])
@pytest.mark.parametrize("target", ["intermediate_review", "implement_ancestor"])
@pytest.mark.parametrize("corruption", ["quarantine", "invalid_json"])
def test_malformed_stored_row_on_any_hop_is_refused(
    tmp_path, monkeypatch, endpoint, target, corruption,
):
    """MalformedStoredRow on an intermediate review or ancestor returns 422, not 500."""
    import sqlite3
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "impl-1397")
    _seed_review(q, "review-r1", prev="impl-1397")

    corrupt_id = "review-r1" if target == "intermediate_review" else "impl-1397"
    with sqlite3.connect(db) as conn:
        if corruption == "quarantine":
            conn.execute("UPDATE tasks SET quarantine_field='context' WHERE task_id=?",
                         (corrupt_id,))
        else:
            conn.execute("UPDATE tasks SET context='{not-json' WHERE task_id=?",
                         (corrupt_id,))

    r = _post_review_on_endpoint(endpoint, db, prev="review-r1")
    _assert_refused(r, q, task_id="review-delta")


def test_delta_review_without_repo_admits_matching_chain_and_refuses_cross_repo(
    tmp_path, monkeypatch,
):
    """A review with no declared repo still checks PR and rejects conflicting hop repos."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "impl-ok", repo=REPO)
    _seed_review(q, "review-ok", prev="impl-ok", repo=REPO)
    r_ok = _post_review_on_endpoint(
        "tasks", db, task_id="review-delta-ok", prev="review-ok", repo="")
    assert r_ok.status_code == 201, r_ok.text

    _impl(q, "impl-other-repo", repo="truhojunbot-tech/athena")
    _seed_review(q, "review-mismatch", prev="impl-other-repo", repo=REPO)
    r_bad = _post_review_on_endpoint(
        "tasks", db, task_id="review-delta-bad", prev="review-mismatch", repo="")
    _assert_refused(r_bad, q, task_id="review-delta-bad")


def test_work_intent_empty_task_repo_still_enforces_intent_repo(tmp_path, monkeypatch):
    """Blank task.context.repo cannot clear the work-intent's declared repo."""
    monkeypatch.setenv("AGENT_CREW_REVIEW_LINEAGE_REQUIRED", "1")
    db = tmp_path / "tasks.db"
    q = TaskQueue(str(db))
    _impl(q, "impl-athena", repo="truhojunbot-tech/athena")
    _seed_review(q, "review-athena", prev="impl-athena", repo="truhojunbot-tech/athena")
    task = _intent_review(prev="review-athena")
    task["context"]["repo"] = ""
    with _intent_app(db) as c:
        r = c.post("/work-intents/admit", json=_intent(task))
    _assert_refused(r, q, task_id="review-intent")
