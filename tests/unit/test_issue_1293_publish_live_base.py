"""#1293: compare receipt boundary against live base tip and allow one republish."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, pause, script_tester as st
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.github import (
    independent_review_succeeded as real_consumer,
    merge_pr as real_merge,
    publish_independent_review_status as real_publish,
)
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_1100_publication_boundary import STRICT, SUCCESS
from tests.unit.test_issue_1100_suite_receipt import expected, green, run_case
from tests.unit.test_issue_959_replay_merge import merge_case  # noqa: F401


def _fake_gh(pull_fn, ref_fn, calls, *, protection=lambda: STRICT, status=SUCCESS):
    """Route GitHub API calls with independent pulls.base.sha vs git/ref/heads/<ref>."""
    def run(args, *a, **kw):
        calls.append(args)
        url = args[-1]
        if url.endswith("/protection/required_status_checks"):
            data = protection()
            if isinstance(data, SimpleNamespace):
                return data
            return SimpleNamespace(
                returncode=1 if data is None else 0,
                stdout=json.dumps(data or {}),
                stderr="HTTP 502",
            )
        if "/git/ref/heads/" in url:
            branch = url.split("/git/ref/heads/", 1)[1]
            res = ref_fn(branch)
            if isinstance(res, SimpleNamespace):
                return res
            if res is None:
                return SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502")
            return SimpleNamespace(returncode=0, stdout=json.dumps(res), stderr="")
        if url.endswith("/status") and status is not None:
            return SimpleNamespace(returncode=0, stdout=json.dumps(status), stderr="")
        if args[:3] == ["gh", "pr", "merge"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if "-X" in args and "POST" in args and "/statuses/" in url:
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        pull = pull_fn()
        if isinstance(pull, SimpleNamespace):
            return pull
        return SimpleNamespace(returncode=0, stdout=json.dumps(pull), stderr="")

    return run


def _make_pass_record(run_case_fn, head_sha):
    record = run_case_fn(green)
    record["head_sha"] = record["receipt"]["head_sha"] = head_sha
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"}
    )
    return record


# ── Part 1: live base tip in receipt_boundary ─────────────────────────────────


def test_receipt_boundary_allows_stale_pr_base_when_live_ref_matches(monkeypatch):
    """PR #1285: pulls.base.sha is stale, but git/ref/heads/main == tested base."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    head_sha = "a" * 40
    live_base = "b" * 40
    stale_pr_base = "0" * 40
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": stale_pr_base},
                "head": {"sha": head_sha},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": live_base},
            },
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": head_sha, "base_sha": live_base}
    )
    assert evidence["reason"] == ""
    assert evidence["current_base_sha"] == live_base
    assert evidence["current_head_sha"] == head_sha
    assert evidence["pr_base_sha"] == stale_pr_base
    assert any(c[-1] == "repos/owner/repo/git/ref/heads/main" for c in calls)


def test_receipt_boundary_supports_slash_base_branch(monkeypatch):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    head_sha = "a" * 40
    live_base = "b" * 40
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "release/1", "sha": "0" * 40},
                "head": {"sha": head_sha},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": live_base},
            },
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 7, {"head_sha": head_sha, "base_sha": live_base}
    )
    assert evidence["reason"] == ""
    assert any(c[-1] == "repos/owner/repo/git/ref/heads/release/1" for c in calls)
    assert any(
        c[-1] == "repos/owner/repo/branches/release%2F1/protection/required_status_checks"
        for c in calls
    )


def test_receipt_boundary_refuses_when_live_base_moved_even_if_pr_base_matches(monkeypatch):
    """Main truly moved after the test: must refuse base_changed even if pulls.base.sha was old."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    head_sha = "a" * 40
    tested_base = "b" * 40
    moved_main = "c" * 40
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": tested_base},
                "head": {"sha": head_sha},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": moved_main},
            },
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": head_sha, "base_sha": tested_base}
    )
    assert evidence["reason"] == "base_changed"
    assert evidence["current_base_sha"] == moved_main


def test_receipt_boundary_refuses_head_changed(monkeypatch):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": "0" * 40},
                "head": {"sha": "f" * 40},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": "b" * 40},
            },
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": "a" * 40, "base_sha": "b" * 40}
    )
    assert evidence["reason"] == "head_changed"


@pytest.mark.parametrize(
    "bad_ref_response",
    [
        None,
        SimpleNamespace(returncode=1, stdout="", stderr="HTTP 500"),
        SimpleNamespace(returncode=0, stdout="not-json", stderr=""),
        [{"ref": "refs/heads/main/extra", "object": {"type": "commit", "sha": "b" * 40}}],
        {"ref": "refs/heads/other", "object": {"type": "commit", "sha": "b" * 40}},
        {"ref": "refs/heads/main", "object": {"type": "tag", "sha": "b" * 40}},
        {"ref": "refs/heads/main", "object": {"sha": "b" * 40}},
        {"object": {"type": "commit", "sha": "b" * 40}},
        {"ref": "refs/heads/main", "object": {"type": "commit", "sha": ""}},
        {"ref": "refs/heads/main", "object": {}},
    ],
)
def test_receipt_boundary_fails_closed_when_base_ref_lookup_fails(monkeypatch, bad_ref_response):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": "b" * 40},
                "head": {"sha": "a" * 40},
            },
            lambda _branch: bad_ref_response,
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": "a" * 40, "base_sha": "b" * 40}
    )
    assert evidence["reason"] == "receipt_boundary_unavailable"


@pytest.mark.parametrize("bad_base_ref", ["", None, "../main", "main/..", "/main", "a//b", "main branch"])
def test_receipt_boundary_fails_closed_on_invalid_base_ref(monkeypatch, bad_base_ref):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": bad_base_ref, "sha": "b" * 40},
                "head": {"sha": "a" * 40},
            },
            lambda _branch: pytest.fail("should not query git/ref for invalid branch name"),
            calls,
        ),
    )
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": "a" * 40, "base_sha": "b" * 40}
    )
    assert evidence["reason"] == "receipt_boundary_unavailable"


@pytest.mark.parametrize("missing_base", [None, "", "   "])
def test_receipt_boundary_refuses_missing_tested_base(monkeypatch, missing_base):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    evidence = github.receipt_boundary(
        "owner/repo", 1285, {"head_sha": "a" * 40, "base_sha": missing_base}
    )
    assert evidence["reason"] == "receipt_missing"


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_http_publishes_on_first_completion_with_stale_pr_base(
    merge_case, run_case, monkeypatch, leave_to_coordinator
):
    """Acceptance: test rebased on current main publishes on first completion even if pulls.base.sha is stale."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _make_pass_record(run_case, head["sha"])
    inputs = expected(record)
    stale_pr_base = "0" * 40
    assert stale_pr_base != inputs["base_sha"]

    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("duplicate suite"))
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github, "merge_pr", real_merge)
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": stale_pr_base},
                "head": {"sha": head["sha"]},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": inputs["base_sha"]},
            },
            calls,
        ),
    )

    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post(
            "/tasks/test-959/result",
            json={
                "task_id": "test-959",
                "status": "completed",
                "summary": "PASS",
                "pr_number": 959,
                "error_info": {"script_test": record},
            },
            headers={"X-Agent-Crew-Project": "project"},
        )
    assert response.status_code == 200, response.text
    assert sum("state=success" in c for c in calls) == 1
    assert not any("state=pending" in c for c in calls)
    merges = [c for c in calls if c[:3] == ["gh", "pr", "merge"]]
    assert len(merges) == (0 if leave_to_coordinator else 1)


def test_http_refuses_when_test_receipt_has_no_base(merge_case, run_case, monkeypatch):
    """Failure case: no recorded test base is refused, never assumed."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = _make_pass_record(run_case, head["sha"])
    inputs = expected(record)
    record["base_sha"] = ""
    record["receipt"]["base_sha"] = ""
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"}
    )

    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github, "merge_pr", real_merge)
    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": inputs["base_sha"]},
                "head": {"sha": head["sha"]},
            },
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": inputs["base_sha"]},
            },
            calls,
        ),
    )

    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post(
            "/tasks/test-959/result",
            json={
                "task_id": "test-959",
                "status": "completed",
                "summary": "PASS",
                "pr_number": 959,
                "error_info": {"script_test": record},
            },
            headers={"X-Agent-Crew-Project": "project"},
        )
    assert response.status_code == 200
    assert not any("state=success" in c for c in calls)
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in calls)
    assert queue.get_task_context("impl-959")["merge_test_gate"]["error"] == "base_changed"


# ── Part 2: re-publish refused same-head receipt without a new suite ──────────


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_previously_refused_receipt_once_without_new_suite(
    merge_case, run_case, monkeypatch, leave_to_coordinator
):
    """A previously refused same-head receipt can be re-published once without a new suite."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    queue.submit_result(
        "impl-959",
        st.TaskResult(task_id="impl-959", status="completed", summary="implemented #959"),
    )
    record = _make_pass_record(run_case, head["sha"])
    inputs = expected(record)
    live = {"base_tip": inputs["base_sha"], "ref_available": False}

    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("must not re-run suite"))
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (live["base_tip"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github, "merge_pr", real_merge)

    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {
                "base": {"ref": "main", "sha": "0" * 40},
                "head": {"sha": head["sha"]},
            },
            lambda branch: (
                {"ref": f"refs/heads/{branch}", "object": {"type": "commit", "sha": live["base_tip"]}}
                if live["ref_available"]
                else None
            ),
            calls,
        ),
    )

    record_dispatch_provenance(queue, "test-959")
    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        # First attempt fails closed because git/ref lookup is unavailable.
        r1 = client.post(
            "/tasks/test-959/result",
            json={
                "task_id": "test-959",
                "status": "completed",
                "summary": "PASS",
                "pr_number": 959,
                "error_info": {"script_test": record},
            },
            headers=headers,
        )
        assert r1.status_code == 200
        assert not any("state=success" in c for c in calls)
        assert any("state=pending" in c for c in calls)
        assert queue.get_task("impl-959").status == "needs_human"
        assert (
            queue.get_task_context("impl-959")["merge_test_gate"]["error"]
            == "receipt_boundary_unavailable"
        )

        # Boundary now holds; re-publish the same receipt without running any new suite.
        live["ref_available"] = True
        calls.clear()
        r2 = client.post("/tasks/test-959/republish", headers=headers)
        assert r2.status_code == 200, r2.text
        body2 = r2.json()
        assert body2["republished"] is True
        assert body2["outcome"] == ("published" if leave_to_coordinator else "merged")
        assert sum("state=success" in c for c in calls) == 1
        merges = [c for c in calls if c[:3] == ["gh", "pr", "merge"]]
        assert len(merges) == (0 if leave_to_coordinator else 1)

        # Implement row was restored from needs_human back to completed with original summary.
        impl = queue.get_task("impl-959")
        assert impl.status == "completed"
        assert impl.summary == "implemented #959"
        assert impl.context["merge_test_gate"]["resolved"] == body2["outcome"]

        # Second republish on the same receipt is refused — never publishes twice.
        calls.clear()
        r3 = client.post("/tasks/test-959/republish", headers=headers)
        assert r3.status_code == 200
        body3 = r3.json()
        assert body3["republished"] is False
        assert body3["reason"] in ("already_merged", "already_published", "already_republished")
        assert calls == []


def test_republish_restores_legacy_pre_fix_parked_row(merge_case, run_case, monkeypatch):
    """PR #1285 scenario: already parked before this fix (no previous_summary/parked keys)."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    record = _make_pass_record(run_case, head["sha"])
    inputs = expected(record)

    # Simulate pre-fix state: test-959 completed with PASS, external_op failed base_changed,
    # impl-959 parked as needs_human with legacy merge_test_gate (tested_head_sha only).
    queue.submit_result(
        "test-959",
        st.TaskResult(
            task_id="test-959",
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": record},
        ),
    )
    queue.external_op_reserve("merge:pr:959", 959)
    queue.external_op_mark(
        "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
    )
    queue.mark_needs_human(
        "impl-959",
        "base_changed",
        {
            "merge_test_gate": {
                "error": "base_changed",
                "pr_number": 959,
                "reason": "base_changed",
                "tested_base_sha": inputs["base_sha"],
                "tested_head_sha": head["sha"],
                "current_base_sha": "0" * 40,
                "current_head_sha": head["sha"],
            }
        },
    )

    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("must not re-run suite"))
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)

    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {"base": {"ref": "main", "sha": "0" * 40}, "head": {"sha": head["sha"]}},
            lambda branch: {
                "ref": f"refs/heads/{branch}",
                "object": {"type": "commit", "sha": inputs["base_sha"]},
            },
            calls,
        ),
    )

    with TestClient(app) as client:
        resp = client.post("/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["republished"] is True
    assert resp.json()["outcome"] == "published"
    assert sum("state=success" in c for c in calls) == 1
    assert queue.get_task("impl-959").status == "completed"


@pytest.mark.parametrize("failure_mode,expected_reason", [
    ("main_moved", "base_changed"),
    ("head_moved", "head_changed"),
    ("ref_lookup_failed", "receipt_boundary_unavailable"),
])
def test_republish_still_refuses_when_boundary_fails(
    merge_case, run_case, monkeypatch, failure_mode, expected_reason
):
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = _make_pass_record(run_case, head["sha"])
    inputs = expected(record)

    queue.submit_result(
        "test-959",
        st.TaskResult(
            task_id="test-959",
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": record},
        ),
    )
    queue.external_op_reserve("merge:pr:959", 959)
    queue.external_op_mark(
        "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
    )
    queue.mark_needs_human(
        "impl-959",
        "base_changed",
        {"merge_test_gate": {"error": "base_changed", "pr_number": 959, "head_sha": head["sha"]}},
    )

    live_head = "e" * 40 if failure_mode == "head_moved" else head["sha"]
    live_base = "d" * 40 if failure_mode == "main_moved" else inputs["base_sha"]
    head["sha"] = live_head

    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (live_base, live_head))
    monkeypatch.setattr(
        st,
        "expected_receipt",
        lambda repo, base_sha, head_sha, state: {**inputs, "base_sha": base_sha, "head_sha": head_sha},
    )
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github, "merge_pr", real_merge)

    calls = []
    monkeypatch.setattr(
        github.subprocess,
        "run",
        _fake_gh(
            lambda: {"base": {"ref": "main", "sha": inputs["base_sha"]}, "head": {"sha": live_head}},
            lambda branch: (
                None
                if failure_mode == "ref_lookup_failed"
                else {"ref": f"refs/heads/{branch}", "object": {"type": "commit", "sha": live_base}}
            ),
            calls,
        ),
    )

    with TestClient(app) as client:
        resp = client.post("/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["republished"] is False
    assert body["outcome"] == "refused"
    assert body["reason"] == expected_reason
    assert not any("state=success" in c for c in calls)
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in calls)
    assert queue.get_task("impl-959").status == "needs_human"


def test_republish_refuses_unknown_paused_and_non_test(merge_case):
    queue, app, _, _, _ = merge_case
    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        assert client.post("/tasks/does-not-exist/republish", headers=headers).status_code == 404

        non_test = client.post("/tasks/impl-959/republish", headers=headers)
        assert non_test.status_code == 200
        assert non_test.json()["republished"] is False
        assert non_test.json()["reason"] == "not_test_task"

        incomplete = client.post("/tasks/test-959/republish", headers=headers)
        assert incomplete.status_code == 200
        assert incomplete.json()["republished"] is False
        assert incomplete.json()["reason"] == "test_not_completed"

        queue.set_stop_epoch(True)
        paused = client.post("/tasks/test-959/republish", headers=headers)
        assert paused.status_code == 200
        assert paused.json()["republished"] is False
        assert paused.json()["reason"] == "paused"


def test_republish_refuses_already_published_superseded_and_attempt_cap(
    merge_case, run_case, monkeypatch
):
    from agent_crew.protocol import TaskRequest

    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    record = _make_pass_record(run_case, head["sha"])
    queue.submit_result(
        "test-959",
        st.TaskResult(
            task_id="test-959",
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": record},
        ),
    )
    headers = {"X-Agent-Crew-Project": "project"}

    # Already published (left to coordinator -> external_op skipped).
    queue.external_op_reserve("merge:pr:959", 959)
    queue.external_op_mark("merge:pr:959", "skipped")
    with TestClient(app) as client:
        r_pub = client.post("/tasks/test-959/republish", headers=headers)
        assert r_pub.status_code == 200
        assert r_pub.json()["republished"] is False
        assert r_pub.json()["reason"] == "already_published"

        # Exhausted attempt cap (attempt == 3).
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed"
        )
        for _ in range(3):
            queue.external_op_mark(
                "merge:pr:959",
                "failed",
                last_error=f"head={head['sha']} base_changed",
                inc_attempt=True,
            )
        r_cap = client.post("/tasks/test-959/republish", headers=headers)
        assert r_cap.status_code == 200
        assert r_cap.json()["republished"] is False
        assert r_cap.json()["reason"] == "merge_attempt_cap"

        # Superseded review is also refused.
        queue.enqueue(
            TaskRequest(
                task_id="review-959-r2",
                task_type="review",
                description="newer review",
                branch="fix/959",
                project="project",
                context={"superseded_review": "review-959", "pr_number": 959, "risk_tier": 1},
            )
        )
        r_sup = client.post("/tasks/test-959/republish", headers=headers)
        assert r_sup.status_code == 200
        assert r_sup.json()["republished"] is False
        assert r_sup.json()["reason"] == "parent_cancelled_or_superseded"
