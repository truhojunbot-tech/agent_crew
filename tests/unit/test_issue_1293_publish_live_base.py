"""#1293: compare receipt boundary against live base tip and allow one republish."""

import json
import sqlite3
import time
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
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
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


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_restores_legacy_pre_fix_parked_row(
    merge_case, run_case, monkeypatch, leave_to_coordinator
):
    """PR #1285 scenario: already parked before this fix (no previous_summary/parked keys)."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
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
    monkeypatch.setattr(github, "merge_pr", real_merge)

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
    assert resp.json()["settled"] is True
    assert resp.json()["outcome"] == ("published" if leave_to_coordinator else "merged")
    assert sum("state=success" in c for c in calls) == 1
    merges = [c for c in calls if c[:3] == ["gh", "pr", "merge"]]
    assert len(merges) == (0 if leave_to_coordinator else 1)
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
        {
            "merge_test_gate": {
                "error": "base_changed",
                "pr_number": 959,
                "head_sha": head["sha"],
                "review_task_id": "review-959",
                "test_task_id": "test-959",
                "tested_head_sha": head["sha"],
                "tested_base_sha": inputs["base_sha"],
                "receipt_digest": record["receipt"]["digest"],
            }
        },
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


# ── Part 3: PR #1434 review findings (admission, pinning, settlement/recovery) ──


def _synthetic_pass_record(head_sha: str, base_sha: str = "b" * 40, *, tree_hash: str = "t" * 40):
    receipt = {
        "version": 1,
        "outcome": "PASSED",
        "head_sha": head_sha,
        "base_sha": base_sha,
        "tree_hash": tree_hash,
        "suite_command": "pytest -q",
        "env_fingerprint": "e" * 64,
        "counts": {"passed": 3, "failed": 0, "new_failures": 0},
    }
    receipt["digest"] = st._receipt_digest(receipt)
    return {
        "outcome": "PASSED",
        "head_sha": head_sha,
        "base_sha": base_sha,
        "receipt": receipt,
    }


def _seed_refused_republish_state(
    queue: TaskQueue,
    head_sha: str,
    record: dict,
    *,
    reason: str = "base_changed",
    legacy: bool = False,
    test_task_id: str = "test-959",
):
    queue.submit_result(
        "impl-959",
        st.TaskResult(task_id="impl-959", status="completed", summary="implemented #959"),
    )
    queue.submit_result(
        test_task_id,
        st.TaskResult(
            task_id=test_task_id,
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": record},
        ),
    )
    queue.external_op_reserve("merge:pr:959", 959)
    queue.external_op_mark(
        "merge:pr:959", "failed", last_error=f"head={head_sha} {reason}", inc_attempt=True
    )
    if legacy:
        gate = {
            "error": reason,
            "pr_number": 959,
            "reason": reason,
            "tested_base_sha": record["receipt"]["base_sha"],
            "tested_head_sha": head_sha,
            "current_base_sha": "0" * 40,
            "current_head_sha": head_sha,
        }
    else:
        gate = {
            "error": reason,
            "pr_number": 959,
            "head_sha": head_sha,
            "review_task_id": "review-959",
            "test_task_id": test_task_id,
            "tested_head_sha": head_sha,
            "tested_base_sha": record["receipt"]["base_sha"],
            "receipt_digest": record["receipt"]["digest"],
            "parked": True,
            "previous_summary": "implemented #959",
            "reason": reason,
        }
    queue.mark_needs_human("impl-959", reason, {"merge_test_gate": gate})


def _insert_sibling_test_row(
    queue: TaskQueue, source_task_id: str, new_task_id: str, record: dict, *, created_at: float
):
    with sqlite3.connect(queue._db_path) as db:
        row = db.execute("SELECT * FROM tasks WHERE task_id=?", (source_task_id,)).fetchone()
        cols = [c[1] for c in db.execute("PRAGMA table_info(tasks)").fetchall()]
        vals = list(row)
        vals[cols.index("task_id")] = new_task_id
        vals[cols.index("error_info")] = json.dumps({"script_test": record})
        vals[cols.index("created_at")] = created_at
        db.execute(
            f"INSERT INTO tasks ({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))})",
            vals,
        )


def _count_events(queue: TaskQueue, task_id: str, event: str) -> int:
    with sqlite3.connect(queue._db_path) as db:
        return db.execute(
            "SELECT count(*) FROM task_exec_events WHERE task_id=? AND event=?",
            (task_id, event),
        ).fetchone()[0]


def _make_stateful_gh(head_sha: str, base_sha: str):
    """Stateful fake GitHub tracking status posts, merge calls, and live PR/status state."""
    state = {
        "review_status": "pending",
        "pr_state": "open",
        "status_posts": [],
        "merge_calls": [],
    }

    def run(args, *a, **kw):
        url = args[-1]
        if url.endswith("/protection/required_status_checks"):
            return SimpleNamespace(returncode=0, stdout=json.dumps(STRICT), stderr="")
        if "/git/ref/heads/" in url:
            branch = url.split("/git/ref/heads/", 1)[1]
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {"ref": f"refs/heads/{branch}", "object": {"type": "commit", "sha": base_sha}}
                ),
                stderr="",
            )
        if "-X" in args and "POST" in args and any("/statuses/" in str(a) for a in args):
            state["status_posts"].append(args)
            if "state=success" in args:
                state["review_status"] = "success"
            elif "state=pending" in args:
                state["review_status"] = "pending"
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        if url.endswith("/status"):
            payload = {
                "statuses": [
                    {"context": "crew/independent-review", "state": state["review_status"]}
                ]
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        if args[:3] == ["gh", "pr", "merge"]:
            state["merge_calls"].append(args)
            state["pr_state"] = "merged"
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"base": {"ref": "main", "sha": "0" * 40}, "head": {"sha": head_sha}}
            ),
            stderr="",
        )

    return state, run


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize(
    "case,expected_reason",
    [
        ("no_prior_op", "no_prior_refusal"),
        ("skipped_other_head", "no_prior_refusal"),
        ("failed_other_head", "no_prior_refusal"),
        ("done_op", "already_merged"),
        ("reserved_op", "publish_in_progress"),
        ("ci_error_hold", "unrelated_hold"),
        ("bookkeeping_crash_hold", "unrelated_hold"),
        ("conformance_block_hold", "unrelated_hold"),
        ("missing_gate_on_impl", "no_prior_refusal"),
        ("resolved_gate", "already_republished"),
        ("wrong_test_id_gate", "refusal_mismatch"),
        ("wrong_review_id_gate", "refusal_mismatch"),
        ("wrong_digest_gate", "refusal_mismatch"),
        ("wrong_base_gate", "refusal_mismatch"),
    ],
)
def test_republish_rejects_absent_unrelated_ops_and_holds_without_mutating_outbox(
    merge_case, monkeypatch, leave_to_coordinator, case, expected_reason
):
    """Finding 1: positive matching prior refusal is required; outbox stays untouched on rejection."""
    queue, app, head, merges, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    other_head = "9" * 40
    queue.submit_result(
        "impl-959",
        st.TaskResult(task_id="impl-959", status="completed", summary="implemented #959"),
    )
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

    base_gate = {
        "error": "base_changed",
        "pr_number": 959,
        "head_sha": head["sha"],
        "review_task_id": "review-959",
        "test_task_id": "test-959",
        "tested_head_sha": head["sha"],
        "tested_base_sha": record["receipt"]["base_sha"],
        "receipt_digest": record["receipt"]["digest"],
    }

    if case == "no_prior_op":
        pass
    elif case == "skipped_other_head":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark("merge:pr:959", "skipped", last_error=f"head={other_head} hold")
    elif case == "failed_other_head":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={other_head} base_changed", inc_attempt=True
        )
    elif case == "done_op":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark("merge:pr:959", "done")
    elif case == "reserved_op":
        queue.external_op_reserve("merge:pr:959", 959)
    elif case == "ci_error_hold":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} CI error: flake", inc_attempt=True
        )
    elif case == "bookkeeping_crash_hold":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959", "base_changed", {"merge_test_gate": {**base_gate, "stage": "reserve"}}
        )
    elif case == "conformance_block_hold":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959",
            "failed",
            last_error=f"head={head['sha']} conformance gate BLOCK on PR #959",
            inc_attempt=True,
        )
        queue.mark_needs_human(
            "impl-959",
            "conformance gate BLOCK on PR #959",
            {"conformance_gate": {"merge_allowed": False, "error": "conformance gate BLOCK on PR #959"}},
        )
    elif case == "missing_gate_on_impl":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
    elif case == "resolved_gate":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959", "base_changed", {"merge_test_gate": {**base_gate, "resolved": "published"}}
        )
    elif case == "wrong_test_id_gate":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959", "base_changed", {"merge_test_gate": {**base_gate, "test_task_id": "test-other"}}
        )
    elif case == "wrong_review_id_gate":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959",
            "base_changed",
            {"merge_test_gate": {**base_gate, "review_task_id": "review-other"}},
        )
    elif case == "wrong_digest_gate":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959",
            "base_changed",
            {"merge_test_gate": {**base_gate, "receipt_digest": "f" * 64}},
        )
    elif case == "wrong_base_gate":
        queue.external_op_reserve("merge:pr:959", 959)
        queue.external_op_mark(
            "merge:pr:959", "failed", last_error=f"head={head['sha']} base_changed", inc_attempt=True
        )
        queue.mark_needs_human(
            "impl-959",
            "base_changed",
            {"merge_test_gate": {**base_gate, "tested_base_sha": "c" * 40}},
        )

    before_outbox = queue.outbox_get("test-959")
    published = []
    monkeypatch.setattr(
        github, "publish_independent_review_status", lambda *a, **k: published.append(1) or True
    )
    with TestClient(app) as client:
        resp = client.post("/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["republished"] is False
    assert body["reason"] == expected_reason
    assert queue.outbox_get("test-959") == before_outbox
    assert "suppressed_merge" not in queue.get_task_context("test-959")
    assert published == []
    assert merges == []


@pytest.mark.parametrize(
    "legacy_case,expected_reason",
    [
        ("missing_tested_base", "no_prior_refusal"),
        ("wrong_tested_base", "no_prior_refusal"),
        ("sibling_test_ambiguous", "ambiguous_legacy_refusal"),
        ("two_approving_reviews_ambiguous", "ambiguous_legacy_refusal"),
    ],
)
def test_republish_legacy_1285_gate_rejects_incomplete_or_ambiguous_mapping(
    merge_case, monkeypatch, legacy_case, expected_reason
):
    """Finding 1: pre-fix #1285 legacy gate is admitted only when mapping is unambiguous."""
    queue, app, head, merges, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record, legacy=True)

    if legacy_case == "missing_tested_base":
        queue.mark_needs_human(
            "impl-959",
            "base_changed",
            {
                "merge_test_gate": {
                    "error": "base_changed",
                    "pr_number": 959,
                    "reason": "base_changed",
                    "tested_head_sha": head["sha"],
                }
            },
        )
    elif legacy_case == "wrong_tested_base":
        queue.mark_needs_human(
            "impl-959",
            "base_changed",
            {
                "merge_test_gate": {
                    "error": "base_changed",
                    "pr_number": 959,
                    "reason": "base_changed",
                    "tested_base_sha": "d" * 40,
                    "tested_head_sha": head["sha"],
                }
            },
        )
    elif legacy_case == "sibling_test_ambiguous":
        _insert_sibling_test_row(
            queue, "test-959", "test-959-sibling", record, created_at=time.time() + 1.0
        )
    elif legacy_case == "two_approving_reviews_ambiguous":
        # Insert an older approving review for the same PR+head (review-959 stays latest).
        with sqlite3.connect(queue._db_path) as db:
            row = db.execute("SELECT * FROM tasks WHERE task_id='review-959'").fetchone()
            cols = [c[1] for c in db.execute("PRAGMA table_info(tasks)").fetchall()]
            vals = list(row)
            vals[cols.index("task_id")] = "review-959-older"
            vals[cols.index("created_at")] = 1.0
            vals[cols.index("status_changed_at")] = 1.0
            db.execute(
                f"INSERT INTO tasks ({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))})",
                vals,
            )

    before_outbox = queue.outbox_get("test-959")
    with TestClient(app) as client:
        resp = client.post("/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["republished"] is False
    assert body["reason"] == expected_reason
    assert queue.outbox_get("test-959") == before_outbox
    assert merges == []


@pytest.mark.parametrize("order", ["A_first", "B_first"])
@pytest.mark.parametrize("head_only", [False, True])
def test_pinned_pass_validation_rejects_bad_a_even_with_valid_b_in_either_order(
    merge_case, monkeypatch, order, head_only
):
    """Finding 2: pinned validation targets only A, rejects missing base even on head_only, keeps normal path separate."""
    queue, _, head, _, _ = merge_case
    if head_only:
        monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, "1")
    else:
        monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)

    valid_record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    bad_record = _synthetic_pass_record(head["sha"], base_sha="")
    expected_inputs = {
        "head_sha": head["sha"],
        "base_sha": "b" * 40,
        "tree_hash": "t" * 40,
        "suite_command": "pytest -q",
        "env_fingerprint": "e" * 64,
    }

    # Put A (missing base) and sibling B (valid) under the same review, PR and head in both orders.
    queue.submit_result(
        "test-959",
        st.TaskResult(
            task_id="test-959",
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": bad_record},
        ),
    )
    with sqlite3.connect(queue._db_path) as db:
        db.execute("UPDATE tasks SET created_at=? WHERE task_id='test-959'", (100.0,))
    b_created = 200.0 if order == "A_first" else 50.0
    _insert_sibling_test_row(queue, "test-959", "test-959-valid-b", valid_record, created_at=b_created)

    # Pinned validation for A MUST fail in either order and even on head_only fallback.
    ref_a = {}
    assert not has_pass(
        queue,
        "review-959",
        959,
        head["sha"],
        expected=None if head_only else expected_inputs,
        refusal=ref_a,
        head_only=head_only,
        test_task_id="test-959",
        require_receipt_base=True,
    )
    assert ref_a["reason"] == "missing_tested_base"

    # Pinned validation for B with B's pinned receipt succeeds, and rejects mismatched pin.
    ref_b = {}
    assert has_pass(
        queue,
        "review-959",
        959,
        head["sha"],
        expected=None if head_only else expected_inputs,
        refusal=ref_b,
        head_only=head_only,
        test_task_id="test-959-valid-b",
        pinned_receipt=valid_record["receipt"],
        require_receipt_base=True,
    )
    wrong_pin = dict(valid_record["receipt"], base_sha="c" * 40)
    ref_mismatch = {}
    assert not has_pass(
        queue,
        "review-959",
        959,
        head["sha"],
        expected=None if head_only else expected_inputs,
        refusal=ref_mismatch,
        head_only=head_only,
        test_task_id="test-959-valid-b",
        pinned_receipt=wrong_pin,
        require_receipt_base=True,
    )
    assert ref_mismatch["reason"] == "receipt_mismatch"

    # Normal publication behavior (unpinned) remains separate and still finds valid sibling B.
    ref_normal = {}
    assert has_pass(
        queue,
        "review-959",
        959,
        head["sha"],
        expected=None if head_only else expected_inputs,
        refusal=ref_normal,
        head_only=head_only,
    )


@pytest.mark.parametrize("order", ["A_first", "B_first"])
@pytest.mark.parametrize("rollback_env", ["0", "1"])
def test_republish_http_rejects_missing_base_even_with_valid_sibling_and_head_only(
    merge_case, monkeypatch, order, rollback_env
):
    """Finding 2 end-to-end: /republish rejects test A missing base even if sibling B is valid or rollback=1."""
    queue, app, head, merges, _ = merge_case
    monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, rollback_env)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    valid_record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    bad_record = _synthetic_pass_record(head["sha"], base_sha="")

    queue.submit_result(
        "impl-959",
        st.TaskResult(task_id="impl-959", status="completed", summary="implemented #959"),
    )
    queue.submit_result(
        "test-959",
        st.TaskResult(
            task_id="test-959",
            status="completed",
            summary="PASS",
            pr_number=959,
            error_info={"script_test": bad_record},
        ),
    )
    with sqlite3.connect(queue._db_path) as db:
        db.execute("UPDATE tasks SET created_at=? WHERE task_id='test-959'", (100.0,))
    _insert_sibling_test_row(
        queue, "test-959", "test-959-valid-b", valid_record,
        created_at=200.0 if order == "A_first" else 50.0,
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
                "head_sha": head["sha"],
                "review_task_id": "review-959",
                "test_task_id": "test-959",
                "tested_head_sha": head["sha"],
                "tested_base_sha": "",
                "receipt_digest": bad_record["receipt"]["digest"],
            }
        },
    )

    published = []
    monkeypatch.setattr(
        github, "publish_independent_review_status", lambda *a, **k: published.append(1) or True
    )
    with TestClient(app) as client:
        resp = client.post("/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["republished"] is False
    assert body["reason"] == "missing_tested_base"
    assert published == []
    assert merges == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


def _wire_stateful_republish_env(monkeypatch, head_sha: str, record: dict):
    base_sha = record["receipt"]["base_sha"]
    inputs = {
        "head_sha": head_sha,
        "base_sha": base_sha,
        "tree_hash": record["receipt"]["tree_hash"],
        "suite_command": record["receipt"]["suite_command"],
        "env_fingerprint": record["receipt"]["env_fingerprint"],
    }
    gh_state, gh_run = _make_stateful_gh(head_sha, base_sha)
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("must not re-run suite"))
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (base_sha, head_sha))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: gh_state["pr_state"])
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: head_sha)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github, "merge_pr", real_merge)
    monkeypatch.setattr(github.subprocess, "run", gh_run)
    return gh_state


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_settlement_fault_before_commit_takeover_and_duplicate_post(
    merge_case, monkeypatch, leave_to_coordinator
):
    """Finding 3: lost lease before commit returns pending (no premature notice); expired takeover reconciles with 1 publish/event/restore."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    real_finish = TaskQueue.finish_test_merge
    fail_once = {"armed": True}

    def flaky_finish(self, *a, **k):
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise RuntimeError("test merge lease lost")
        return real_finish(self, *a, **k)

    monkeypatch.setattr(TaskQueue, "finish_test_merge", flaky_finish)
    headers = {"X-Agent-Crew-Project": "project"}

    with TestClient(app) as client:
        # 1. External publish/merge succeeds, then finish_test_merge loses lease BEFORE commit.
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["republished"] is False
        assert b1["settled"] is False
        assert b1["outcome"] == "pending"
        assert b1["external_outcome"] == ("published" if leave_to_coordinator else "merged")
        assert b1["reason"] == "settlement_pending"
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
        assert _count_events(queue, "test-959", "receipt_republished") == 0
        assert queue.get_task("impl-959").status == "needs_human"
        assert not [n for n in notices if "kind=lineage_end" in n]

        # 2. Duplicate POST while lease is still active must NOT write externally.
        r_dup_active = client.post("/tasks/test-959/republish", headers=headers)
        assert r_dup_active.status_code == 200
        assert r_dup_active.json()["republished"] is False
        assert r_dup_active.json()["outcome"] == "pending"
        assert r_dup_active.json()["reason"] == "publish_in_progress"
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)

        # 3. Expire lease -> takeover POST reconciles persisted publication without another external write.
        with sqlite3.connect(queue._db_path) as db:
            db.execute(
                "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                (time.time() - 10.0,),
            )
        r2 = client.post("/tasks/test-959/republish", headers=headers)
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["republished"] is True
        assert b2["settled"] is True
        assert b2["outcome"] == ("published" if leave_to_coordinator else "merged")

        # Exactly one external publication, one merge (if auto-merge), one event, one restoration, one post-settlement notice.
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
        assert _count_events(queue, "test-959", "receipt_republished") == 1
        impl = queue.get_task("impl-959")
        assert impl.status == "completed"
        assert impl.summary == "implemented #959"
        assert impl.context["merge_test_gate"]["resolved"] == b2["outcome"]
        lineage_notices = [n for n in notices if "kind=lineage_end" in n]
        assert len(lineage_notices) == (0 if leave_to_coordinator else 1)

        # 4. Duplicate POST after settlement is refused with zero extra writes/events.
        r3 = client.post("/tasks/test-959/republish", headers=headers)
        assert r3.status_code == 200
        assert r3.json()["republished"] is False
        assert r3.json()["reason"] == "already_republished"
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
        assert _count_events(queue, "test-959", "receipt_republished") == 1


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_crash_after_github_publish_before_local_mark_reconciles_on_restart(
    merge_case, monkeypatch, leave_to_coordinator
):
    """Finding 3: crash right after GitHub publish before local external_op mark reconciles on restart with 1 external publish."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    # Crash immediately after publish_independent_review_status returns, before external_op_mark updates SQLite.
    real_mark = TaskQueue.external_op_mark
    real_finish = TaskQueue.finish_test_merge
    crash = {"armed": True}

    def crash_on_post_publish_mark(self, op_key, state, **kw):
        if crash["armed"] and op_key == "merge:pr:959" and state == "reserved":
            raise RuntimeError("process crashed right after GitHub status POST")
        return real_mark(self, op_key, state, **kw)

    def crash_finish(self, *a, **k):
        if crash["armed"]:
            crash["armed"] = False
            raise RuntimeError("lease lost before settlement")
        return real_finish(self, *a, **k)

    monkeypatch.setattr(TaskQueue, "external_op_mark", crash_on_post_publish_mark)
    monkeypatch.setattr(TaskQueue, "finish_test_merge", crash_finish)

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200
        assert r1.json()["republished"] is False
        assert r1.json()["settled"] is False
        assert r1.json()["outcome"] == "pending"
    assert len(gh_state["status_posts"]) == 1
    assert gh_state["review_status"] == "success"
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"

    # Simulate lease expiry + server restart (fresh FastAPI app on same DB).
    # Boot-time recovery automatically reconciles the expired republish lease
    # via GitHub's persisted crew/independent-review status without re-posting.
    with sqlite3.connect(queue._db_path) as db:
        db.execute(
            "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
            (time.time() - 10.0,),
        )
    restarted_notices = []
    restarted_app = create_app(
        queue._db_path,
        project="project",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
    )
    with TestClient(restarted_app) as client2:
        # Boot recovery already reconciled and settled; duplicate POST must be a no-op.
        r2 = client2.post("/tasks/test-959/republish", headers=headers)
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["republished"] is False
        assert b2["reason"] == "already_republished"

    # GitHub publication was reconciled via independent_review_succeeded — NEVER posted a second time!
    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert queue.get_task("impl-959").summary == "implemented #959"
    assert len([n for n in restarted_notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_crash_after_github_publish_takeover_via_http_post(
    merge_case, monkeypatch, leave_to_coordinator
):
    """Finding 3: crash right after GitHub publish before local mark reconciles via direct POST takeover with 1 external publish."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    real_mark = TaskQueue.external_op_mark
    real_finish = TaskQueue.finish_test_merge
    crash = {"armed": True}

    def crash_on_post_publish_mark(self, op_key, state, **kw):
        if crash["armed"] and op_key == "merge:pr:959" and state == "reserved":
            raise RuntimeError("process crashed right after GitHub status POST")
        return real_mark(self, op_key, state, **kw)

    def crash_finish(self, *a, **k):
        if crash["armed"]:
            crash["armed"] = False
            raise RuntimeError("lease lost before settlement")
        return real_finish(self, *a, **k)

    monkeypatch.setattr(TaskQueue, "external_op_mark", crash_on_post_publish_mark)
    monkeypatch.setattr(TaskQueue, "finish_test_merge", crash_finish)

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200
        assert r1.json()["republished"] is False
        assert r1.json()["settled"] is False
        assert r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1
        assert _count_events(queue, "test-959", "receipt_republished") == 0

        with sqlite3.connect(queue._db_path) as db:
            db.execute(
                "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                (time.time() - 10.0,),
            )
        r2 = client.post("/tasks/test-959/republish", headers=headers)
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["republished"] is True
        assert b2["settled"] is True
        assert b2["outcome"] == ("published" if leave_to_coordinator else "merged")

    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert len([n for n in notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_settlement_fault_after_commit_and_restart_duplicate_post(
    merge_case, monkeypatch, leave_to_coordinator
):
    """Finding 3: fault after commit returns unknown; restart + replay + duplicate POST keep 1 publish, 1 event, 1 restore."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    real_finish = TaskQueue.finish_test_merge
    fail_after = {"armed": True}

    def fault_after_commit(self, *a, **k):
        res = real_finish(self, *a, **k)
        if fail_after["armed"]:
            fail_after["armed"] = False
            raise RuntimeError("transport dropped after commit")
        return res

    monkeypatch.setattr(TaskQueue, "finish_test_merge", fault_after_commit)
    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["republished"] is False
        assert b1["settled"] is False
        assert b1["outcome"] == "unknown"
        assert b1["external_outcome"] == ("published" if leave_to_coordinator else "merged")
        assert b1["reason"] == "settlement_unknown"

    # Durable settlement already committed once.
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert len(gh_state["status_posts"]) == 1

    # Simulate restart + replay sweep + duplicate POST.
    restarted_app = create_app(
        queue._db_path,
        project="project",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: notices.append(msg) or True,
    )
    with TestClient(restarted_app) as client2:
        assert client2.post("/admin/replay-suppressed").status_code == 200
        r_dup = client2.post("/tasks/test-959/republish", headers=headers)
        assert r_dup.status_code == 200
        assert r_dup.json()["republished"] is False
        assert r_dup.json()["reason"] == "already_republished"

    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_republish_restart_replay_suppressed_reconciles_expired_lease(
    merge_case, monkeypatch, leave_to_coordinator
):
    """Finding 3: after restart, /admin/replay-suppressed reconciles an expired unsettled republish lease with 0 extra writes."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    real_finish = TaskQueue.finish_test_merge
    fail_once = {"armed": True}

    def flaky_finish(self, *a, **k):
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise RuntimeError("test merge lease lost")
        return real_finish(self, *a, **k)

    monkeypatch.setattr(TaskQueue, "finish_test_merge", flaky_finish)
    headers = {"X-Agent-Crew-Project": "project"}
    # 1. Explicit /admin/replay-suppressed takeover after lease expiry (while running).
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200
        assert r1.json()["republished"] is False
        assert r1.json()["outcome"] == "pending"
        assert not [n for n in notices if "kind=lineage_end" in n]

        with sqlite3.connect(queue._db_path) as db:
            db.execute(
                "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                (time.time() - 10.0,),
            )
        rep = client.post("/admin/replay-suppressed")
        assert rep.status_code == 200
        assert "test-959" in rep.json()["replayed"]

    # 2. Simulate restart after settlement: boot replay + duplicate POST must be idempotent no-ops.
    restarted_notices = []
    restarted_app = create_app(
        queue._db_path,
        project="project",
        pane_map={},
        watchdog_disabled=True,
        anomaly_disabled=True,
        coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
    )
    with TestClient(restarted_app) as client2:
        rep2 = client2.post("/admin/replay-suppressed")
        assert rep2.status_code == 200
        assert rep2.json()["replayed"] == []
        r_after = client2.post("/tasks/test-959/republish", headers=headers)
        assert r_after.status_code == 200
        assert r_after.json()["republished"] is False
        assert r_after.json()["reason"] == "already_republished"

    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert queue.get_task("impl-959").summary == "implemented #959"
    assert len([n for n in notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )
    assert restarted_notices == []
