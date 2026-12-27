"""#1293: compare receipt boundary against live base tip and allow one republish."""

import json
import sqlite3
import subprocess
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
    posted = {"state": None, "description": None}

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
            req_sha = url.split("/commits/", 1)[1].split("/status", 1)[0]
            if posted["state"] is not None:
                entry = {"context": "crew/independent-review", "state": posted["state"]}
                if posted["description"] is not None:
                    entry["description"] = posted["description"]
                payload = {
                    "state": posted["state"],
                    "sha": req_sha,
                    "total_count": 1,
                    "statuses": [entry],
                }
                return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
            payload = dict(status)
            if "sha" not in payload:
                payload["sha"] = req_sha
            if "total_count" not in payload and isinstance(payload.get("statuses"), list):
                payload["total_count"] = len(payload["statuses"])
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        if args[:3] == ["gh", "pr", "merge"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if "-X" in args and "POST" in args and any("/statuses/" in str(x) for x in args):
            for arg in args:
                if isinstance(arg, str) and arg.startswith("state="):
                    posted["state"] = arg.split("=", 1)[1]
                elif isinstance(arg, str) and arg.startswith("description="):
                    posted["description"] = arg.split("=", 1)[1]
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
        "base_sha": base_sha,
        "head_sha": head_sha,
        "protection": STRICT,
        "ref_unreadable": False,
        "review_status": "pending",
        "review_description": "",
        "other_statuses": [],
        "status_page_size": 30,
        "pr_state": "open",
        "status_posts": [],
        "accepted_status_posts": [],
        "status_post_faults": [],
        "status_reads": 0,
        "status_read_urls": [],
        "status_read_faults": [],
        "merge_calls": [],
    }

    def _apply_status_post(args):
        state["accepted_status_posts"].append(args)
        for arg in args:
            if isinstance(arg, str) and arg.startswith("state="):
                state["review_status"] = arg.split("=", 1)[1]
            elif isinstance(arg, str) and arg.startswith("description="):
                state["review_description"] = arg.split("=", 1)[1]

    def run(args, *a, **kw):
        url = args[-1]
        if url.endswith("/protection/required_status_checks"):
            prot = state["protection"]
            if callable(prot):
                prot = prot()
            if isinstance(prot, SimpleNamespace):
                return prot
            if prot is None:
                return SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502")
            return SimpleNamespace(returncode=0, stdout=json.dumps(prot), stderr="")
        if "/git/ref/heads/" in url:
            if state["ref_unreadable"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502")
            branch = url.split("/git/ref/heads/", 1)[1]
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "ref": f"refs/heads/{branch}",
                        "object": {"type": "commit", "sha": state["base_sha"]},
                    }
                ),
                stderr="",
            )
        if "-X" in args and "POST" in args and any("/statuses/" in str(a) for a in args):
            state["status_posts"].append(args)
            if state["status_post_faults"]:
                fault = state["status_post_faults"].pop(0)
                if callable(fault):
                    return fault(args, _apply_status_post)
                if isinstance(fault, tuple) and len(fault) == 2:
                    accepted, outcome = fault
                    if accepted:
                        _apply_status_post(args)
                    if isinstance(outcome, BaseException):
                        raise outcome
                    return outcome
                if isinstance(fault, BaseException):
                    raise fault
                return fault
            _apply_status_post(args)
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        if "/status" in url and "/commits/" in url:
            state["status_reads"] += 1
            state["status_read_urls"].append(url)
            if state["status_read_faults"]:
                fault = state["status_read_faults"].pop(0)
                if isinstance(fault, BaseException):
                    raise fault
                if callable(fault):
                    return fault(args)
                return fault
            page = 1
            if "?page=" in url:
                page = int(url.split("?page=", 1)[1].split("&", 1)[0])
            entries = list(state["other_statuses"])
            if state["review_status"] is not None:
                entry = {"context": "crew/independent-review", "state": state["review_status"]}
                if state["review_description"] is not None:
                    entry["description"] = state["review_description"]
                entries.append(entry)
            page_size = int(state["status_page_size"])
            start = (page - 1) * page_size
            page_entries = entries[start : start + page_size]
            combined_state = (
                "failure"
                if any(e.get("state") in ("failure", "error") for e in entries)
                else ("pending" if (not entries or any(e.get("state") == "pending" for e in entries)) else "success")
            )
            payload = {
                "state": combined_state,
                "sha": state["head_sha"],
                "total_count": len(entries),
                "statuses": page_entries,
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        if args[:3] == ["gh", "pr", "merge"]:
            state["merge_calls"].append(args)
            state["pr_state"] = "merged"
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"base": {"ref": "main", "sha": "0" * 40}, "head": {"sha": state["head_sha"]}}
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

    # Pinned validation for B with B's pinned receipt succeeds ONLY under strict live expected,
    # and refuses head_only/rollback or missing expected or moved base or mismatched pin.
    ref_b = {}
    ok_b = has_pass(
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
    if head_only:
        assert not ok_b
        assert ref_b["reason"] == "strict_receipt_required"
    else:
        assert ok_b
        # Moved live base B must be refused even when pinned_receipt matches stored A.
        moved_expected = dict(expected_inputs, base_sha="d" * 40)
        ref_moved = {}
        assert not has_pass(
            queue,
            "review-959",
            959,
            head["sha"],
            expected=moved_expected,
            refusal=ref_moved,
            head_only=False,
            test_task_id="test-959-valid-b",
            pinned_receipt=valid_record["receipt"],
            require_receipt_base=True,
        )
        assert ref_moved["reason"] == "base_changed"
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
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "3600")
    base_sha = record["receipt"]["base_sha"]
    gh_state, gh_run = _make_stateful_gh(head_sha, base_sha)
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("must not re-run suite"))
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(
        st, "resolve_refs", lambda *a, **kw: (gh_state["base_sha"], gh_state["head_sha"])
    )
    monkeypatch.setattr(
        st,
        "expected_receipt",
        lambda repo, b_sha, h_sha, state: {
            "head_sha": h_sha,
            "base_sha": b_sha,
            "tree_hash": record["receipt"]["tree_hash"],
            "suite_command": record["receipt"]["suite_command"],
            "env_fingerprint": record["receipt"]["env_fingerprint"],
        },
    )
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: gh_state["pr_state"])
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: gh_state["head_sha"])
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



# ── Part 4: PR #1434 r1 findings (strict live base on republish + 3-state recovery) ──


_HEAD_ONLY_DESTINATIONS = [
    (
        {**STRICT, "contexts": [], "checks": []},
        "review_check_not_required",
    ),
    (
        {**STRICT, "strict": False},
        "destination_not_strict",
    ),
    (
        SimpleNamespace(
            returncode=1,
            stdout=json.dumps({"message": "Branch not protected", "status": "404"}),
            stderr="Branch not protected (HTTP 404)",
        ),
        "destination_unprotected",
    ),
]


def _seed_armed_republish_for_restart(
    queue: TaskQueue,
    head_sha: str,
    record: dict,
    *,
    republish_recovery: bool = False,
    op_state: str = "failed",
    op_last_error: str | None = None,
    attempt: int = 2,
    outbox_state: str = "pending",
):
    """Seed an owed republish outbox row directly so restart/replay tests exercise boot recovery."""
    _seed_refused_republish_state(queue, head_sha, record)
    if op_state != "failed" or op_last_error is not None:
        queue.external_op_mark(
            "merge:pr:959",
            op_state,
            last_error=(
                op_last_error
                if op_last_error is not None
                else f"head={head_sha} base_changed"
            ),
        )
    merge_payload = {
        "pr_number": 959,
        "repo": "owner/repo",
        "review_task_id": "review-959",
        "test_task_id": "test-959",
        "head_sha": head_sha,
        "tested_base_sha": record["receipt"]["base_sha"],
        "receipt_digest": record["receipt"]["digest"],
        "pinned_receipt": record["receipt"],
        "republish_implement_id": "impl-959",
        "attempt": attempt,
        "republish": True,
        "republish_recovery": republish_recovery,
    }
    queue.patch_context("test-959", {"suppressed_merge": merge_payload})
    now = time.time()
    result_json = json.dumps(
        {
            "task_id": "test-959",
            "status": "completed",
            "summary": "PASS",
            "pr_number": 959,
            "error_info": {"script_test": record},
        }
    )
    with sqlite3.connect(queue._db_path) as db:
        db.execute(
            "INSERT OR REPLACE INTO cascade_outbox "
            "(parent_task_id, task_type, result_json, stop_epoch, state, "
            "attempt_id, lease_owner, lease_expires_at, created_at, updated_at) "
            "VALUES ('test-959', 'test', ?, 0, ?, ?, ?, ?, ?, ?)",
            (
                result_json,
                outbox_state,
                "att-prev" if outbox_state == "replaying" else None,
                "owner-prev" if outbox_state == "replaying" else None,
                (now - 10.0) if outbox_state == "replaying" else None,
                now - 20.0,
                now - 20.0,
            ),
        )


@pytest.mark.parametrize("protection,dest_reason", _HEAD_ONLY_DESTINATIONS)
@pytest.mark.parametrize("main_moved", [True, False])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_refuses_destination_downgrade_with_stale_or_same_base(
    merge_case, monkeypatch, protection, dest_reason, main_moved, entry_point
):
    """r1 Finding 1: valid refused receipt at A with positive head-only destination never republishes (HTTP or restart)."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    base_a = "b" * 40
    base_b = "c" * 40
    record = _synthetic_pass_record(head["sha"], base_sha=base_a)
    if entry_point == "http":
        _seed_refused_republish_state(queue, head["sha"], record)
    else:
        _seed_armed_republish_for_restart(
            queue, head["sha"], record, republish_recovery=False, outbox_state="pending"
        )
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["base_sha"] = base_b if main_moved else base_a
    gh_state["protection"] = protection

    headers = {"X-Agent-Crew-Project": "project"}
    if entry_point == "http":
        with TestClient(app) as client:
            resp = client.post("/tasks/test-959/republish", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["republished"] is False
        assert body["outcome"] == "refused"
        assert body["reason"] == dest_reason
    else:
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
        )
        with TestClient(restarted) as client:
            assert client.post("/admin/replay-suppressed").status_code == 200
        op = queue.external_op_get("merge:pr:959")
        assert op["state"] == "failed"
        assert op["last_error"].endswith(dest_reason)

    assert gh_state["status_posts"] == []
    assert gh_state["merge_calls"] == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


@pytest.mark.parametrize("main_moved", [True, False])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_refuses_under_rollback_env_http_and_restart(
    merge_case, monkeypatch, main_moved, entry_point
):
    """r1 Finding 1: AGENT_CREW_SUITE_RECEIPT_ROLLBACK=1 refuses republish on HTTP and restart without writing."""
    queue, app, head, _, _ = merge_case
    monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    base_a = "b" * 40
    base_b = "c" * 40
    record = _synthetic_pass_record(head["sha"], base_sha=base_a)
    if entry_point == "http":
        _seed_refused_republish_state(queue, head["sha"], record)
    else:
        _seed_armed_republish_for_restart(
            queue, head["sha"], record, republish_recovery=False, outbox_state="pending"
        )
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["base_sha"] = base_b if main_moved else base_a

    before_outbox = queue.outbox_get("test-959")
    headers = {"X-Agent-Crew-Project": "project"}
    if entry_point == "http":
        with TestClient(app) as client:
            resp = client.post("/tasks/test-959/republish", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["republished"] is False
        assert body["outcome"] == "refused"
        assert body["reason"] == "strict_receipt_required"
        assert queue.outbox_get("test-959") == before_outbox
    else:
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
        )
        with TestClient(restarted) as client:
            assert client.post("/admin/replay-suppressed").status_code == 200
        op = queue.external_op_get("merge:pr:959")
        assert op["state"] == "failed"
        assert op["last_error"].endswith("strict_receipt_required")

    assert gh_state["status_posts"] == []
    assert gh_state["merge_calls"] == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


def test_republish_refuses_midflight_destination_downgrade_at_write_boundary(
    merge_case, monkeypatch
):
    """r1 Finding 1: even if destination is strict at entry and downgrades before POST, require_strict blocks write."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    prot_reads = {"n": 0}

    def downgrade_on_write():
        prot_reads["n"] += 1
        # 1st read: receipt_destination, 2nd read: pre-publish receipt_boundary, 3rd read: inside publish_independent_review_status
        if prot_reads["n"] >= 3:
            return {**STRICT, "contexts": [], "checks": []}
        return STRICT

    gh_state["protection"] = downgrade_on_write
    with TestClient(app) as client:
        resp = client.post(
            "/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"}
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["republished"] is False
    assert body["outcome"] == "refused"
    assert body["reason"] == "review_check_not_required"
    assert not any("state=success" in call for call in gh_state["status_posts"])
    assert gh_state["merge_calls"] == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_refuses_unreadable_ref_http_and_restart(merge_case, monkeypatch, entry_point):
    """r1 Finding 1: unreadable git/ref/heads/main never republishes on HTTP or restart."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    if entry_point == "http":
        _seed_refused_republish_state(queue, head["sha"], record)
    else:
        _seed_armed_republish_for_restart(
            queue, head["sha"], record, republish_recovery=False, outbox_state="pending"
        )
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["ref_unreadable"] = True

    if entry_point == "http":
        with TestClient(app) as client:
            resp = client.post(
                "/tasks/test-959/republish", headers={"X-Agent-Crew-Project": "project"}
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["republished"] is False
        assert body["outcome"] == "refused"
        assert body["reason"] == "receipt_boundary_unavailable"
    else:
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
        )
        with TestClient(restarted) as client:
            assert client.post("/admin/replay-suppressed").status_code == 200
        op = queue.external_op_get("merge:pr:959")
        assert op["state"] == "failed"
        assert op["last_error"].endswith("receipt_boundary_unavailable")

    assert not any("state=success" in call for call in gh_state["status_posts"])
    assert gh_state["merge_calls"] == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


@pytest.mark.parametrize(
    "legacy_mode", ["rollback_env", "review_check_not_required", "destination_not_strict"]
)
def test_normal_legacy_path_preserved_under_rollback_and_head_only_destination(
    merge_case, run_case, monkeypatch, legacy_mode
):
    """r1 Finding 1: normal first publication still supports rollback=1 and positive head-only destinations."""
    queue, app, head, _, _ = merge_case
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = _make_pass_record(run_case, head["sha"])
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    if legacy_mode == "rollback_env":
        monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, "1")
    elif legacy_mode == "review_check_not_required":
        monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
        gh_state["protection"] = {**STRICT, "contexts": [], "checks": []}
    else:
        monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
        gh_state["protection"] = {**STRICT, "strict": False}
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        resp = client.post(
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
    assert resp.status_code == 200, resp.text
    assert sum("state=success" in call for call in gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == 1


def test_independent_review_status_state_classifies_confirmed_absent_refused_and_unknown(
    monkeypatch,
):
    """r1 Finding 2: distinguish confirmed matching status, verified absence/unrelated, refusal, and unknown."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    head_sha = "a" * 40
    base_sha = "b" * 40
    expected_inputs = {"head_sha": head_sha, "base_sha": base_sha}
    digest = "1" * 64
    desc = github.independent_review_status_description(
        "codex", "review-959", expected=expected_inputs, receipt_digest=digest
    )
    assert len(desc) <= 140
    # Long review IDs with the same prefix must produce distinct descriptions <= 140 chars.
    long_desc_a = github.independent_review_status_description(
        "codex", "review-" + ("x" * 130) + "-a", expected=expected_inputs, receipt_digest=digest
    )
    long_desc_b = github.independent_review_status_description(
        "codex", "review-" + ("x" * 130) + "-b", expected=expected_inputs, receipt_digest=digest
    )
    assert len(long_desc_a) <= 140 and len(long_desc_b) <= 140
    assert long_desc_a != long_desc_b

    gh_state, gh_run = _make_stateful_gh(head_sha, base_sha)
    monkeypatch.setattr(github.subprocess, "run", gh_run)

    # 1. Verified matching success -> confirmed
    gh_state["review_status"] = "success"
    gh_state["review_description"] = desc
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("confirmed", "")

    # 2. Unrelated prior success (different review / missing desc / different digest) -> absent
    for unrelated in ("codex approved (review-old)", "", None, desc.replace("rcpt=1111", "rcpt=2222")):
        gh_state["review_status"] = "success"
        gh_state["review_description"] = unrelated
        state, reason = github.independent_review_status_state(
            959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
        )
        assert state == "absent" and reason == "unrelated_review_status"

    # 3. Verified absence / pending -> absent
    gh_state["review_status"] = None
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    )[0] == "absent"
    gh_state["review_status"] = "pending"
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("absent", "review_status_pending")

    # 4. Timeout, HTTP 502, malformed JSON, malformed schema, wrong/missing SHA,
    #    missing/bad total_count, conflicting duplicates -> unknown
    gh_state["review_status"] = "success"
    gh_state["review_description"] = desc
    wrong_sha = "f" * 40
    for fault in (
        subprocess.TimeoutExpired(["gh"], 20),
        SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502"),
        SimpleNamespace(returncode=0, stdout="not-json", stderr=""),
        SimpleNamespace(returncode=0, stdout="[]", stderr=""),
        SimpleNamespace(returncode=0, stdout="{}", stderr=""),
        SimpleNamespace(returncode=0, stdout=json.dumps({"sha": head_sha, "total_count": 1, "statuses": "bad"}), stderr=""),
        SimpleNamespace(returncode=0, stdout=json.dumps({"sha": head_sha, "total_count": 1, "statuses": ["bad"]}), stderr=""),
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "sha": head_sha,
                "total_count": 1,
                "statuses": [{"context": "crew/independent-review", "state": "bogus"}],
            }),
            stderr="",
        ),
        # Wrong SHA with matching review status & intended description -> NOT confirmed (unknown)
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": wrong_sha,
                "total_count": 1,
                "statuses": [{
                    "context": "crew/independent-review",
                    "state": "success",
                    "description": desc,
                }],
            }),
            stderr="",
        ),
        # Missing SHA with matching review status & intended description -> NOT confirmed (unknown)
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "total_count": 1,
                "statuses": [{
                    "context": "crew/independent-review",
                    "state": "success",
                    "description": desc,
                }],
            }),
            stderr="",
        ),
        # Missing total_count / bool total_count / over-count -> unknown
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "statuses": [{
                    "context": "crew/independent-review",
                    "state": "success",
                    "description": desc,
                }],
            }),
            stderr="",
        ),
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": True,
                "statuses": [{
                    "context": "crew/independent-review",
                    "state": "success",
                    "description": desc,
                }],
            }),
            stderr="",
        ),
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": 1,
                "statuses": [
                    {"context": "ci/build", "state": "success"},
                    {"context": "crew/independent-review", "state": "success", "description": desc},
                ],
            }),
            stderr="",
        ),
        # Conflicting duplicate contexts (success first, failure later) -> NOT confirmed (unknown)
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "failure",
                "sha": head_sha,
                "total_count": 2,
                "statuses": [
                    {"context": "crew/independent-review", "state": "success", "description": desc},
                    {"context": "crew/independent-review", "state": "failure", "description": "overridden"},
                ],
            }),
            stderr="",
        ),
    ):
        gh_state["status_read_faults"] = [fault]
        state, _ = github.independent_review_status_state(
            959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
        )
        assert state == "unknown"

    # 4b. Paginated combined status: 30 other contexts on page 1, total_count=31,
    #     bound crew/independent-review success on page 2 -> confirmed (reads page 1 & page 2).
    gh_state["other_statuses"] = [
        {"context": f"ci/check-{i:02d}", "state": "success", "description": "ok"}
        for i in range(30)
    ]
    gh_state["review_status"] = "success"
    gh_state["review_description"] = desc
    gh_state["status_read_urls"].clear()
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("confirmed", "")
    assert gh_state["status_read_urls"] == [
        f"repos/owner/repo/commits/{head_sha}/status",
        f"repos/owner/repo/commits/{head_sha}/status?page=2",
    ]

    # 4c. Complete paginated absence (31 other contexts across 2 pages, no review entry) -> absent
    gh_state["other_statuses"] = [
        {"context": f"ci/check-{i:02d}", "state": "success", "description": "ok"}
        for i in range(31)
    ]
    gh_state["review_status"] = None
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("absent", "review_status_absent")

    # 4d. Failed or inconsistent pagination -> unknown (never absent or confirmed):
    page1_30 = [
        {"context": f"ci/check-{i:02d}", "state": "success", "description": "ok"}
        for i in range(30)
    ]
    page1_resp = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({
            "state": "success",
            "sha": head_sha,
            "total_count": 31,
            "statuses": page1_30,
        }),
        stderr="",
    )
    for page2_fault in (
        # Page 2 transport/HTTP failure
        subprocess.TimeoutExpired(["gh"], 20),
        SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502"),
        # Page 2 empty before total_count reached
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"state": "success", "sha": head_sha, "total_count": 31, "statuses": []}),
            stderr="",
        ),
        # Page 2 changes total_count mid-pagination
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": 32,
                "statuses": [{"context": "crew/independent-review", "state": "success", "description": desc}],
            }),
            stderr="",
        ),
        # Page 2 has wrong SHA
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": wrong_sha,
                "total_count": 31,
                "statuses": [{"context": "crew/independent-review", "state": "success", "description": desc}],
            }),
            stderr="",
        ),
        # Page 2 has duplicate non-review context (offset shift)
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": 31,
                "statuses": [{"context": "ci/check-29", "state": "success", "description": "ok"}],
            }),
            stderr="",
        ),
        # Page 2 has over-count (2 entries bringing total to 32 > 31)
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": 31,
                "statuses": [
                    {"context": "crew/independent-review", "state": "success", "description": desc},
                    {"context": "ci/extra", "state": "success", "description": "ok"},
                ],
            }),
            stderr="",
        ),
    ):
        gh_state["status_read_faults"] = [page1_resp, page2_fault]
        state, _ = github.independent_review_status_state(
            959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
        )
        assert state == "unknown"

    # Conflicting duplicate crew/independent-review split across page 1 (success) and page 2 (failure) -> unknown
    gh_state["status_read_faults"] = [
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "success",
                "sha": head_sha,
                "total_count": 31,
                "statuses": [
                    {"context": "crew/independent-review", "state": "success", "description": desc},
                    *page1_30[:29],
                ],
            }),
            stderr="",
        ),
        SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "state": "failure",
                "sha": head_sha,
                "total_count": 31,
                "statuses": [
                    {"context": "crew/independent-review", "state": "failure", "description": "bad"},
                ],
            }),
            stderr="",
        ),
    ]
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    )[0] == "unknown"

    gh_state["other_statuses"] = []
    gh_state["review_status"] = "success"
    gh_state["review_description"] = desc

    # 5. Deterministic boundary failure (moved base / downgraded destination) -> refused
    gh_state["base_sha"] = "c" * 40
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("refused", "base_changed")
    gh_state["base_sha"] = base_sha
    gh_state["protection"] = {**STRICT, "contexts": [], "checks": []}
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("refused", "review_check_not_required")

    # 6. Rollback env ignored when require_strict=True
    monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, "1")
    gh_state["protection"] = STRICT
    gh_state["base_sha"] = "c" * 40
    assert github.independent_review_status_state(
        959, "owner/repo", expected=expected_inputs, require_strict=True, expected_description=desc
    ) == ("refused", "base_changed")


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize("fault_kind", ["timeout", "http_502", "malformed_json", "malformed_schema"])
def test_republish_recovery_uncertain_status_read_stays_pending_then_reconciles_once(
    merge_case, monkeypatch, leave_to_coordinator, entry_point, fault_kind
):
    """r1 Finding 2: crash-after-POST + uncertain status GET stays pending with 1 total POST, then reconciles cleanly."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    # 1. Crash right after GitHub accepts status POST, before local external_op_mark commits.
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
    fault_map = {
        "timeout": subprocess.TimeoutExpired(["gh", "api"], 20),
        "http_502": SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502"),
        "malformed_json": SimpleNamespace(returncode=0, stdout="{bad-json", stderr=""),
        "malformed_schema": SimpleNamespace(returncode=0, stdout='{"statuses": "oops"}', stderr=""),
    }

    if entry_point == "http":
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
            assert notices == []

            # Expire lease and inject ONE uncertain combined-status GET fault on the first recovery attempt.
            with sqlite3.connect(queue._db_path) as db:
                db.execute(
                    "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                    (time.time() - 10.0,),
                )
            gh_state["status_read_faults"] = [fault_map[fault_kind]]

            # 2. First takeover hits uncertain status GET -> stays pending, NO 2nd POST, NO restoration, NO notice!
            r_uncertain = client.post("/tasks/test-959/republish", headers=headers)
            assert r_uncertain.status_code == 200, r_uncertain.text
            b_u = r_uncertain.json()
            assert b_u["republished"] is False
            assert b_u["settled"] is False
            assert b_u["outcome"] == "pending"
            assert len(gh_state["status_posts"]) == 1
            assert gh_state["merge_calls"] == []
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.outbox_get("test-959")["state"] == "pending"
            assert notices == []

            # 3. Second takeover reads matching success -> reconciles with 1 total POST, 1 event, 1 restoration!
            r_ok = client.post("/tasks/test-959/republish", headers=headers)
            assert r_ok.status_code == 200, r_ok.text
            b_ok = r_ok.json()
            assert b_ok["republished"] is True
            assert b_ok["settled"] is True
            assert b_ok["outcome"] == ("published" if leave_to_coordinator else "merged")
            # 4. Duplicate POST after settlement is a no-op.
            r_dup = client.post("/tasks/test-959/republish", headers=headers)
            assert r_dup.status_code == 200
            assert r_dup.json()["republished"] is False
            assert r_dup.json()["reason"] == "already_republished"
        effective_notices = notices
    else:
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
        assert notices == []

        with sqlite3.connect(queue._db_path) as db:
            db.execute(
                "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                (time.time() - 10.0,),
            )
        gh_state["status_read_faults"] = [fault_map[fault_kind]]

        restarted_notices = []
        restarted_app = create_app(
            queue._db_path,
            project="project",
            pane_map={},
            watchdog_disabled=True,
            anomaly_disabled=True,
            coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
        )
        # Boot-time recovery runs the first replay -> hits uncertain GET -> stays pending!
        with TestClient(restarted_app) as client2:
            assert len(gh_state["status_posts"]) == 1
            assert gh_state["merge_calls"] == []
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.outbox_get("test-959")["state"] == "pending"
            assert restarted_notices == []

            # Subsequent replay once GitHub GET is healthy -> reconciles cleanly!
            rep = client2.post("/admin/replay-suppressed")
            assert rep.status_code == 200
            assert "test-959" in rep.json()["replayed"]
            # Duplicate POST after settlement is a no-op.
            r_dup = client2.post("/tasks/test-959/republish", headers=headers)
            assert r_dup.status_code == 200
            assert r_dup.json()["republished"] is False
            assert r_dup.json()["reason"] == "already_republished"
        effective_notices = restarted_notices

    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    impl = queue.get_task("impl-959")
    assert impl.status == "completed"
    assert impl.summary == "implemented #959"
    assert len([n for n in effective_notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )
    assert not [n for n in effective_notices if "kind=merge_bookkeeping_failed" in n]


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize("prior_desc", ["codex approved (review-old)", "", None])
def test_republish_recovery_rejects_unrelated_prior_success_and_publishes_bound_status(
    merge_case, monkeypatch, leave_to_coordinator, entry_point, prior_desc
):
    """r1 Finding 2: an unrelated prior crew/independent-review success on the same head is not accepted as this review/receipt."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = _synthetic_pass_record(head["sha"])
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["review_status"] = "success"
    gh_state["review_description"] = prior_desc

    headers = {"X-Agent-Crew-Project": "project"}
    if entry_point == "http":
        with TestClient(app) as client:
            _seed_armed_republish_for_restart(
                queue,
                head["sha"],
                record,
                republish_recovery=True,
                op_state="reserved",
                op_last_error="",
                attempt=1,
                outbox_state="replaying",
            )
            resp = client.post("/tasks/test-959/republish", headers=headers)
        assert resp.status_code == 200, resp.text
        assert resp.json()["republished"] is True
        assert resp.json()["settled"] is True
    else:
        _seed_armed_republish_for_restart(
            queue,
            head["sha"],
            record,
            republish_recovery=True,
            op_state="reserved",
            op_last_error="",
            attempt=1,
            outbox_state="replaying",
        )
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
            coordinator_notify_fn=lambda msg: notices.append(msg) or True,
        )
        with TestClient(restarted) as client:
            assert client.post("/admin/replay-suppressed").status_code == 200

    # Must NOT have accepted the unrelated prior success; must have published THIS review+receipt once.
    assert len(gh_state["status_posts"]) == 1
    expected_desc = github.independent_review_status_description(
        "claude",
        "review-959",
        expected={"head_sha": head["sha"], "base_sha": record["receipt"]["base_sha"]},
        receipt_digest=record["receipt"]["digest"],
    )
    assert f"description={expected_desc}" in gh_state["status_posts"][0]
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"


@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_recovery_unrelated_prior_success_at_attempt_cap_refuses_without_restoring(
    merge_case, monkeypatch, entry_point
):
    """r1 Finding 2: at attempt cap, an unrelated prior success never confirms, publishes, or restores."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    record = _synthetic_pass_record(head["sha"])
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["review_status"] = "success"
    gh_state["review_description"] = "claude approved (review-unrelated)"

    headers = {"X-Agent-Crew-Project": "project"}
    if entry_point == "http":
        with TestClient(app) as client:
            _seed_armed_republish_for_restart(
                queue,
                head["sha"],
                record,
                republish_recovery=True,
                op_state="reserved",
                op_last_error="",
                attempt=3,
                outbox_state="replaying",
            )
            resp = client.post("/tasks/test-959/republish", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["republished"] is False
    else:
        _seed_armed_republish_for_restart(
            queue,
            head["sha"],
            record,
            republish_recovery=True,
            op_state="reserved",
            op_last_error="",
            attempt=3,
            outbox_state="replaying",
        )
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
        )
        with TestClient(restarted) as client:
            assert client.post("/admin/replay-suppressed").status_code == 200

    assert gh_state["status_posts"] == []
    assert gh_state["merge_calls"] == []
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"


@pytest.mark.parametrize("recovered_base_moved", [True, False])
def test_republish_recovery_unreadable_ref_stays_pending_then_decides_on_live_base(
    merge_case, monkeypatch, recovered_base_moved
):
    """r1 Findings 1 & 2: unreadable ref during crash recovery stays pending, then refuses B or reconciles A once."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    base_a = "b" * 40
    base_b = "c" * 40
    record = _synthetic_pass_record(head["sha"], base_sha=base_a)
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    real_mark = TaskQueue.external_op_mark
    real_finish = TaskQueue.finish_test_merge
    crash = {"armed": True}

    def crash_mark(self, op_key, state, **kw):
        if crash["armed"] and op_key == "merge:pr:959" and state == "reserved":
            raise RuntimeError("crash after POST")
        return real_mark(self, op_key, state, **kw)

    def crash_finish(self, *a, **k):
        if crash["armed"]:
            crash["armed"] = False
            raise RuntimeError("lease lost")
        return real_finish(self, *a, **k)

    monkeypatch.setattr(TaskQueue, "external_op_mark", crash_mark)
    monkeypatch.setattr(TaskQueue, "finish_test_merge", crash_finish)

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200 and r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1

        with sqlite3.connect(queue._db_path) as db:
            db.execute(
                "UPDATE cascade_outbox SET lease_expires_at=? WHERE parent_task_id='test-959'",
                (time.time() - 10.0,),
            )
        gh_state["ref_unreadable"] = True
        r_unreadable = client.post("/tasks/test-959/republish", headers=headers)
        assert r_unreadable.status_code == 200
        assert r_unreadable.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1
        assert _count_events(queue, "test-959", "receipt_republished") == 0
        assert queue.get_task("impl-959").status == "needs_human"
        assert notices == []

        # Ref becomes readable again: either main moved to B (refuse) or stayed A (reconcile once).
        gh_state["ref_unreadable"] = False
        gh_state["base_sha"] = base_b if recovered_base_moved else base_a
        r_final = client.post("/tasks/test-959/republish", headers=headers)
        assert r_final.status_code == 200
        if recovered_base_moved:
            assert r_final.json()["republished"] is False
            assert r_final.json()["outcome"] == "refused"
            assert r_final.json()["reason"] == "base_changed"
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
        else:
            assert r_final.json()["republished"] is True
            assert r_final.json()["settled"] is True
            assert len(gh_state["status_posts"]) == 1
            assert _count_events(queue, "test-959", "receipt_republished") == 1
            assert queue.get_task("impl-959").status == "completed"


@pytest.mark.parametrize("stale_op_state", ["reserved", "skipped"])
@pytest.mark.parametrize("remote_mode", ["absent_pending", "timeout_then_publish", "base_moved"])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_recovery_stale_local_published_marker_requires_fresh_confirmation(
    merge_case, monkeypatch, stale_op_state, remote_mode, entry_point
):
    """r1 Finding 2: stale local reserved/skipped published marker never skips fresh remote confirmation."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["review_status"] = "pending"
    gh_state["review_description"] = "base_changed; same-base merge blocked"
    if remote_mode == "timeout_then_publish":
        gh_state["status_read_faults"] = [subprocess.TimeoutExpired(["gh", "api"], 20)]
    elif remote_mode == "base_moved":
        gh_state["base_sha"] = "c" * 40

    headers = {"X-Agent-Crew-Project": "project"}
    if entry_point == "http":
        with TestClient(app) as client:
            _seed_armed_republish_for_restart(
                queue,
                head["sha"],
                record,
                republish_recovery=True,
                op_state=stale_op_state,
                op_last_error=f"head={head['sha']} published",
                attempt=1,
                outbox_state="replaying",
            )
            r1 = client.post("/tasks/test-959/republish", headers=headers)
            assert r1.status_code == 200, r1.text
            b1 = r1.json()
            if remote_mode == "absent_pending":
                assert b1["republished"] is True
                assert len(gh_state["status_posts"]) == 1
                assert _count_events(queue, "test-959", "receipt_republished") == 1
                assert queue.get_task("impl-959").status == "completed"
            elif remote_mode == "timeout_then_publish":
                assert b1["republished"] is False
                assert b1["outcome"] == "pending"
                assert gh_state["status_posts"] == []
                assert _count_events(queue, "test-959", "receipt_republished") == 0
                assert queue.get_task("impl-959").status == "needs_human"
                # Next POST sees verified absence -> publishes once and settles!
                r2 = client.post("/tasks/test-959/republish", headers=headers)
                assert r2.status_code == 200
                assert r2.json()["republished"] is True
                assert len(gh_state["status_posts"]) == 1
                assert _count_events(queue, "test-959", "receipt_republished") == 1
                assert queue.get_task("impl-959").status == "completed"
            else:
                assert b1["republished"] is False
                assert b1["outcome"] == "refused"
                assert b1["reason"] == "base_changed"
                assert not any("state=success" in call for call in gh_state["status_posts"])
                assert _count_events(queue, "test-959", "receipt_republished") == 0
                assert queue.get_task("impl-959").status == "needs_human"
    else:
        _seed_armed_republish_for_restart(
            queue,
            head["sha"],
            record,
            republish_recovery=True,
            op_state=stale_op_state,
            op_last_error=f"head={head['sha']} published",
            attempt=1,
            outbox_state="replaying",
        )
        restarted_notices = []
        restarted = create_app(
            queue._db_path, project="project", pane_map={},
            watchdog_disabled=True, anomaly_disabled=True,
            coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
        )
        with TestClient(restarted) as client:
            if remote_mode == "absent_pending":
                assert len(gh_state["status_posts"]) == 1
                assert _count_events(queue, "test-959", "receipt_republished") == 1
                assert queue.get_task("impl-959").status == "completed"
            elif remote_mode == "timeout_then_publish":
                assert gh_state["status_posts"] == []
                assert _count_events(queue, "test-959", "receipt_republished") == 0
                assert queue.get_task("impl-959").status == "needs_human"
                assert queue.outbox_get("test-959")["state"] == "pending"
                rep = client.post("/admin/replay-suppressed")
                assert rep.status_code == 200
                assert "test-959" in rep.json()["replayed"]
                assert len(gh_state["status_posts"]) == 1
                assert _count_events(queue, "test-959", "receipt_republished") == 1
                assert queue.get_task("impl-959").status == "completed"
            else:
                assert not any("state=success" in call for call in gh_state["status_posts"])
                assert _count_events(queue, "test-959", "receipt_republished") == 0
                assert queue.get_task("impl-959").status == "needs_human"


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize(
    "fault_mode",
    [
        "readback_timeout",
        "accepted_post_timeout",
        "accepted_post_nonzero",
    ],
)
def test_republish_post_publish_readback_timeout_stays_pending_then_confirms_once(
    merge_case, monkeypatch, leave_to_coordinator, entry_point, fault_mode
):
    """x2 P1 Finding 1 & r1 Finding 2: accepted POST with lost ACK (timeout/nonzero) or readback timeout stays pending, then confirms once on fresh strict GET over HTTP and restart."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("extra suite forbidden"))
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    if fault_mode == "readback_timeout":
        gh_state["status_read_faults"] = [subprocess.TimeoutExpired(["gh", "api"], 20)]
    elif fault_mode == "accepted_post_timeout":
        gh_state["status_post_faults"] = [(True, subprocess.TimeoutExpired(["gh", "api"], 20))]
    else:
        gh_state["status_post_faults"] = [
            (True, SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502 Bad Gateway"))
        ]

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["republished"] is False
        assert b1["settled"] is False
        assert b1["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["accepted_status_posts"]) == 1
        assert gh_state["merge_calls"] == []
        assert _count_events(queue, "test-959", "receipt_republished") == 0
        assert queue.get_task("impl-959").status == "needs_human"
        assert queue.outbox_get("test-959")["state"] == "pending"
        suppressed = queue.get_task_context("test-959").get("suppressed_merge") or {}
        assert suppressed.get("republish") is True
        assert suppressed.get("republish_recovery") is True
        assert suppressed.get("review_task_id") == "review-959"
        assert suppressed.get("receipt_digest") == record["receipt"]["digest"]
        assert suppressed.get("attempt") == 2
        assert notices == []

        if entry_point == "http":
            r2 = client.post("/tasks/test-959/republish", headers=headers)
            assert r2.status_code == 200, r2.text
            b2 = r2.json()
            assert b2["republished"] is True
            assert b2["settled"] is True
            assert b2["outcome"] == ("published" if leave_to_coordinator else "merged")
            # Duplicate POST after settlement must be a no-op (no cap reset / no 2nd write).
            r_dup = client.post("/tasks/test-959/republish", headers=headers)
            assert r_dup.status_code == 200
            assert r_dup.json()["republished"] is False
            assert r_dup.json()["reason"] == "already_republished"
            effective_notices = notices

    if entry_point == "restart":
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
            # Boot recovery reconciled once via fresh strict GET; duplicate POST is a no-op.
            r_dup = client2.post("/tasks/test-959/republish", headers=headers)
            assert r_dup.status_code == 200
            assert r_dup.json()["republished"] is False
            assert r_dup.json()["reason"] == "already_republished"
        effective_notices = restarted_notices

    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["accepted_status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    impl = queue.get_task("impl-959")
    assert impl.status == "completed"
    assert impl.summary == "implemented #959"
    assert len([n for n in effective_notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )
    assert not [n for n in effective_notices if "kind=merge_bookkeeping_failed" in n]


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize("post_fault_kind", ["timeout", "nonzero"])
def test_republish_never_accepted_ambiguous_post_unknown_get_stays_pending_then_absent_retries_once_within_cap(
    merge_case, monkeypatch, leave_to_coordinator, entry_point, post_fault_kind
):
    """x2 P1 Finding 1: never-accepted ambiguous POST -> unknown GET stays pending with 0 repeat POSTs -> verified absence retries once within cap and settles once."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("extra suite forbidden"))
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)

    fault = (
        (False, subprocess.TimeoutExpired(["gh", "api"], 20))
        if post_fault_kind == "timeout"
        else (False, SimpleNamespace(returncode=1, stdout="", stderr="connection reset by peer"))
    )
    gh_state["status_post_faults"] = [fault]

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        # 1. First POST is never accepted remotely and loses transport -> stays pending (attempt=2).
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200, r1.text
        assert r1.json()["republished"] is False
        assert r1.json()["settled"] is False
        assert r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1
        assert len(gh_state["accepted_status_posts"]) == 0
        assert _count_events(queue, "test-959", "receipt_republished") == 0
        assert queue.get_task("impl-959").status == "needs_human"
        assert queue.outbox_get("test-959")["state"] == "pending"
        assert notices == []

        # 2. Next strict GET returns unknown -> stays pending, NO 2nd POST, NO restore, NO cap burn!
        gh_state["status_read_faults"] = [subprocess.TimeoutExpired(["gh", "api"], 20)]
        if entry_point == "http":
            r2 = client.post("/tasks/test-959/republish", headers=headers)
            assert r2.status_code == 200, r2.text
            assert r2.json()["republished"] is False
            assert r2.json()["settled"] is False
            assert r2.json()["outcome"] == "pending"
            assert len(gh_state["status_posts"]) == 1
            assert len(gh_state["accepted_status_posts"]) == 0
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.get_task_context("test-959")["suppressed_merge"]["attempt"] == 2
            assert notices == []

            # 3. Next strict GET sees verified absence (pending) -> retries ONCE within cap (attempt=3) -> settles once!
            r3 = client.post("/tasks/test-959/republish", headers=headers)
            assert r3.status_code == 200, r3.text
            b3 = r3.json()
            assert b3["republished"] is True
            assert b3["settled"] is True
            assert b3["outcome"] == ("published" if leave_to_coordinator else "merged")
            effective_notices = notices

    if entry_point == "restart":
        restarted_notices = []
        restarted_app = create_app(
            queue._db_path,
            project="project",
            pane_map={},
            watchdog_disabled=True,
            anomaly_disabled=True,
            coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
        )
        # Boot recovery hits unknown GET -> stays pending, NO repeat POST, NO restore, attempt stays 2.
        with TestClient(restarted_app) as client2:
            assert len(gh_state["status_posts"]) == 1
            assert len(gh_state["accepted_status_posts"]) == 0
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.outbox_get("test-959")["state"] == "pending"
            assert queue.get_task_context("test-959")["suppressed_merge"]["attempt"] == 2
            assert restarted_notices == []

            # Next replay sees verified absence -> retries ONCE within cap and settles once!
            rep = client2.post("/admin/replay-suppressed")
            assert rep.status_code == 200
            assert "test-959" in rep.json()["replayed"]
        effective_notices = restarted_notices

    # 1 failed never-accepted POST + 1 successful retry POST = 1 successful status write!
    assert len(gh_state["status_posts"]) == 2
    assert len(gh_state["accepted_status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert queue.get_task("impl-959").summary == "implemented #959"
    assert len([n for n in effective_notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )
    assert not [n for n in effective_notices if "kind=merge_bookkeeping_failed" in n]


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize("accepted_remotely", [True, False])
def test_republish_ambiguous_post_on_final_cap_attempt_confirms_if_accepted_or_refuses_if_absent(
    merge_case, monkeypatch, leave_to_coordinator, entry_point, accepted_remotely
):
    """x2 P1 Finding 1: on final cap attempt (op.attempt=2, cap=3), accepted ambiguous POST still confirms via strict GET; never-accepted refuses at cap without posting again or resetting cap."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("extra suite forbidden"))
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    # Bump initial op.attempt to 2 so the first republish attempt is attempt 3 (final allowed under cap=3).
    queue.external_op_mark(
        "merge:pr:959",
        "failed",
        last_error=f"head={head['sha']} base_changed",
        inc_attempt=True,
    )
    assert queue.external_op_get("merge:pr:959")["attempt"] == 2

    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["status_post_faults"] = [
        (accepted_remotely, subprocess.TimeoutExpired(["gh", "api"], 20))
    ]

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200, r1.text
        assert r1.json()["republished"] is False
        assert r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1
        assert queue.get_task_context("test-959")["suppressed_merge"]["attempt"] == 3

        if entry_point == "http":
            r2 = client.post("/tasks/test-959/republish", headers=headers)
            assert r2.status_code == 200, r2.text
            if accepted_remotely:
                assert r2.json()["republished"] is True
                assert r2.json()["settled"] is True
            else:
                assert r2.json()["republished"] is False
                assert r2.json()["settled"] is True
                assert r2.json()["outcome"] == "refused"
                assert r2.json()["reason"] == "merge_attempt_cap"
                # No cap reset: a subsequent republish call must still refuse at cap.
                r3 = client.post("/tasks/test-959/republish", headers=headers)
                assert r3.status_code == 200
                assert r3.json()["republished"] is False
                assert r3.json()["reason"] == "merge_attempt_cap"
            effective_notices = notices

    if entry_point == "restart":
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
            r3 = client2.post("/tasks/test-959/republish", headers=headers)
            assert r3.status_code == 200
            assert r3.json()["republished"] is False
            assert r3.json()["reason"] == (
                "already_republished" if accepted_remotely else "merge_attempt_cap"
            )
        effective_notices = restarted_notices

    # Never posts a 2nd time in either branch!
    assert len(gh_state["status_posts"]) == 1
    if accepted_remotely:
        assert len(gh_state["accepted_status_posts"]) == 1
        assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
        assert _count_events(queue, "test-959", "receipt_republished") == 1
        assert queue.get_task("impl-959").status == "completed"
        assert len([n for n in effective_notices if "kind=lineage_end" in n]) == (
            0 if leave_to_coordinator else 1
        )
    else:
        assert len(gh_state["accepted_status_posts"]) == 0
        assert gh_state["merge_calls"] == []
        assert _count_events(queue, "test-959", "receipt_republished") == 0
        assert queue.get_task("impl-959").status == "needs_human"
        assert queue.external_op_get("merge:pr:959")["attempt"] >= 3
    assert not [n for n in effective_notices if "kind=merge_bookkeeping_failed" in n]


@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_ambiguous_post_deterministic_boundary_refusal_stays_closed(
    merge_case, monkeypatch, entry_point
):
    """x2 P1 Finding 1: after an ambiguous POST, a deterministic boundary change (base moved) stays closed without extra success writes or restoration."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    record = _synthetic_pass_record(head["sha"], base_sha="b" * 40)
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["status_post_faults"] = [
        (True, subprocess.TimeoutExpired(["gh", "api"], 20))
    ]

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200 and r1.json()["outcome"] == "pending"
        assert sum("state=success" in call for call in gh_state["status_posts"]) == 1

        # Base branch advances before recovery GET -> deterministic refusal!
        gh_state["base_sha"] = "c" * 40
        if entry_point == "http":
            r2 = client.post("/tasks/test-959/republish", headers=headers)
            assert r2.status_code == 200
            assert r2.json()["republished"] is False
            assert r2.json()["outcome"] == "refused"
            assert r2.json()["reason"] == "base_changed"

    if entry_point == "restart":
        restarted_app = create_app(
            queue._db_path,
            project="project",
            pane_map={},
            watchdog_disabled=True,
            anomaly_disabled=True,
        )
        with TestClient(restarted_app):
            pass

    assert sum("state=success" in call for call in gh_state["status_posts"]) == 1
    assert any("state=pending" in call for call in gh_state["status_posts"])
    assert _count_events(queue, "test-959", "receipt_republished") == 0
    assert queue.get_task("impl-959").status == "needs_human"
    assert queue.outbox_get("test-959")["state"] == "applied"
    assert queue.external_op_get("merge:pr:959")["attempt"] == 2


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
@pytest.mark.parametrize("entry_point", ["http", "restart"])
def test_republish_recovery_confirms_bound_status_on_page_2_without_second_post(
    merge_case, monkeypatch, leave_to_coordinator, entry_point
):
    """x2 P1 Finding 2: 30 other contexts on page 1 + total_count=31 + bound status on page 2 confirms once with 0 extra POSTs."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("extra suite forbidden"))
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["other_statuses"] = [
        {"context": f"ci/job-{i:02d}", "state": "success", "description": "passed"}
        for i in range(30)
    ]
    gh_state["status_post_faults"] = [
        (True, subprocess.TimeoutExpired(["gh", "api"], 20))
    ]

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200 and r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1

        if entry_point == "http":
            r2 = client.post("/tasks/test-959/republish", headers=headers)
            assert r2.status_code == 200, r2.text
            assert r2.json()["republished"] is True
            assert r2.json()["settled"] is True
            effective_notices = notices

    if entry_point == "restart":
        restarted_notices = []
        restarted_app = create_app(
            queue._db_path,
            project="project",
            pane_map={},
            watchdog_disabled=True,
            anomaly_disabled=True,
            coordinator_notify_fn=lambda msg: restarted_notices.append(msg) or True,
        )
        with TestClient(restarted_app):
            pass
        effective_notices = restarted_notices

    # Must have read page 1 AND page 2, confirmed the page-2 bound status, and NEVER posted a 2nd time!
    assert any(u.endswith(f"/commits/{head['sha']}/status?page=2") for u in gh_state["status_read_urls"])
    assert len(gh_state["status_posts"]) == 1
    assert len(gh_state["accepted_status_posts"]) == 1
    assert len(gh_state["merge_calls"]) == (0 if leave_to_coordinator else 1)
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
    assert len([n for n in effective_notices if "kind=lineage_end" in n]) == (
        0 if leave_to_coordinator else 1
    )


@pytest.mark.parametrize("entry_point", ["http", "restart"])
@pytest.mark.parametrize(
    "bad_payload_kind",
    ["wrong_sha", "missing_sha", "failed_page2", "conflicting_duplicates"],
)
def test_republish_recovery_unknown_combined_status_never_posts_or_restores_then_confirms_once(
    merge_case, monkeypatch, entry_point, bad_payload_kind
):
    """x2 P1 Finding 2: recovery receiving wrong/missing SHA, failed pagination, or conflicting duplicates neither posts nor restores, then confirms once on a clean response."""
    queue, app, head, _, notices = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    record = _synthetic_pass_record(head["sha"])
    _seed_refused_republish_state(queue, head["sha"], record)
    gh_state = _wire_stateful_republish_env(monkeypatch, head["sha"], record)
    gh_state["status_post_faults"] = [
        (True, subprocess.TimeoutExpired(["gh", "api"], 20))
    ]
    expected_desc = github.independent_review_status_description(
        "claude",
        "review-959",
        expected={"head_sha": head["sha"], "base_sha": record["receipt"]["base_sha"]},
        receipt_digest=record["receipt"]["digest"],
    )

    headers = {"X-Agent-Crew-Project": "project"}
    with TestClient(app) as client:
        r1 = client.post("/tasks/test-959/republish", headers=headers)
        assert r1.status_code == 200 and r1.json()["outcome"] == "pending"
        assert len(gh_state["status_posts"]) == 1

        if bad_payload_kind == "wrong_sha":
            gh_state["status_read_faults"] = [
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "state": "success",
                        "sha": "e" * 40,
                        "total_count": 1,
                        "statuses": [{
                            "context": "crew/independent-review",
                            "state": "success",
                            "description": expected_desc,
                        }],
                    }),
                    stderr="",
                )
            ]
        elif bad_payload_kind == "missing_sha":
            gh_state["status_read_faults"] = [
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "state": "success",
                        "total_count": 1,
                        "statuses": [{
                            "context": "crew/independent-review",
                            "state": "success",
                            "description": expected_desc,
                        }],
                    }),
                    stderr="",
                )
            ]
        elif bad_payload_kind == "failed_page2":
            page1_30 = [
                {"context": f"ci/job-{i:02d}", "state": "success", "description": "ok"}
                for i in range(30)
            ]
            gh_state["status_read_faults"] = [
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "state": "success",
                        "sha": head["sha"],
                        "total_count": 31,
                        "statuses": page1_30,
                    }),
                    stderr="",
                ),
                SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502"),
            ]
        else:
            gh_state["status_read_faults"] = [
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "state": "failure",
                        "sha": head["sha"],
                        "total_count": 2,
                        "statuses": [
                            {"context": "crew/independent-review", "state": "success", "description": expected_desc},
                            {"context": "crew/independent-review", "state": "failure", "description": "conflict"},
                        ],
                    }),
                    stderr="",
                )
            ]

        if entry_point == "http":
            r_bad = client.post("/tasks/test-959/republish", headers=headers)
            assert r_bad.status_code == 200
            assert r_bad.json()["republished"] is False
            assert r_bad.json()["settled"] is False
            assert r_bad.json()["outcome"] == "pending"
            assert len(gh_state["status_posts"]) == 1
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.outbox_get("test-959")["state"] == "pending"

            r_ok = client.post("/tasks/test-959/republish", headers=headers)
            assert r_ok.status_code == 200
            assert r_ok.json()["republished"] is True
            assert r_ok.json()["settled"] is True

    if entry_point == "restart":
        restarted_app = create_app(
            queue._db_path,
            project="project",
            pane_map={},
            watchdog_disabled=True,
            anomaly_disabled=True,
        )
        with TestClient(restarted_app) as client2:
            # Boot recovery received unknown combined status -> stayed pending with 0 extra POSTs / 0 restores.
            assert len(gh_state["status_posts"]) == 1
            assert _count_events(queue, "test-959", "receipt_republished") == 0
            assert queue.get_task("impl-959").status == "needs_human"
            assert queue.outbox_get("test-959")["state"] == "pending"

            # Next replay gets clean complete response -> confirms once!
            rep = client2.post("/admin/replay-suppressed")
            assert rep.status_code == 200
            assert "test-959" in rep.json()["replayed"]

    assert len(gh_state["status_posts"]) == 1
    assert _count_events(queue, "test-959", "receipt_republished") == 1
    assert queue.get_task("impl-959").status == "completed"
