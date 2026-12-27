"""#1456: allow review-rooted lineages (externally built PRs) in auto-merge gates."""

import json
import sqlite3
import subprocess

import pytest
from fastapi.testclient import TestClient

from agent_crew import cli, conformance_gate, github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


HEAD = "05497256ebee4dd3bd4b434b4b357b98e50b4be3"
OLD_HEAD = "e72c16f0bbc5fd990c90e947aaba87e30d112926"
OTHER_HEAD = "b" * 40
REPO = "truhojunbot-tech/agent_crew"


def _patch_github(monkeypatch, *, head=HEAD, calls=None, published=None):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    calls = calls if calls is not None else []
    published = published if published is not None else []
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: head)
    monkeypatch.setattr(github, "receipt_destination",
                        lambda *a, **k: {"reason": "destination_not_strict"})
    monkeypatch.setattr(github, "head_checks_state", lambda *a, **k: ("none", ""))
    monkeypatch.setattr(github, "pr_hold_reason", lambda *a, **k: "")
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())

    def _publish(repo, sha, review_task_id, reviewer_agent, **kw):
        calls.append("status")
        published.append((repo, sha, review_task_id, reviewer_agent))
        return True

    monkeypatch.setattr(github, "publish_independent_review_status", _publish)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: calls.append("merge") or True)
    monkeypatch.setattr(github, "post_pr_comment", lambda *a, **k: calls.append("comment") or True)
    return calls, published


def _complete_review(queue: TaskQueue, task_id: str, *, verdict: str,
                     pr_number: int | None, reviewer: str = "codex",
                     ts: float = 10.0) -> None:
    with queue._connect() as db:
        db.execute(
            "UPDATE tasks SET status='completed', verdict=?, pr_number=?, "
            "status_changed_at=? WHERE task_id=?",
            (verdict, pr_number, ts, task_id),
        )
    if reviewer:
        queue.record_attribution(task_id, agent=reviewer, task_type="review")


def _submit_server_test(tmp_path, queue: TaskQueue, test_id: str, *,
                        pr_number: int = 1452, head_sha: str = HEAD,
                        outcome: str = "PASSED", test_record=None) -> None:
    app = create_app(
        str(tmp_path / "tasks.db"),
        pane_map={},
        project="agent_crew",
        push_fn=lambda *a, **k: None,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    record = ({"outcome": outcome, "head_sha": head_sha}
              if test_record is None else test_record)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, test_id)
        resp = client.post(f"/tasks/{test_id}/result", json={
            "task_id": test_id,
            "status": "completed",
            "summary": f"test {outcome}",
            "pr_number": pr_number,
            "error_info": {"script_test": record},
        })
    assert resp.status_code == 200, resp.text


# ---------------------------------------------------------------------------
# Server _auto_merge_pr: review-rooted lineages
# ---------------------------------------------------------------------------

def test_server_review_rooted_approve_and_pass_publishes_and_merges(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, published = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-r0", task_type="review", branch="alfred/batch-1227",
        description="Review externally built PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-r0", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452", task_type="test", branch="alfred/batch-1227",
        description="Script test PR #1452",
        context={"prev_task_id": "review-1452-r0", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452", pr_number=1452, head_sha=HEAD)

    assert calls == ["status", "merge"]
    assert published == [(REPO, HEAD, "review-1452-r0", "codex")]
    assert queue.external_op_get("merge:pr:1452")["state"] == "done"
    ctx = queue.get_task_context("review-1452-r0")
    assert ctx["conformance"] == "external_pr_no_implement"
    assert ctx["conformance_gate"]["conformance"] == "external_pr_no_implement"


def test_server_review_rooted_r_successor_approve_publishes_and_merges(tmp_path, monkeypatch):
    """Exact PR #1452 shape: root review r0 (RC on old head, no prev) -> r1 (approve on head) -> PASS."""
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, published = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-batch-1227-cx-final", task_type="review",
        branch="alfred/batch-1227", description="Initial review of PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": OLD_HEAD},
    ))
    _complete_review(queue, "review-1452-batch-1227-cx-final",
                     verdict="request_changes", pr_number=None, reviewer="codex", ts=10.0)

    queue.enqueue(TaskRequest(
        task_id="review-1452-batch-1227-cx-final-r1", task_type="review",
        branch="alfred/batch-1227", description="Delta review of PR #1452",
        context={"prev_task_id": "review-1452-batch-1227-cx-final",
                 "pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD,
                 "allow_duplicate_review": True},
    ))
    _complete_review(queue, "review-1452-batch-1227-cx-final-r1",
                     verdict="approve", pr_number=1452, reviewer="codex", ts=20.0)

    queue.enqueue(TaskRequest(
        task_id="test-rerun-1452-05497256", task_type="test",
        branch="alfred/batch-1227", description="Script test PR #1452",
        context={"prev_task_id": "review-1452-batch-1227-cx-final-r1",
                 "pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-rerun-1452-05497256", pr_number=1452, head_sha=HEAD)

    assert calls == ["status", "merge"]
    assert published == [(REPO, HEAD, "review-1452-batch-1227-cx-final-r1", "codex")]
    assert queue.external_op_get("merge:pr:1452")["state"] == "done"
    ctx = queue.get_task_context("review-1452-batch-1227-cx-final-r1")
    assert ctx["conformance"] == "external_pr_no_implement"


@pytest.mark.parametrize("dc_source,dc_value,should_merge", [
    ("context", {"governing_design": "#1456", "conforms": True, "why": "matches"}, True),
    ("context", {"governing_design": "#1456", "conforms": False, "why": "breaks invariant"}, False),
    ("context", {"verdict": "BLOCK"}, False),
    ("context", "malformed", False),
    ("description", {"governing_design": "#1456", "conforms": True, "why": "matches"}, True),
    ("description", {"governing_design": "#1456", "conforms": False, "why": "violates spec"}, False),
])
def test_server_review_rooted_design_conformance_checked_when_present(
        tmp_path, monkeypatch, dc_source, dc_value, should_merge):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    desc = "Review PR #1452"
    ctx = {"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD}
    if dc_source == "context":
        ctx["design_conformance"] = dc_value
    else:
        desc += "\n\n## Design conformance (auto)\n```json\n" + json.dumps(dc_value) + "\n```\n"

    queue.enqueue(TaskRequest(
        task_id="review-1452-dc", task_type="review", branch="alfred/batch-1227",
        description=desc, context=ctx,
    ))
    _complete_review(queue, "review-1452-dc", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-dc", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-dc", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-dc", pr_number=1452, head_sha=HEAD)

    if should_merge:
        assert calls == ["status", "merge"]
        assert queue.external_op_get("merge:pr:1452")["state"] == "done"
        saved = queue.get_task_context("review-1452-dc")
        assert "conformance" not in saved
        assert saved["conformance_gate"]["merge_allowed"] is True
    else:
        assert calls == []
        op = queue.external_op_get("merge:pr:1452")
        assert op["state"] == "failed"
        assert "design_conformance" in op["last_error"]


def test_server_review_rooted_request_changes_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-rc", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-rc", verdict="request_changes", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-rc", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-rc", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-rc", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "request_changes" in op["last_error"]


def test_server_review_rooted_head_mismatch_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=OTHER_HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-head", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-head", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-head", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-head", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-head", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "differs" in op["last_error"]


@pytest.mark.parametrize("record", [
    {},
    {"outcome": "INCOMPLETE", "head_sha": HEAD},
    {"outcome": "PASSED", "head_sha": OTHER_HEAD},
])
def test_server_review_rooted_missing_test_pass_refused(tmp_path, monkeypatch, record):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-nopass", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-nopass", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-nopass", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-nopass", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-nopass", pr_number=1452,
                        head_sha=HEAD, test_record=record)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "structured test PASS" in op["last_error"]
    # Completed review status must stay intact so a later rerun PASS can succeed.
    assert queue.get_task_status("review-1452-nopass") == "completed"


def test_server_review_rooted_missing_prev_target_refused(tmp_path, monkeypatch):
    """A review with a non-empty prev_task_id pointing to a missing row is NOT review-rooted."""
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-broken", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"prev_task_id": "missing-impl", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-broken", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-broken", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-broken", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-broken", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "lineage unresolved" in op["last_error"]


def test_server_review_rooted_same_provider_declared_author_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-self", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD,
                 "implementer_agent": "codex"},
    ))
    _complete_review(queue, "review-1452-self", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1452-self", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-self", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-self", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "reviewer agent equals implementer agent" in op["last_error"]


def test_server_review_rooted_wrong_pr_binding_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-other-pr-r0", task_type="review", branch="alfred/batch-1227",
        description="Review PR #999",
        context={"pr_number": 999, "repo": REPO, "reviewed_sha": OLD_HEAD},
    ))
    _complete_review(queue, "review-other-pr-r0", verdict="request_changes",
                     pr_number=999, reviewer="codex", ts=10.0)

    queue.enqueue(TaskRequest(
        task_id="review-1452-mismatch-pr", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"prev_task_id": "review-other-pr-r0", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-mismatch-pr", verdict="approve",
                     pr_number=1452, reviewer="codex", ts=20.0)

    queue.enqueue(TaskRequest(
        task_id="test-1452-mismatch-pr", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-mismatch-pr", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-mismatch-pr", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "not bound to PR #1452" in op["last_error"]


def test_server_review_rooted_later_rc_supersedes_earlier_approve(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="review-1452-early-ok", task_type="review", branch="alfred/batch-1227",
        description="Early approve",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1452-early-ok", verdict="approve",
                     pr_number=1452, reviewer="codex", ts=10.0)

    queue.enqueue(TaskRequest(
        task_id="review-1452-later-rc", task_type="review", branch="alfred/batch-1227",
        description="Later RC",
        context={"prev_task_id": "review-1452-early-ok", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD, "allow_duplicate_review": True},
    ))
    _complete_review(queue, "review-1452-later-rc", verdict="request_changes",
                     pr_number=1452, reviewer="codex", ts=20.0)

    queue.enqueue(TaskRequest(
        task_id="test-1452-stale-ok", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-1452-early-ok", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1452-stale-ok", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "latest completed review is review-1452-later-rc" in op["last_error"]


def test_server_implement_root_path_unchanged(tmp_path, monkeypatch):
    """Implement-rooted lineage still requires configured ADR-004 conformance gate."""
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    queue.enqueue(TaskRequest(
        task_id="impl-1456", task_type="implement", branch="agent/1456",
        description="Implement feature", context={"issue": 1456, "repo": REPO},
    ))
    queue.submit_result("impl-1456", TaskResult("impl-1456", "completed", "done"))
    queue.record_attribution("impl-1456", agent="gemini", task_type="implement")

    queue.enqueue(TaskRequest(
        task_id="review-1456", task_type="review", branch="agent/1456",
        description="Review feature",
        context={"prev_task_id": "impl-1456", "pr_number": 1456,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-1456", verdict="approve", pr_number=1456, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-1456", task_type="test", branch="agent/1456",
        description="Test feature",
        context={"prev_task_id": "review-1456", "pr_number": 1456,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-1456", pr_number=1456, head_sha=HEAD)

    assert calls == []
    assert queue.get_task_status("impl-1456") == "needs_human"
    op = queue.external_op_get("merge:pr:1456")
    assert op["state"] == "failed"
    assert "conformance gate not configured" in op["last_error"]

    # When conformance gate allows, implement-rooted merges normally.
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    queue.enqueue(TaskRequest(
        task_id="test-1456-ok", task_type="test", branch="agent/1456",
        description="Test feature retry",
        context={"prev_task_id": "review-1456", "pr_number": 1456,
                 "repo": REPO, "reviewed_sha": HEAD, "allow_duplicate_review": True},
    ))
    _submit_server_test(tmp_path, queue, "test-1456-ok", pr_number=1456, head_sha=HEAD)
    assert calls == ["status", "merge"]
    assert queue.external_op_get("merge:pr:1456")["state"] == "done"


# ---------------------------------------------------------------------------
# CLI _auto_merge_pr: review-rooted lineages & unchanged implement-root path
# ---------------------------------------------------------------------------

def _complete_test_pass(queue: TaskQueue, task_id: str, *, pr_number: int,
                        head_sha: str = HEAD, outcome: str = "PASSED") -> None:
    queue.submit_result(task_id, TaskResult(
        task_id, "completed", f"test {outcome}", pr_number=pr_number,
        error_info={"script_test": {"outcome": outcome, "head_sha": head_sha}},
    ))


def test_cli_review_rooted_approve_and_pass_publishes_and_merges(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, published = _patch_github(monkeypatch, head=HEAD)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    queue.enqueue(TaskRequest(
        task_id="review-cli-r0", task_type="review", branch="alfred/batch-1227",
        description="Initial review",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": OLD_HEAD},
    ))
    _complete_review(queue, "review-cli-r0", verdict="request_changes",
                     pr_number=None, reviewer="codex", ts=10.0)

    queue.enqueue(TaskRequest(
        task_id="review-cli-r1", task_type="review", branch="alfred/batch-1227",
        description="Delta review",
        context={"prev_task_id": "review-cli-r0", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD, "allow_duplicate_review": True},
    ))
    _complete_review(queue, "review-cli-r1", verdict="approve",
                     pr_number=1452, reviewer="codex", ts=20.0)

    queue.enqueue(TaskRequest(
        task_id="test-cli-1452", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-cli-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(queue, "test-cli-1452", pr_number=1452, head_sha=HEAD)

    merged = cli._auto_merge_pr(
        1452, REPO, queue=queue, review_id="review-cli-r1",
        project="agent_crew", db=str(db),
    )
    assert merged is True
    assert calls == ["status", "merge"]
    assert published == [(REPO, HEAD, "review-cli-r1", "codex")]
    assert queue.get_task_context("review-cli-r1")["conformance"] == "external_pr_no_implement"


@pytest.mark.parametrize("case", ["rc", "head_mismatch", "missing_pass", "dc_block"])
def test_cli_review_rooted_refusals(tmp_path, monkeypatch, case):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    pr_head = OTHER_HEAD if case == "head_mismatch" else HEAD
    calls, _ = _patch_github(monkeypatch, head=pr_head)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    ctx = {"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD}
    if case == "dc_block":
        ctx["design_conformance"] = {"conforms": False, "why": "does not conform"}
    queue.enqueue(TaskRequest(
        task_id="review-cli-ref", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452", context=ctx,
    ))
    _complete_review(
        queue, "review-cli-ref",
        verdict="request_changes" if case == "rc" else "approve",
        pr_number=1452, reviewer="codex",
    )

    if case != "missing_pass":
        queue.enqueue(TaskRequest(
            task_id="test-cli-ref", task_type="test", branch="alfred/batch-1227",
            description="Test PR #1452",
            context={"prev_task_id": "review-cli-ref", "pr_number": 1452,
                     "repo": REPO, "reviewed_sha": HEAD},
        ))
        _complete_test_pass(queue, "test-cli-ref", pr_number=1452, head_sha=HEAD)

    merged = cli._auto_merge_pr(
        1452, REPO, queue=queue, review_id="review-cli-ref",
        project="agent_crew", db=str(db),
    )
    assert merged is False
    assert calls == []
    if case == "missing_pass":
        assert queue.get_task_status("review-cli-ref") == "completed"


def test_cli_implement_root_path_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    queue.enqueue(TaskRequest(
        task_id="impl-cli-1456", task_type="implement", branch="agent/1456",
        description="Implement feature", context={"issue": 1456, "repo": REPO},
    ))
    queue.submit_result("impl-cli-1456", TaskResult("impl-cli-1456", "completed", "done"))
    queue.record_attribution("impl-cli-1456", agent="gemini", task_type="implement")

    queue.enqueue(TaskRequest(
        task_id="review-cli-1456", task_type="review", branch="agent/1456",
        description="Review feature",
        context={"prev_task_id": "impl-cli-1456", "pr_number": 1456,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(queue, "review-cli-1456", verdict="approve", pr_number=1456, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-cli-1456", task_type="test", branch="agent/1456",
        description="Test feature",
        context={"prev_task_id": "review-cli-1456", "pr_number": 1456,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(queue, "test-cli-1456", pr_number=1456, head_sha=HEAD)

    # Gate unset -> refused and implement task marked needs_human.
    merged = cli._auto_merge_pr(
        1456, REPO, queue=queue, review_id="review-cli-1456",
        impl_id="impl-cli-1456", project="agent_crew", task="Implement feature",
        issue=1456, db=str(db),
    )
    assert merged is False
    assert calls == []
    assert queue.get_task_status("impl-cli-1456") == "needs_human"

    # Gate allows -> publishes and merges.
    monkeypatch.setattr(cli, "_conformance_gate_allows_merge", lambda *a, **k: True)
    merged = cli._auto_merge_pr(
        1456, REPO, queue=queue, review_id="review-cli-1456",
        impl_id="impl-cli-1456", project="agent_crew", task="Implement feature",
        issue=1456, db=str(db),
    )
    assert merged is True
    assert calls == ["status", "merge"]


def test_cli_review_rooted_design_conformance_allow(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    queue.enqueue(TaskRequest(
        task_id="review-cli-dc-ok", task_type="review", branch="alfred/batch-1227",
        description="Review PR #1452",
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD,
                 "design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
    ))
    _complete_review(queue, "review-cli-dc-ok", verdict="approve", pr_number=1452, reviewer="codex")

    queue.enqueue(TaskRequest(
        task_id="test-cli-dc-ok", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-cli-dc-ok", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(queue, "test-cli-dc-ok", pr_number=1452, head_sha=HEAD)

    merged = cli._auto_merge_pr(
        1452, REPO, queue=queue, review_id="review-cli-dc-ok",
        project="agent_crew", db=str(db),
    )
    assert merged is True
    assert calls == ["status", "merge"]
    saved = queue.get_task_context("review-cli-dc-ok")
    assert "conformance" not in saved
    assert saved["conformance_gate"]["merge_allowed"] is True

