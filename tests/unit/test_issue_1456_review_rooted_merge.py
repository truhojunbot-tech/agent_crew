"""#1456: allow review-rooted lineages (externally built PRs) in auto-merge gates."""

import json
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from agent_crew import cli, github, loop
from agent_crew import script_tester as st
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_1453_change_selection import mock_pr

HEAD = "05497256ebee4dd3bd4b434b4b357b98e50b4be3"
OLD_HEAD = "e72c16f0bbc5fd990c90e947aaba87e30d112926"
OTHER_HEAD = "b" * 40
REPO = "truhojunbot-tech/agent_crew"
BASE = "a" * 40
STATE = {"test_command": "pytest tests"}


@pytest.fixture(autouse=True)
def strict_receipts(tmp_path, monkeypatch):
    """Keep receipt planning and validation real, with local Git and suite doubles."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.delenv("AGENT_CREW_TEST_SCOPE", raising=False)
    monkeypatch.setenv("AGENT_CREW_BASE", str(tmp_path))
    (tmp_path / "state.json").write_text(json.dumps(STATE))
    monkeypatch.setattr(st, "pr_base_branch", lambda pr, repo: "main" if repo == REPO else "")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (BASE, HEAD))
    monkeypatch.setattr(st, "Checkout", lambda *a: nullcontext(str(tmp_path)))
    monkeypatch.setattr(st, "_git", lambda *a: subprocess.CompletedProcess(a, 0, "tree"))
    monkeypatch.setattr(st, "_suite_run", lambda *a, **kw: (
        st.RunOutcome(0, counts={"passed": 1}), bool(kw["selection_digest"])))


def _pass_record(db, *, head_sha=HEAD, force_full=True):
    record = st.run_script_test(
        str(Path(db).parent), base_sha=BASE, head_sha=head_sha, state=STATE,
        cache_dir=str(Path(db).parent / "script_test_cache"), project="agent_crew",
        force_full=force_full, runner=lambda *a, **kw: st.RunOutcome(0, counts={"passed": 1}))
    assert record["outcome"] == st.PASSED, record
    return record


def _patch_github(monkeypatch, *, head=HEAD, calls=None, published=None):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    calls = calls if calls is not None else []
    published = published if published is not None else []
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: head)
    monkeypatch.setattr(github, "receipt_destination", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "defer_receipt_publication", lambda *a: {"reason": "invalid"})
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
                        test_record=None) -> None:
    app = create_app(
        str(tmp_path / "tasks.db"),
        pane_map={},
        state_path=str(tmp_path / "state.json") if (tmp_path / "state.json").exists() else None,
        worktree_map={"tester": str(tmp_path)},
        project="agent_crew",
        push_fn=lambda *a, **k: None,
        watchdog_disabled=True,
        anomaly_disabled=True,
    )
    record = _pass_record(queue.db_path, head_sha=head_sha) if test_record is None else test_record
    with TestClient(app) as client:
        record_dispatch_provenance(queue, test_id)
        resp = client.post(f"/tasks/{test_id}/result", json={
            "task_id": test_id,
            "status": "completed",
            "summary": "script test",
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
    assert "receipt_missing" in op["last_error"]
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
                        head_sha: str = HEAD) -> None:
    queue.submit_result(task_id, TaskResult(
        task_id, "completed", "test PASSED", pr_number=pr_number,
        error_info={"script_test": _pass_record(queue.db_path, head_sha=head_sha)},
    ))


def _run_review_merge(db, review_id, *extra):
    return CliRunner().invoke(cli.crew, [
        "run", "--db", str(db), "--auto-merge", "--review-id", review_id, *extra,
    ])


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

    result = _run_review_merge(db, "review-cli-r1")
    assert result.exit_code == 0, result.output
    assert "Auto-merged PR #1452" in result.output
    assert {t.task_id for t in queue.list_tasks()} == {
        "review-cli-r0", "review-cli-r1", "test-cli-1452",
    }
    assert calls == ["status", "merge"]
    assert published == [(REPO, HEAD, "review-cli-r1", "codex")]
    assert queue.get_task_context("review-cli-r1")["conformance"] == "external_pr_no_implement"


@pytest.mark.parametrize("case,reason", [
    ("rc", "request_changes"),
    ("head_mismatch", "differs from reviewed SHA"),
    ("missing_pass", "receipt_missing"),
    ("dc_block", "Conformance gate BLOCK"),
    ("wrong_repo", "repository"),
])
def test_cli_review_rooted_refusals(tmp_path, monkeypatch, case, reason):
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

    repo = "other/repo" if case == "wrong_repo" else REPO
    result = _run_review_merge(db, "review-cli-ref", "--repo", repo)
    assert result.exit_code == 1, result.output
    assert reason in result.output
    assert calls == []
    if case == "missing_pass":
        assert queue.get_task_status("review-cli-ref") == "completed"


@pytest.mark.parametrize("args", [
    ["--review-id", "review-cli-ref"],
    ["--auto-merge", "--review-id", ""],
    ["--auto-merge", "--review-id", "review-cli-ref", "implement this"],
    ["--auto-merge", "--review-id", "review-cli-ref", "--create-pr"],
])
def test_cli_review_selection_rejects_ambiguous_invocations(tmp_path, args):
    db = tmp_path / "tasks.db"
    result = CliRunner().invoke(cli.crew, ["run", "--db", str(db), *args])
    assert result.exit_code == 2, result.output
    assert "--review-id" in result.output
    assert not db.exists()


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

    # The external selector cannot run an implementation gate with missing inputs.
    result = _run_review_merge(db, "review-cli-1456")
    assert result.exit_code == 1, result.output
    assert "review-rooted" in result.output
    assert queue.get_task_status("impl-cli-1456") == "completed"
    assert calls == []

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

    cli._write_state(str(tmp_path), "agent_crew", {"db": str(db)})
    monkeypatch.delenv("AGENT_CREW_DEFAULT_RISK_TIER", raising=False)
    result = CliRunner().invoke(cli.crew, [
        "run", "--project", "agent_crew", "--base", str(tmp_path),
        "--auto-merge", "--review-id", "review-cli-dc-ok",
    ])
    assert result.exit_code == 0, result.output
    assert calls == ["status", "merge"]
    saved = queue.get_task_context("review-cli-dc-ok")
    assert "conformance" not in saved
    assert saved["conformance_gate"]["merge_allowed"] is True


# ---------------------------------------------------------------------------
# PR #1457 review fixes: author conflict across chain & conformance reconciliation
# ---------------------------------------------------------------------------

def _enqueue_review_chain(
    queue: TaskQueue,
    *,
    pr_number: int = 1452,
    root_id: str = "review-chain-r0",
    succ_id: str = "review-chain-r1",
    root_ctx: dict | None = None,
    succ_ctx: dict | None = None,
    root_desc: str = "Initial review of PR #1452",
    succ_desc: str = "Delta review of PR #1452",
    root_reviewer: str = "codex",
    succ_reviewer: str = "gemini",
) -> None:
    r0_ctx = {"pr_number": pr_number, "repo": REPO, "reviewed_sha": OLD_HEAD}
    if root_ctx:
        r0_ctx.update(root_ctx)
    queue.enqueue(TaskRequest(
        task_id=root_id, task_type="review", branch="alfred/batch-1227",
        description=root_desc, context=r0_ctx,
    ))
    _complete_review(queue, root_id, verdict="request_changes",
                     pr_number=pr_number, reviewer=root_reviewer, ts=10.0)

    r1_ctx = {
        "prev_task_id": root_id, "pr_number": pr_number, "repo": REPO,
        "reviewed_sha": HEAD, "allow_duplicate_review": True,
    }
    if succ_ctx:
        r1_ctx.update(succ_ctx)
    queue.enqueue(TaskRequest(
        task_id=succ_id, task_type="review", branch="alfred/batch-1227",
        description=succ_desc, context=r1_ctx,
    ))
    _complete_review(queue, succ_id, verdict="approve",
                     pr_number=pr_number, reviewer=succ_reviewer, ts=20.0)


@pytest.mark.parametrize(
    "root_author,succ_author,reviewer,should_allow",
    [
        # Finding 1 exact case: root declares gemini, successor declares codex, reviewer is gemini.
        ("gemini", "codex", "gemini", False),
        # Reverse order: root declares codex, successor declares gemini, reviewer is gemini.
        ("codex", "gemini", "gemini", False),
        # Reverse reviewer match: root declares codex, successor declares gemini, reviewer is codex.
        ("codex", "gemini", "codex", False),
        # Contradictory author families even when neither matches reviewer (both orders).
        ("claude", "codex", "gemini", False),
        ("codex", "claude", "gemini", False),
        # Alias matches reviewer across chain (both orders).
        ("agy", "codex", "gemini", False),
        ("codex", "agy", "gemini", False),
        ("agy", None, "gemini", False),
        (None, "agy", "gemini", False),
        ("agy-claude", None, "claude_cloud", False),
        ("claude_cloud", "claude", "agy-claude", False),
        # Consistent independent declarations (including aliases and single-side declarations).
        ("gemini", "agy", "codex", True),
        ("agy", "gemini-2.5", "codex", True),
        ("claude", "agy-claude", "codex", True),
        ("claude_cloud", "claude", "codex", True),
        ("claude", "claude", "codex", True),
        ("claude", None, "codex", True),
        (None, "claude", "codex", True),
        # Truly undeclared external PR.
        (None, None, "codex", True),
        (None, None, "gemini", True),
    ],
)
def test_independent_review_for_head_review_chain_declared_authors(
        tmp_path, monkeypatch, root_author, succ_author, reviewer, should_allow):
    _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    root_ctx = {"implementer_agent": root_author} if root_author is not None else {}
    succ_ctx = {"implementer_agent": succ_author} if succ_author is not None else {}
    _enqueue_review_chain(
        queue, root_ctx=root_ctx, succ_ctx=succ_ctx, succ_reviewer=reviewer,
    )

    sha, agent, review_id, reason = github.independent_review_for_head(
        queue, 1452, REPO, "review-chain-r1",
    )
    if should_allow:
        assert (sha, agent, review_id, reason) == (
            HEAD, reviewer, "review-chain-r1", "independent approval",
        )
    else:
        assert sha == ""
        assert agent == ""
        assert review_id == ""
        assert reason


def test_independent_review_for_head_rejects_non_string_declared_author(tmp_path, monkeypatch):
    _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    _enqueue_review_chain(
        queue, root_ctx={"implementer_agent": ["codex"]}, succ_ctx={}, succ_reviewer="gemini",
    )
    sha, _, _, reason = github.independent_review_for_head(queue, 1452, REPO, "review-chain-r1")
    assert sha == ""
    assert "implementer_agent" in reason


@pytest.mark.parametrize("root_author,succ_author,reviewer", [
    ("gemini", "codex", "gemini"),
    ("claude", "codex", "gemini"),
    ("agy", "codex", "gemini"),
])
def test_server_and_cli_refuse_conflicting_or_self_declared_authors(
        tmp_path, monkeypatch, root_author, succ_author, reviewer):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)

    # Server path
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    calls_srv, _ = _patch_github(monkeypatch, head=HEAD)
    q_srv = TaskQueue(str(server_dir / "tasks.db"))
    _enqueue_review_chain(
        q_srv,
        root_ctx={"implementer_agent": root_author},
        succ_ctx={"implementer_agent": succ_author},
        succ_reviewer=reviewer,
    )
    q_srv.enqueue(TaskRequest(
        task_id="test-srv-author", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-chain-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(server_dir, q_srv, "test-srv-author", pr_number=1452, head_sha=HEAD)
    assert calls_srv == []
    assert q_srv.external_op_get("merge:pr:1452")["state"] == "failed"
    assert q_srv.get_task_status("review-chain-r1") == "completed"

    # CLI path
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir()
    calls_cli, _ = _patch_github(monkeypatch, head=HEAD)
    db_cli = cli_dir / "tasks.db"
    q_cli = TaskQueue(str(db_cli))
    _enqueue_review_chain(
        q_cli,
        root_ctx={"implementer_agent": root_author},
        succ_ctx={"implementer_agent": succ_author},
        succ_reviewer=reviewer,
    )
    q_cli.enqueue(TaskRequest(
        task_id="test-cli-author", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-chain-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(q_cli, "test-cli-author", pr_number=1452, head_sha=HEAD)
    merged = cli._auto_merge_pr(
        1452, REPO, queue=q_cli, review_id="review-chain-r1",
        project="agent_crew", db=str(db_cli),
    )
    assert merged is False
    assert calls_cli == []
    assert q_cli.get_task_status("review-chain-r1") == "completed"


_CONFORMANCE_BLOCK_CASES = [
    *(
        pytest.param(
            {}, "Root review", {},
            f"Delta review\n\n## Design conformance\n```json\n{payload}\n```\n",
            id=f"duplicate_{case}",
        )
        for case, payload in [
            ("verdict_block_allow", '{"verdict":"BLOCK","verdict":"ALLOW"}'),
            ("verdict_allow_block", '{"verdict":"ALLOW","verdict":"BLOCK"}'),
            ("conforms_false_true", '{"conforms":false,"conforms":true}'),
            ("conforms_true_false", '{"conforms":true,"conforms":false}'),
            ("escaped_verdict", r'{"verdict":"ALLOW","verdi\u0063t":"ALLOW"}'),
        ]
    ),
    pytest.param(
        {"design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
        "Root review",
        {},
        'Delta review\n\n## Design conformance (auto)\n```json\n{"verdict": "BLOCK", "why": "breaks invariant"}\n```\n',
        id="root_ctx_allow_vs_succ_desc_block",
    ),
    pytest.param(
        {},
        'Root review\n\n## Design conformance (auto)\n```json\n{"verdict": "BLOCK", "why": "breaks invariant"}\n```\n',
        {"design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
        "Delta review",
        id="root_desc_block_vs_succ_ctx_allow",
    ),
    pytest.param(
        {},
        "Root review",
        {"design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
        'Delta review\n\n## Design conformance (auto)\n```json\n{"conforms": false, "why": "conflict"}\n```\n',
        id="same_task_ctx_allow_vs_desc_conforms_false",
    ),
    pytest.param(
        {"design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
        "Root review",
        {},
        'Delta review\n\n## Design conformance (auto)\n```json\n{"conforms": false, "why": "truncated',
        id="root_ctx_allow_vs_succ_truncated_fence",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        'Delta review\n\n## Design conformance (auto)\n```json\n{"conforms": false, "why": "truncated',
        id="truncated_json_fence_eof",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        'Delta review\n\n## Design conformance (auto)\n```json\n{"conforms": false\n\n## Prior directives\n- note\n',
        id="truncated_json_fence_before_next_heading",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        "Delta review\n\n## Design conformance (auto)\n```\n{\"conforms\": false}\n```\n",
        id="non_json_fence_under_conformance_heading",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        "Delta review\n\n## Design conformance (auto)\nBLOCK: violates spec\n",
        id="prose_under_conformance_heading",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        "Delta review\n\n## Design conformance (auto)\n```json\n```\n",
        id="empty_json_fence",
    ),
    pytest.param(
        {},
        "Root review",
        {"design_conformance": None},
        "Delta review",
        id="explicit_null_context_design_conformance",
    ),
    pytest.param(
        {},
        "Root review",
        {"design_conformance": {"conforms": True, "verdict": "BLOCK"}},
        "Delta review",
        id="payload_internal_conflict_conforms_true_verdict_block",
    ),
    pytest.param(
        {},
        "Root review",
        {},
        (
            'Delta review\n\n## Design conformance (auto)\n```json\n{"conforms": true}\n```\n\n'
            '## Design conformance (override)\n```json\n{"verdict": "BLOCK"}\n```\n'
        ),
        id="multiple_description_sections_allow_then_block",
    ),
]


@pytest.mark.parametrize("root_ctx,root_desc,succ_ctx,succ_desc", _CONFORMANCE_BLOCK_CASES)
def test_server_review_rooted_conformance_conflicts_and_malformed_block_merge(
        tmp_path, monkeypatch, root_ctx, root_desc, succ_ctx, succ_desc):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    queue = TaskQueue(str(tmp_path / "tasks.db"))

    _enqueue_review_chain(
        queue, root_ctx=root_ctx, root_desc=root_desc,
        succ_ctx=succ_ctx, succ_desc=succ_desc, succ_reviewer="codex",
    )
    queue.enqueue(TaskRequest(
        task_id="test-dc-srv", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-chain-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(tmp_path, queue, "test-dc-srv", pr_number=1452, head_sha=HEAD)

    assert calls == []
    op = queue.external_op_get("merge:pr:1452")
    assert op["state"] == "failed"
    assert "design_conformance" in op["last_error"]
    saved = queue.get_task_context("review-chain-r1")
    assert saved.get("conformance") != "external_pr_no_implement"
    assert saved["conformance_gate"]["merge_allowed"] is False
    assert saved["conformance_gate"]["verdict"] == "BLOCK"
    assert queue.get_task_status("review-chain-r1") == "completed"


@pytest.mark.parametrize("root_ctx,root_desc,succ_ctx,succ_desc", _CONFORMANCE_BLOCK_CASES)
def test_cli_review_rooted_conformance_conflicts_and_malformed_block_merge(
        tmp_path, monkeypatch, root_ctx, root_desc, succ_ctx, succ_desc):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    _enqueue_review_chain(
        queue, root_ctx=root_ctx, root_desc=root_desc,
        succ_ctx=succ_ctx, succ_desc=succ_desc, succ_reviewer="codex",
    )
    queue.enqueue(TaskRequest(
        task_id="test-dc-cli", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-chain-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(queue, "test-dc-cli", pr_number=1452, head_sha=HEAD)

    result = _run_review_merge(db, "review-chain-r1")
    assert result.exit_code == 1, result.output
    assert "Conformance gate BLOCK" in result.output
    assert calls == []
    saved = queue.get_task_context("review-chain-r1")
    assert saved.get("conformance") != "external_pr_no_implement"
    assert saved["conformance_gate"]["merge_allowed"] is False
    assert saved["conformance_gate"]["verdict"] == "BLOCK"
    assert queue.get_task_status("review-chain-r1") == "completed"


def test_single_review_truncated_json_fence_blocked_on_server_and_cli(tmp_path, monkeypatch):
    """Exact single-review truncated fence case from review finding #2."""
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    truncated_desc = (
        "Review PR #1452\n\n"
        "## Design conformance (auto)\n"
        "```json\n"
        '{"governing_design": "#1456", "conforms": false, "why": "cut off'
    )

    # Server
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    calls_srv, _ = _patch_github(monkeypatch, head=HEAD)
    q_srv = TaskQueue(str(srv_dir / "tasks.db"))
    q_srv.enqueue(TaskRequest(
        task_id="review-trunc-only", task_type="review", branch="alfred/batch-1227",
        description=truncated_desc,
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(q_srv, "review-trunc-only", verdict="approve", pr_number=1452, reviewer="codex")
    q_srv.enqueue(TaskRequest(
        task_id="test-trunc-srv", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-trunc-only", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _submit_server_test(srv_dir, q_srv, "test-trunc-srv", pr_number=1452, head_sha=HEAD)
    assert calls_srv == []
    assert q_srv.external_op_get("merge:pr:1452")["state"] == "failed"
    assert q_srv.get_task_context("review-trunc-only").get("conformance") != "external_pr_no_implement"
    assert q_srv.get_task_status("review-trunc-only") == "completed"

    # CLI
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir()
    calls_cli, _ = _patch_github(monkeypatch, head=HEAD)
    db_cli = cli_dir / "tasks.db"
    q_cli = TaskQueue(str(db_cli))
    q_cli.enqueue(TaskRequest(
        task_id="review-trunc-cli", task_type="review", branch="alfred/batch-1227",
        description=truncated_desc,
        context={"pr_number": 1452, "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_review(q_cli, "review-trunc-cli", verdict="approve", pr_number=1452, reviewer="codex")
    q_cli.enqueue(TaskRequest(
        task_id="test-trunc-cli", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-trunc-cli", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(q_cli, "test-trunc-cli", pr_number=1452, head_sha=HEAD)
    merged = cli._auto_merge_pr(
        1452, REPO, queue=q_cli, review_id="review-trunc-cli",
        project="agent_crew", db=str(db_cli),
    )
    assert merged is False
    assert calls_cli == []
    assert q_cli.get_task_context("review-trunc-cli").get("conformance") != "external_pr_no_implement"
    assert q_cli.get_task_status("review-trunc-cli") == "completed"


def test_consistent_allowing_conformance_across_chain_and_sources_merges(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    calls, _ = _patch_github(monkeypatch, head=HEAD)
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))

    _enqueue_review_chain(
        queue,
        root_ctx={"design_conformance": {"governing_design": "#1456", "conforms": True, "why": "ok"}},
        succ_desc=(
            "Delta review\n\n## Design conformance (auto)\n```json\n"
            '{"governing_design": "#1456", "conforms": true, "why": "still ok"}\n```\n\n'
            "Please verify tests.\n"
        ),
        succ_reviewer="codex",
    )
    queue.enqueue(TaskRequest(
        task_id="test-consistent-dc", task_type="test", branch="alfred/batch-1227",
        description="Test PR #1452",
        context={"prev_task_id": "review-chain-r1", "pr_number": 1452,
                 "repo": REPO, "reviewed_sha": HEAD},
    ))
    _complete_test_pass(queue, "test-consistent-dc", pr_number=1452, head_sha=HEAD)

    merged = cli._auto_merge_pr(
        1452, REPO, queue=queue, review_id="review-chain-r1",
        project="agent_crew", db=str(db),
    )
    assert merged is True
    assert calls == ["status", "merge"]
    saved = queue.get_task_context("review-chain-r1")
    assert "conformance" not in saved
    assert saved["conformance_gate"]["merge_allowed"] is True



def _strict_case_record(tmp_path, monkeypatch, case):
    # The explicit project differs from the DB directory name. Only that
    # project's operator scope can select this file.
    if case == "targeted":
        (tmp_path / "agent_crew").mkdir()
        (tmp_path / "agent_crew/test_scope.json").write_text('{"full_suite": false}')
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests/test_one.py").write_text("def test_one(): pass")
        monkeypatch.setattr(st, "pr_test_paths", lambda *a: (set(), {"tests/test_one.py"}))
    else:
        snapshots = tmp_path / "script_test_cache/testmon"
        snapshots.mkdir(parents=True)
        (snapshots / f"{BASE}-suite.json").touch()
        monkeypatch.setattr(st.script_testmon, "enabled", lambda: True)
        monkeypatch.setattr(st, "_selection_digest", lambda *a: "1" * 64)
    record = _pass_record(tmp_path / "tasks.db", force_full=case == "full_fallback")
    if case == "targeted":
        assert record["selected_test_files"] == ["tests/test_one.py"]
    elif case == "full_fallback":
        assert record["selection_mode"] == "full"
    else:
        assert record["selection_mode"] == "testmon"

    return record


@pytest.mark.parametrize("entry", ["inline", "review-id", "helper", "server"])
@pytest.mark.parametrize("case,refusal", [
    ("targeted", ""),
    ("testmon", ""),
    ("full_fallback", ""),
    ("base", "base_changed"),
    ("head", "head_changed"),
    ("snapshot_digest", "datafile_digest_mismatch"),
    ("receipt_digest", "receipt_corrupt"),
    ("missing_metadata", "selection_mode_mismatch"),
    ("missing_base", "receipt_inputs_unavailable"),
])
def test_strict_merge_receipt(tmp_path, monkeypatch, capsys, entry, case, refusal):
    calls, _ = _patch_github(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    db = tmp_path / "tasks.db"
    queue = TaskQueue(str(db))
    ctx = {"repo": REPO, "pr_number": 7, "reviewed_sha": HEAD}
    if entry == "inline":
        queue.enqueue(TaskRequest("impl", "implement", "Build", branch="main"))
        queue.submit_result("impl", TaskResult("impl", "completed", "done", pr_number=7))
        queue.record_attribution("impl", agent="gemini", task_type="implement")
        ctx["prev_task_id"] = "impl"
        monkeypatch.setattr(cli, "_require_run_admission", lambda *a: None)
        monkeypatch.setattr(loop, "enqueue_implement", lambda *a, **kw: "impl")
        monkeypatch.setattr(cli, "_conformance_gate_allows_merge", lambda *a, **kw: True)
    queue.enqueue(TaskRequest("review", "review", "Review", branch="main", context=ctx))
    _complete_review(queue, "review", verdict="approve", pr_number=7)
    queue.enqueue(TaskRequest("test", "test", "Test", branch="main",
                              context={**ctx, "prev_task_id": "review"}))

    record = _strict_case_record(tmp_path, monkeypatch, case)
    mock_pr(monkeypatch, "unknown" if case == "missing_metadata" else "ordinary")

    def current_refs(repo, *, base_branch, pr_number):
        assert (repo, base_branch, pr_number) == (str(tmp_path), "main", 7)
        return (OLD_HEAD if case == "base" else BASE, OTHER_HEAD if case == "head" else HEAD)

    monkeypatch.setattr(st, "resolve_refs", current_refs)
    if case == "full_fallback":
        def check_fallback(repo, pr, expected):
            assert expected["selection_mode"] == "testmon"
            assert expected["allow_full_fallback"]
            return {"reason": ""}

        monkeypatch.setattr(github, "receipt_boundary", check_fallback)
    elif case == "snapshot_digest":
        monkeypatch.setattr(st, "_selection_digest", lambda *a: "2" * 64)
    elif case == "receipt_digest":
        record["receipt"]["digest"] = "corrupt"
    elif case == "missing_base":
        monkeypatch.setattr(st, "pr_base_branch", lambda *a: "")

    if entry == "server":
        _submit_server_test(tmp_path, queue, "test", pr_number=7, test_record=record)
        op = queue.external_op_get("merge:pr:7")
        assert op["state"] == ("failed" if refusal else "done"), op
        output = op["last_error"] or ""
    else:
        queue.submit_result("test", TaskResult("test", "completed", "PASS", pr_number=7,
                                               error_info={"script_test": record}))
        options = ["--project", "agent_crew", "--base", str(tmp_path)]
        if entry == "helper":
            merged = cli._auto_merge_pr(7, REPO, queue=queue, review_id="review",
                                        project="agent_crew", db=str(db))
            output = capsys.readouterr().out
            assert merged == (not refusal), output
        elif entry == "review-id":
            monkeypatch.setattr(TaskQueue, "enqueue", lambda *a, **kw: pytest.fail("enqueue"))
            result = _run_review_merge(db, "review", *options)
            output = result.output
            assert result.exit_code == int(bool(refusal)), output
        else:
            result = CliRunner().invoke(cli.crew, [
                "run", "Build", "--db", str(db), "--auto-merge", "--repo", REPO, *options])
            output = result.output
            assert result.exit_code == 0, output
    if refusal:
        assert refusal in output
    assert calls == ([] if refusal else ["status", "merge"]), output
