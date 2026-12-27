"""The server's test-result merge path must use the ADR-004 gate (#615)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.conformance_gate import _conformance_gate_allows_merge
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


CHECKER = Path("/home/truhojun/alfred/tools/contract_registry.py")
REGISTRY = Path("/home/truhojun/alfred/governance/capability_registry.json")
DIFF = ("diff --git a/src/agent_crew/x.py b/src/agent_crew/x.py\n"
        "+++ b/src/agent_crew/x.py\n+new code\n")


@pytest.fixture
def checker(tmp_path, monkeypatch):
    if not CHECKER.exists() or not REGISTRY.exists():
        pytest.skip("Alfred checker or registry unavailable")
    registry = tmp_path / "registry.json"
    shutil.copyfile(REGISTRY, registry)
    wrapper = tmp_path / "checker.sh"
    wrapper.write_text(f'#!/bin/sh\nexec python3 "{CHECKER}" "$@" --registry "{registry}"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", str(wrapper))
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", str(registry))
    return wrapper


def _submit_test(tmp_path, monkeypatch, *, title, gate_enabled=True,
                 change_type="create", gate_failure="", status_details=None,
                 ci_state=None, test_record=None, notices=None,
                 independent_review=None, merge_ok=True, pr_status="open"):
    if not gate_enabled:
        monkeypatch.delenv("AGENT_CREW_CONFORMANCE_GATE_CMD", raising=False)
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.enqueue(TaskRequest(
        task_id="impl-615", task_type="implement", branch="fix/615",
        description=title, context={"issue": 615, "change_type": change_type}))
    queue.submit_result("impl-615", TaskResult("impl-615", "completed", "done"))
    queue.enqueue(TaskRequest(
        task_id="review-615", task_type="review", branch="fix/615",
        description="review", context={"prev_task_id": "impl-615",
                                       "pr_number": 615, "repo": "owner/repo",
                                       "reviewed_sha": "a" * 40}))
    queue.submit_result("review-615", TaskResult(
        "review-615", "completed", "approved", verdict="approve", pr_number=615))
    queue.enqueue(TaskRequest(
        task_id="test-615", task_type="test", branch="fix/615",
        description="test", context={"prev_task_id": "review-615",
                                     "pr_number": 615, "repo": "owner/repo",
                                     "reviewed_sha": "a" * 40}))
    calls = []
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: pr_status)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "a" * 40)
    review_result = (("a" * 40, "claude", "review-615", "ok")
                     if independent_review is None else independent_review)
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: review_result)
    def publish_status(*args, **kwargs):
        calls.append("status")
        if status_details is not None:
            status_details.append(args)
        return True

    monkeypatch.setattr(github, "publish_independent_review_status", publish_status)
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    # Pre-receipt merge gate: a destination outside the receipt path (#1100).
    monkeypatch.setattr(github, "receipt_destination",
                        lambda *a: {"reason": "destination_not_strict"})
    monkeypatch.setattr(github, "head_checks_state",
                        lambda *a, **k: ci_state.pop(0) if ci_state else ("none", ""))
    monkeypatch.setattr(github, "merge_pr",
                        lambda *a, **k: (calls.append("merge"), merge_ok)[1])
    monkeypatch.setattr(github, "post_pr_comment",
                        lambda *a, **k: calls.append("comment") or True)
    real_run = subprocess.run

    def run(args, **kwargs):
        if gate_failure and args and args[0] == "gate-command":
            if gate_failure == "timeout":
                raise subprocess.TimeoutExpired(args, 30)
            if gate_failure == "missing_receipt":
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 2, "", "checker error")
        if args[:3] == ["gh", "pr", "diff"]:
            return subprocess.CompletedProcess(args, 0, DIFF, "")
        if args[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(args, 1, "", "unavailable")
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    notify_fn = (lambda message: notices.append(message) or True) if notices is not None else None
    app = create_app(db, pane_map={}, project="agent_crew",
                     push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True,
                     coordinator_notify_fn=notify_fn)
    test_record = ({"outcome": "PASSED", "head_sha": "a" * 40}
                   if test_record is None else test_record)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-615")
        response = client.post("/tasks/test-615/result", json={
            "task_id": "test-615", "status": "completed", "summary": "tests passed",
            "pr_number": 615, "error_info": {"script_test": test_record}})
    assert response.status_code == 200, response.text
    return queue, calls


def test_server_block_prevents_status_and_merge(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(
        tmp_path, monkeypatch,
        title="quota-core context economics analytics tokens_per_outcome")
    assert "status" not in calls and "merge" not in calls
    assert queue.get_task_status("impl-615") == "needs_human"
    record = queue.get_task_context("impl-615")["conformance_gate"]
    assert record["verdict"] == "BLOCK" and record["exit_code"] == 10
    assert queue.external_op_get("merge:pr:615")["state"] == "failed"


def test_server_review_comments_and_merges(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify")
    assert calls == ["comment", "status", "merge"]
    record = queue.get_task_context("impl-615")["conformance_gate"]
    assert record["verdict"] == "REVIEW"
    assert Path(record["receipt_path"]).parent == tmp_path / "conformance_receipts"
    assert json.loads(Path(record["receipt_path"]).read_text())["verdict"] == "REVIEW"


@pytest.mark.parametrize("record", [{},
                                    {"outcome": "INCOMPLETE", "head_sha": "a" * 40},
                                    {"outcome": "PASSED", "head_sha": "b" * 40}])
def test_server_rejects_unjudged_or_wrong_head_test(
        tmp_path, monkeypatch, checker, record):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", test_record=record)
    assert "merge" not in calls and "status" not in calls
    assert "structured test PASS" in queue.external_op_get("merge:pr:615")["last_error"]


def test_server_gate_unset_refuses_merge(tmp_path, monkeypatch):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                gate_enabled=False)
    assert calls == []
    assert queue.get_task_status("impl-615") == "needs_human"
    assert queue.external_op_get("merge:pr:615")["state"] == "failed"
    assert "conformance gate not configured" in queue.external_op_get("merge:pr:615")["last_error"]


@pytest.mark.parametrize("failure", ["error", "timeout", "missing_receipt"])
def test_server_gate_failure_refuses_merge(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "gate-command")
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                gate_failure=failure)
    assert calls == []
    assert queue.get_task_status("impl-615") == "needs_human"
    assert queue.external_op_get("merge:pr:615")["state"] == "failed"


def test_same_head_retry_reuses_receipt_and_comment(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify")
    receipt = queue.get_task_context("impl-615")["conformance_gate"]
    assert receipt["head_sha"] == "a" * 40
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: pytest.fail("checker reran for the same head"))

    assert _conformance_gate_allows_merge(
        queue, "impl-615", project="agent_crew", pr_number=615,
        title="add widget", task_desc="add widget", issue=615,
        receipt_dir=str(tmp_path / "conformance_receipts"), repo="owner/repo")
    assert calls == ["comment", "status", "merge"]


@pytest.mark.parametrize("setting", ["0", "false", "no", "off"])
def test_server_auto_merge_opt_out_publishes_status_but_skips_merge(
        tmp_path, monkeypatch, checker, setting):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", setting)
    published = []
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", status_details=published)
    assert calls == ["comment", "status"]
    assert published == [("owner/repo", "a" * 40, "review-615", "claude")]
    op = queue.external_op_get("merge:pr:615")
    assert op["state"] == "skipped" and op["attempt"] == 0


def test_server_auto_merge_unset_still_merges(tmp_path, monkeypatch, checker):
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify")
    assert calls == ["comment", "status", "merge"]
    assert queue.external_op_get("merge:pr:615")["state"] == "done"


def _post_followup_test(tmp_path, queue, task_id, review_id):
    head = queue.get_task_context(review_id)["reviewed_sha"]
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="test", branch="fix/615", description="test",
        context={"prev_task_id": review_id, "pr_number": 615,
                 "repo": "owner/repo", "reviewed_sha": head,
                 "allow_duplicate_review": True}))
    app = create_app(str(tmp_path / "tasks.db"), pane_map={}, project="agent_crew",
                     push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, task_id)
        response = client.post(f"/tasks/{task_id}/result", json={
            "task_id": task_id, "status": "completed", "summary": "tests passed",
            "pr_number": 615, "error_info": {"script_test": {
                "outcome": "PASSED", "head_sha": head}}})
    assert response.status_code == 200, response.text


def test_red_ci_refuses_merge_and_records_error(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", ci_state=[("red", "unit")])
    op = queue.external_op_get("merge:pr:615")
    assert "merge" not in calls
    assert op["state"] == "failed" and "CI red: unit" in op["last_error"]
    _post_followup_test(tmp_path, queue, "test-615-red-again", "review-615")
    assert "merge" not in calls


def test_ci_infra_unavailable_refuses_merge(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(
        tmp_path, monkeypatch, title="add widget", change_type="modify",
        ci_state=[("infra_unavailable", "enforce: https://example.test/run")],
    )
    assert "merge" not in calls
    op = queue.external_op_get("merge:pr:615")
    assert op["state"] == "failed"
    assert "CI infra_unavailable" in op["last_error"]


def test_pending_ci_then_green_merges_on_later_result(tmp_path, monkeypatch, checker):
    states = [("pending", "unit"), ("green", "")]
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", ci_state=states)
    assert "merge" not in calls
    assert "CI pending since=" in queue.external_op_get("merge:pr:615")["last_error"]
    assert [op["pr_number"] for op in queue.pending_ci_merge_ops()] == [615]
    _post_followup_test(tmp_path, queue, "test-615-green", "review-615")
    assert calls[-1] == "merge"
    assert queue.pending_ci_merge_ops() == []


def test_no_ci_checks_allows_merge(tmp_path, monkeypatch, checker):
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", ci_state=[("none", "")])
    assert calls[-1] == "merge"
    assert queue.external_op_get("merge:pr:615")["state"] == "done"


def test_new_head_after_red_ci_is_rechecked(tmp_path, monkeypatch, checker):
    states = [("red", "unit"), ("green", "")]
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", ci_state=states)
    assert "merge" not in calls
    queue.enqueue(TaskRequest(
        task_id="review-615-new", task_type="review", branch="fix/615",
        description="review new head", context={"prev_task_id": "impl-615",
            "pr_number": 615, "repo": "owner/repo", "reviewed_sha": "b" * 40,
            "allow_duplicate_review": True}))
    queue.submit_result("review-615-new", TaskResult(
        "review-615-new", "completed", "approved", verdict="approve", pr_number=615))
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: ("b" * 40, "claude", "review-615-new", "ok"))
    _post_followup_test(tmp_path, queue, "test-615-new", "review-615-new")
    assert calls[-1] == "merge"
    assert queue.external_op_get("merge:pr:615")["state"] == "done"


def test_opt_out_publishes_each_approved_head(tmp_path, monkeypatch, checker):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    published = []
    queue, calls = _submit_test(tmp_path, monkeypatch, title="add widget",
                                change_type="modify", status_details=published)
    assert queue.external_op_get("merge:pr:615")["state"] == "skipped"

    queue.enqueue(TaskRequest(
        task_id="review-615-r1", task_type="review", branch="fix/615",
        description="review new head", context={"prev_task_id": "impl-615",
            "pr_number": 615, "repo": "owner/repo", "reviewed_sha": "b" * 40,
            "allow_duplicate_review": True}))
    queue.submit_result("review-615-r1", TaskResult(
        "review-615-r1", "completed", "approved new head",
        verdict="approve", pr_number=615))
    queue.enqueue(TaskRequest(
        task_id="test-615-r1", task_type="test", branch="fix/615",
        description="test new head", context={"prev_task_id": "review-615-r1",
            "pr_number": 615, "repo": "owner/repo", "reviewed_sha": "b" * 40,
            "allow_duplicate_review": True}))
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **k: ("b" * 40, "claude", "review-615-r1", "ok"))
    app = create_app(str(tmp_path / "tasks.db"), pane_map={}, project="agent_crew",
                     push_fn=lambda *a, **k: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-615-r1")
        response = client.post("/tasks/test-615-r1/result", json={
            "task_id": "test-615-r1", "status": "completed",
            "summary": "tests passed", "pr_number": 615,
            "error_info": {"script_test": {"outcome": "PASSED", "head_sha": "b" * 40}}})
    assert response.status_code == 200, response.text
    assert published == [
        ("owner/repo", "a" * 40, "review-615", "claude"),
        ("owner/repo", "b" * 40, "review-615-r1", "claude")]
    assert calls == ["comment", "status", "comment", "status"]
    assert queue.external_op_get("merge:pr:615")["state"] == "skipped"

    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    queue.enqueue(TaskRequest(
        task_id="test-615-r1-retry", task_type="test", branch="fix/615",
        description="test new head again", context={"prev_task_id": "review-615-r1",
            "pr_number": 615, "repo": "owner/repo", "reviewed_sha": "b" * 40,
            "allow_duplicate_review": True}))
    with TestClient(app) as client:
        record_dispatch_provenance(queue, "test-615-r1-retry")
        response = client.post("/tasks/test-615-r1-retry/result", json={
            "task_id": "test-615-r1-retry", "status": "completed",
            "summary": "tests passed", "pr_number": 615,
            "error_info": {"script_test": {"outcome": "PASSED", "head_sha": "b" * 40}}})
    assert response.status_code == 200, response.text
    assert calls[-2:] == ["status", "merge"]
    assert queue.external_op_get("merge:pr:615")["state"] == "done"


@pytest.mark.parametrize("exit_case", [
    "conformance_gate_refused",
    "independent_review_refused",
    "ci_red",
    "gh_merge_failed",
])
def test_merge_failure_exits_wake_coordinator(tmp_path, monkeypatch, exit_case):
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    notices = []
    kwargs = {"title": "add widget", "change_type": "modify", "notices": notices}
    if exit_case == "conformance_gate_refused":
        kwargs["gate_enabled"] = False
    else:
        monkeypatch.setattr(
            "agent_crew.conformance_gate._conformance_gate_allows_merge",
            lambda *a, **k: True,
        )
        if exit_case == "independent_review_refused":
            kwargs["independent_review"] = (None, None, None, "independent review missing")
        elif exit_case == "ci_red":
            kwargs["ci_state"] = [("red", "unit")]
        elif exit_case == "gh_merge_failed":
            kwargs["merge_ok"] = False
    queue, _ = _submit_test(tmp_path, monkeypatch, **kwargs)
    assert queue.external_op_get("merge:pr:615")["state"] == "failed"
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]
    assert "status=completed" in notices[0]
    assert "wake=coordinator why=merge_failed" in notices[0]


def test_merge_succeeded_stays_wake_none(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_AUTO_MERGE", raising=False)
    # #1441 suppresses merged lineage ends by default. Check the tag on delivery.
    monkeypatch.setenv("AGENT_CREW_NOTICE_ACTIONABLE_ONLY", "0")
    monkeypatch.setattr(
        "agent_crew.conformance_gate._conformance_gate_allows_merge",
        lambda *a, **k: True,
    )
    notices = []
    queue, calls = _submit_test(
        tmp_path, monkeypatch, title="add widget", change_type="modify",
        notices=notices,
    )
    assert calls == ["status", "merge"]
    assert queue.external_op_get("merge:pr:615")["state"] == "done"
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]
    assert "wake=none why=terminal_completed" in notices[0]


def test_merge_opt_out_stays_wake_none(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    monkeypatch.setattr(
        "agent_crew.conformance_gate._conformance_gate_allows_merge",
        lambda *a, **k: True,
    )
    notices = []
    queue, calls = _submit_test(
        tmp_path, monkeypatch, title="add widget", change_type="modify",
        notices=notices,
    )
    assert calls == ["status"]
    assert queue.external_op_get("merge:pr:615")["state"] == "skipped"
    assert len(notices) == 1
    assert "kind=lineage_end" in notices[0]
    assert "wake=none why=terminal_completed" in notices[0]
