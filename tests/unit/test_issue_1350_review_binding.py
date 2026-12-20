"""#1350: a PR suite certifies only its own review, even on a shared head."""

import json
import re
import random
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, pipeline, script_tester
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import MERGE_TRANSITIONS, MergeClaim, StaleTestReviewError, TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance

HEAD = "a" * 40
PR = {"pr_number": 1350, "reviewed_sha": HEAD, "repo": "owner/repo", "risk_tier": 1}
HEADERS = {"X-Agent-Crew-Project": "project"}


def _review(queue, task_id, verdict="approve"):
    queue.enqueue(TaskRequest(task_id, "review", "review", branch="fix/1350", project="project",
                              context={**PR, "prev_task_id": "impl", "allow_duplicate_review": True}))
    queue.submit_result(task_id, TaskResult(task_id, "completed", verdict,
                                            verdict=verdict, pr_number=1350))
    queue.record_attribution(task_id, agent="chatgpt", task_type="review")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    queue.enqueue(TaskRequest("impl", "implement", "work", branch="fix/1350", project="project"))
    queue.submit_result("impl", TaskResult("impl", "completed", "done"))
    queue.record_attribution("impl", agent="codex", task_type="implement")
    _review(queue, "first")
    _review(queue, "latest")
    return queue


def _client(queue, notices):
    return TestClient(create_app(
        queue.db_path, project="project", pane_map={}, watchdog_disabled=True,
        anomaly_disabled=True, coordinator_notify_fn=lambda msg: notices.append(msg) or True))


def _suite(prev, task_id="suite", **extra):
    return TaskRequest(task_id, "test", "test", branch="fix/1350", project="project",
                       context={**PR, "prev_task_id": prev, **extra})


@pytest.mark.parametrize("override", [False, True])
def test_stale_review_refused_before_reserving_head(queue, override):
    with _client(queue, []) as client:
        response = client.post("/tasks", headers=HEADERS,
                               json=vars(_suite("first", allow_duplicate_review=override)))
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["error"] == "TEST_PREV_NOT_LATEST_REVIEW"
        assert detail["latest_review_task_id"] == "latest"
        assert queue.get_task("suite") is None
        assert client.post("/tasks", headers=HEADERS, json=vars(_suite("latest"))).status_code == 201


def test_review_completed_between_precheck_and_insert(queue, monkeypatch):
    precheck = queue._admission_precheck

    def race(conn, task, *args, **kwargs):
        snapshot = precheck(conn, task, *args, **kwargs)
        if task.task_type == "test":
            _review(queue, "newer")
        return snapshot

    monkeypatch.setattr(queue, "_admission_precheck", race)
    monkeypatch.setattr("agent_crew.queue._ADMISSION_SNAPSHOT_ATTEMPTS", 1)
    with pytest.raises(StaleTestReviewError, match="newer"):
        queue.enqueue(_suite("latest"))
    assert queue.get_task("suite") is None


def test_stale_cascade_records_typed_refusal(queue):
    notices = []
    assert pipeline.auto_enqueue_test(
        queue, "first", pr_state_fn=lambda pr: "open",
        coordinator_notify_fn=lambda message: notices.append(message) or True) is None
    assert queue.get_task_context("first")["lineage_terminal_reason"] == (
        "successor_refused: TEST_PREV_NOT_LATEST_REVIEW")
    assert len(notices) == 1 and "latest" in notices[0]


@pytest.mark.parametrize("prev,pr", [("first", None), ("impl", 1350)])
def test_unbound_test_is_unaffected(queue, prev, pr):
    assert queue.enqueue(_suite(prev, pr_number=pr)) == "suite"


@pytest.fixture
def merge_calls(monkeypatch):
    monkeypatch.setenv(script_tester.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **k: True)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: HEAD)
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("green", ""))
    monkeypatch.setattr(github, "independent_review_succeeded", lambda *a, **k: True)
    calls = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a, **k: calls.append(a[2]) or True)
    monkeypatch.setattr(github, "merge_pr", lambda *a, **k: calls.append("merge") or True)
    return calls


def _pass(client, queue, task_id="suite", record=None):
    record_dispatch_provenance(queue, task_id)
    response = client.post(f"/tasks/{task_id}/result", headers=HEADERS, json={
        "task_id": task_id, "status": "completed", "summary": "PASS", "pr_number": 1350,
        "error_info": {"script_test": record or {"outcome": "PASSED", "head_sha": HEAD}}})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("superseded", [False, True])
def test_pass_respects_original_review_binding(queue, merge_calls, superseded):
    calls, notices = merge_calls, []
    queue.enqueue(_suite("latest"))
    if superseded:
        _review(queue, "newer")
    with _client(queue, notices) as client:
        _pass(client, queue)
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert queue.get_task("suite").status == "completed"
    assert queue.outbox_get("suite")["state"] == "applied"
    gate = queue.get_task_context("impl").get("merge_test_gate")
    if not superseded:
        assert calls == ["latest", "merge"]
        assert gate is None
        return
    assert calls == []
    assert gate and "latest completed review is newer" in gate["error"]
    assert gate["stage"] == "independent_review_for_head"
    assert gate["review_task_id"] == "latest"
    assert gate["test_task_id"] == "suite" and gate["replay_owed"] is False
    assert queue.get_task("impl").status == "needs_human"
    assert len(notices) == 1 and "newer" in notices[0]
    assert "kind=merge_review_refused" in notices[0]
    assert queue.external_op_get("merge:pr:1350")["attempt"] == 1


def test_pending_review_without_completed_review_is_refused(queue):
    queue.enqueue(TaskRequest("pending", "review", "review", project="project",
                              context={**PR, "pr_number": 1351}))
    with _client(queue, []) as client:
        response = client.post("/tasks", headers=HEADERS,
                               json=vars(_suite("pending", pr_number=1351)))
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["error"] == "TEST_PREV_NOT_LATEST_REVIEW"
    assert detail["latest_review_task_id"] is None
    assert "no completed review" in detail["reason"]
    assert queue.get_task("suite") is None


def test_two_refusals_keep_both_passes_and_notices(queue, merge_calls):
    notices = []
    with _client(queue, notices) as client:
        for test, review, replacement in (("suite", "latest", "r3"), ("again", "r3", "r4")):
            queue.enqueue(_suite(review, test, allow_duplicate_review=True))
            _review(queue, replacement)
            _pass(client, queue, test)
            for _ in range(2):
                assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == []
    assert len(notices) == 2
    for target, test, review, replacement, notice in (
            ("impl", "suite", "latest", "r3", notices[0]),
            ("again", "again", "r3", "r4", notices[1])):
        gate = queue.get_task_context(target)["merge_test_gate"]
        assert (gate["test_task_id"], gate["review_task_id"]) == (test, review)
        assert gate["error"] == f"latest completed review is {replacement}"
        assert f"task={target} kind=merge_review_refused" in notice
        assert gate["error"] in notice
        assert f"test_task_id={test} review_task_id={review}" in notice
        assert queue.get_task(test).status == "completed"


BASE = "b" * 40
MOVED = "c" * 40


@pytest.fixture
def receipt(merge_calls, monkeypatch):
    monkeypatch.delenv(script_tester.RECEIPT_ROLLBACK_ENV)
    inputs = {"head_sha": HEAD, "base_sha": BASE, "tree_hash": "tree",
              "suite_command": "pytest", "env_fingerprint": "env"}
    payload = {**inputs, "version": 1, "outcome": "PASSED",
               "counts": {"passed": 1, "failed": 0, "new_failures": 0}}
    record = {"head_sha": HEAD, "outcome": "PASSED",
              "receipt": {**payload, "digest": script_tester._receipt_digest(payload)}}
    assert not script_tester.validate_receipt(record, inputs)
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(script_tester, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], HEAD))
    monkeypatch.setattr(script_tester, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "receipt_destination", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr(github, "defer_receipt_publication",
                        lambda *a: {"invalidation_published": True})
    return record, inputs


def test_base_moved_before_validation(queue, merge_calls, receipt):
    record, inputs = receipt
    inputs["base_sha"] = MOVED
    notices = []
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        _pass(client, queue, record=record)
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == []
    ctx = queue.get_task_context("impl")
    assert ctx["receipt_status_invalidation"]["invalidation_published"]
    gate = ctx["merge_test_gate"]
    assert BASE in gate["error"] and MOVED in gate["error"]
    assert (gate["tested_base_sha"], gate["current_base_sha"]) == (BASE, MOVED)
    assert (gate["test_task_id"], gate["review_task_id"], gate["head_sha"]) == (
        "suite", "latest", HEAD)
    assert len(notices) == 1 and BASE in notices[0] and MOVED in notices[0]


@pytest.mark.parametrize("change", ["request_changes", "approve", "base_changed"])
def test_ci_recheck_keeps_original_pass(queue, merge_calls, receipt, monkeypatch, change):
    record, inputs = receipt
    notices, checked = [], threading.Event()
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **k: None)
    monkeypatch.setattr(TaskQueue, "dequeue", lambda *a, **k: None)
    monkeypatch.setattr(TaskQueue, "dequeue_discuss_for_agent", lambda *a, **k: None)
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
    scan = TaskQueue.pending_ci_merge_ops

    def observe(self):
        ops = scan(self)
        op = self.external_op_get("merge:pr:1350")
        if op and op["state"] == "failed":
            checked.set()
        return ops

    monkeypatch.setattr(TaskQueue, "pending_ci_merge_ops", observe)
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        _pass(client, queue, record=record)
        op, = queue.pending_ci_merge_ops()
        assert queue.outbox_get("suite")["state"] == "applied"
        assert notices == []
        if change == "base_changed":
            # A second, valid receipt for today's base cannot authorize the
            # first PASS. No other launch or publication occurs on replay.
            original = queue.outbox_get("suite")
            pending = queue.pending_ci_merge_ops()
            data = {"task_id": "suite", "status": "completed", "summary": "PASS",
                    "pr_number": 1350, "error_info": {"script_test": record}}
            replay = client.post("/tasks/suite/result", headers=HEADERS, json=data)
            assert replay.status_code == 200 and replay.json()["duplicate"]
            inputs["base_sha"] = MOVED
            payload = {**record["receipt"], "base_sha": MOVED}
            del payload["digest"]
            record["receipt"] = {**payload, "digest": script_tester._receipt_digest(payload)}
            assert not script_tester.validate_receipt(record, inputs)
            conflict = client.post("/tasks/suite/result", headers=HEADERS, json=data)
            assert conflict.status_code == 409 and "PASS_BINDING_CONFLICT" in conflict.text
            assert queue.get_result("suite").error_info["script_test"]["receipt"]["base_sha"] == BASE
            assert queue.outbox_get("suite") == original
            assert queue.pending_ci_merge_ops() == pending
            assert queue.get_test_pass("suite")["tested_base_sha"] == BASE
        else:
            _review(queue, "newer", change)
        due = re.sub(r"checked=[0-9.]+", "checked=0", op["last_error"])
        queue.external_op_mark(op["op_key"], "reserved", last_error=due, ci_op=op)
        op["last_error"] = due
        assert checked.wait(10)
        assert queue.pending_ci_merge_ops() == []
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert merge_calls == ["latest"]
    # A duplicate recheck cannot consume the same pending receipt twice.
    assert queue.finish_test_merge(
        "suite", "", outcome="refused", cap=3, claim=MergeClaim.scan(op), implement_id="impl",
        failure={"stage": "recheck", "error": "duplicate"}) == (False, None)
    gate = queue.get_task_context("impl")["merge_test_gate"]
    assert len(notices) == 1
    if change == "base_changed":
        assert gate["current_base_sha"] == MOVED
        assert BASE in gate["error"] and MOVED in gate["error"]
        assert "kind=merge_test_pass_missing" in notices[0]
    else:
        assert gate["error"] == "latest completed review is newer"
        assert "kind=merge_review_refused" in notices[0]
    assert (gate["test_task_id"], gate["review_task_id"], gate["head_sha"],
            gate["tested_base_sha"]) == ("suite", "latest", HEAD, BASE)
    assert queue.outbox_get("suite")["state"] == "applied"
    assert queue.external_op_get("merge:pr:1350")["attempt"] == 1


def test_overlapping_ci_wait_supersedes_only_first_pass(queue, merge_calls, receipt, monkeypatch):
    record, _ = receipt
    notices = []
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
    with _client(queue, notices) as client:
        queue.enqueue(_suite("latest"))
        _pass(client, queue, record=record)
        first, = queue.pending_ci_merge_ops()
        _review(queue, "newer")
        queue.enqueue(_suite("newer", "second", allow_duplicate_review=True))
        _pass(client, queue, "second", record=record)
        second, = queue.pending_ci_merge_ops()
        assert len(notices) == 1 and "test_task_id=suite" in notices[0]
        assert "PASS_SUPERSEDED" in notices[0] and "second" in notices[0]
        gate = queue.get_task_context("suite")["merge_test_gate"]
        assert gate["reason"] == "PASS_SUPERSEDED"
        assert (gate["test_task_id"], gate["review_task_id"]) == ("suite", "latest")
        assert first["pass_id"] != second["pass_id"] == queue.get_test_pass("second")["pass_id"]
        assert queue.finish_test_merge(
            "suite", "", outcome="refused", cap=3, claim=MergeClaim.scan(first), implement_id="impl",
            failure={"stage": "recheck", "error": "late"}) == (False, None)
        queue.external_op_mark(first["op_key"], "done", ci_op=first)
        assert queue.pending_ci_merge_ops() == [second]
        assert queue.external_op_get(first["op_key"])["state"] == "reserved"
        assert client.post("/admin/replay-suppressed").status_code == 200
    assert len(notices) == 1 and merge_calls == ["latest", "newer"]


@pytest.mark.parametrize("strict,behind", [(True, True), (True, False), (False, True)])
def test_strict_base_checked_before_suite(monkeypatch, tmp_path, strict, behind):
    import subprocess
    calls = []
    monkeypatch.setattr(script_tester, "resolve_refs", lambda *a, **kw: (BASE, HEAD))
    monkeypatch.setattr(script_tester, "_git", lambda *a, **kw:
                        subprocess.CompletedProcess(a, int(behind)))
    monkeypatch.setattr(github, "receipt_destination", lambda *a: {
        "destination_strict": strict, "destination_branch": "main",
        "reason": "" if strict else "destination_not_strict"})
    monkeypatch.setattr(script_tester, "head_has_workflows", lambda *a: False)
    monkeypatch.setattr(script_tester, "run_script_test", lambda *a, **kw:
                        calls.append(kw) or {"outcome": "PASSED"})
    result = script_tester.execute_test_task(_suite("latest", base_branch="main"),
                                             repo=str(tmp_path), state={}, cache_dir=str(tmp_path))
    if strict and behind:
        assert not calls and result.status == "needs_human"
        assert result.error_info["reason"] == "PR_BEHIND_STRICT_BASE"
        assert BASE in result.summary and HEAD in result.summary
    else:
        assert len(calls) == 1 and result.status == "completed"


def test_pass_binding_commits_with_result_and_outbox(queue, receipt):
    record, inputs = receipt
    queue.enqueue(_suite("latest"))
    record_dispatch_provenance(queue, "suite")
    result = TaskResult("suite", "completed", "PASS", pr_number=1350,
                        error_info={"script_test": record})

    def abort(conn, *args):
        assert conn.execute("SELECT count(*) FROM test_pass_binding").fetchone()[0] == 1
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        queue.submit_result("suite", result, merge_owner="owner", before_commit=abort)
    assert queue.get_test_pass("suite") is queue.get_result("suite") is queue.outbox_get("suite") is None
    queue.submit_result("suite", result, merge_owner="owner")
    binding = queue.get_test_pass("suite")
    assert binding["dispatch_attempt"] == queue.get_dispatch_attempt("suite")[0]
    assert binding["tested_base_sha"] == inputs["base_sha"]
    assert queue.get_task_context("suite")["suppressed_merge"]["pass_id"] == binding["pass_id"]
    with sqlite3.connect(queue.db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="immutable PASS"):
            conn.execute("UPDATE test_pass_binding SET tested_base_sha=?", (MOVED,))


def test_mutated_task_projection_does_not_authorize_another_base(queue, receipt):
    from agent_crew.conformance_gate import test_pass_for_head

    record, inputs = receipt
    queue.enqueue(_suite("latest"))
    queue.submit_result("suite", TaskResult("suite", "completed", "PASS", pr_number=1350,
                                            error_info={"script_test": record}))
    inputs["base_sha"] = MOVED
    payload = {**record["receipt"], "base_sha": MOVED}
    del payload["digest"]
    record["receipt"] = {**payload, "digest": script_tester._receipt_digest(payload)}
    assert not script_tester.validate_receipt(record, inputs)
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET error_info=? WHERE task_id='suite'",
                     (json.dumps({"script_test": record}),))
    refusal = {}
    assert not test_pass_for_head(queue, "latest", 1350, HEAD, expected=inputs, refusal=refusal)
    assert refusal == {"reason": "base_changed", "tested_base_sha": BASE, "current_base_sha": MOVED}


def test_strict_base_moves_during_host_wait(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setattr(github, "receipt_destination", lambda *a: {
        "reason": "", "destination_strict": True, "destination_branch": "main"})
    monkeypatch.setattr(script_tester, "resolve_refs", lambda *a, **kw: (BASE, HEAD))
    monkeypatch.setattr(script_tester, "_git", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout="tree"))
    monkeypatch.setattr(script_tester, "Checkout", lambda *a: nullcontext(str(tmp_path)))
    monkeypatch.setattr(github, "receipt_boundary", lambda *a: {
        "reason": "base_changed", "current_base_sha": MOVED})
    result = script_tester.execute_test_task(
        _suite("latest"), repo=str(tmp_path), state={"test_command": "make test"},
        cache_dir=str(tmp_path), runner=lambda *a, **kw: pytest.fail("stale suite launched"))
    assert result.error_info["reason"] == "PR_BEHIND_STRICT_BASE"
    assert HEAD in result.summary and MOVED in result.summary


@pytest.mark.parametrize("checks,state", [("pending", "reserved"), ("green", "done"), ("red", "failed")])
def test_late_checks_cannot_replace_newer_pass(queue, merge_calls, monkeypatch, checks, state):
    notices, snapshots = [], []
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        def late(*args):
            _review(queue, "newer")
            queue.enqueue(_suite("newer", "second", allow_duplicate_review=True))
            monkeypatch.setattr(github, "head_checks_state", lambda *a: (checks, "second"))
            _pass(client, queue, "second")
            snapshots.append((queue.external_op_get("merge:pr:1350"), queue.pending_ci_merge_ops()))
            return "pending", "first"

        monkeypatch.setattr(github, "head_checks_state", late)
        _pass(client, queue)
        (op, waits), = snapshots
        assert op["state"] == state
        assert queue.external_op_get("merge:pr:1350") == op
        assert queue.pending_ci_merge_ops() == waits
        gate = queue.get_task_context("suite")["merge_test_gate"]
        assert gate["reason"] == "PASS_SUPERSEDED"
        assert gate["pass_id"] == queue.get_test_pass("suite")["pass_id"]
        assert gate["superseded_by"] == op["owner_pass_id"] == queue.get_test_pass("second")["pass_id"]
        assert queue.outbox_get("suite")["state"] == "applied"
        assert queue.outbox_reopen("suite")
        for _ in range(2):
            assert client.post("/admin/replay-suppressed").status_code == 200
        assert queue.outbox_get("suite")["state"] == "applied"
        assert queue.external_op_get("merge:pr:1350") == op
        assert queue.pending_ci_merge_ops() == waits
    assert len([n for n in notices if "PASS_SUPERSEDED" in n]) == 1
    assert len([n for n in notices if "task=suite " in n]) == 1
    assert merge_calls == ["latest", "newer"] + (["merge"] if checks == "green" else [])


@pytest.mark.parametrize("recovery", ["green", "refused", "pending", "timeout"])
def test_crash_after_wait_before_outbox_settlement(queue, receipt, merge_calls, monkeypatch, recovery):
    record, inputs = receipt
    notices = []
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        def crash(*args, **kwargs):
            raise RuntimeError("simulated crash after registration")

        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "finish_test_merge", crash)
            patch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
            _pass(client, queue, record=record)
        assert queue.outbox_get("suite")["state"] == "replaying"
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute("UPDATE cascade_outbox SET lease_expires_at=0 WHERE parent_task_id='suite'")
            pid, detail = conn.execute("SELECT pass_id,last_error FROM test_pass_ci WHERE state='pending'").fetchone()
            since = re.search(r"since=([0-9.]+)", detail)[1]
            if recovery == "timeout":
                overdue = detail.replace(f"since={since}", "since=1")
                conn.execute("UPDATE test_pass_ci SET last_error=?", (overdue,))
                conn.execute("UPDATE external_op SET last_error=? WHERE op_key='merge:pr:1350'", (overdue,))
        if recovery == "refused":
            inputs["base_sha"] = MOVED
        if recovery in ("pending", "timeout"):
            monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
        for _ in range(2):
            assert client.post("/admin/replay-suppressed").status_code == 200
        assert queue.outbox_get("suite")["state"] == "applied"
        op = queue.external_op_get("merge:pr:1350")
        assert op["state"] == {"green": "done", "refused": "failed",
                               "pending": "reserved", "timeout": "skipped"}[recovery]
        if recovery == "pending":
            wait, = queue.pending_ci_merge_ops()
            assert wait["pass_id"] == pid and f"since={since} " in wait["last_error"]
        else:
            assert queue.pending_ci_merge_ops() == []
            with sqlite3.connect(queue.db_path) as conn:
                assert conn.execute("SELECT pass_id,state FROM test_pass_ci").fetchall() == [(pid, "settled")]
        assert merge_calls == ["latest"] + (["merge"] if recovery == "green" else [])
        if recovery == "refused":
            assert len(notices) == 1 and MOVED in notices[0]
        else:
            assert len(notices) <= 1


@pytest.mark.usefixtures("admit_crew_run")
@pytest.mark.parametrize("change", ["base", "review", "server", "red", "superseded"])
def test_crew_run_records_one_pinned_refusal(queue, receipt, merge_calls, tmp_path, monkeypatch, change):
    from click.testing import CliRunner
    from agent_crew import cli

    record, inputs = receipt
    notices = []
    queue.enqueue(_suite("latest"))
    (tmp_path / "state.json").write_text("{}")
    monkeypatch.setattr(cli, "_conformance_gate_allows_merge", lambda *a, **k: True)
    monkeypatch.setattr("agent_crew.loop.enqueue_implement", lambda *a, **k: "impl")
    monkeypatch.setattr("agent_crew.loop.wait_for_pipeline_successor",
                        lambda q, stage, *a: "latest" if stage == "review" else "suite")
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr("agent_crew.server._deliver_coordinator_notice",
                        lambda msg: notices.append(msg) or True)
    with _client(queue, notices) as client:
        monkeypatch.setattr(cli, "_request_test_merge", lambda port, project, binding, *args:
                            client.post("/tasks/suite/merge", headers=HEADERS, json=binding).json())
        if change == "review":
            _review(queue, "newer")
        elif change in ("base", "server"):
            inputs["base_sha"] = MOVED
        if change in ("server", "red"):
            monkeypatch.setattr(github, "head_checks_state", lambda *a: ("red", "unit"))
            _pass(client, queue, record=record)
        else:
            queue.submit_result("suite", TaskResult("suite", "completed", "PASS", pr_number=1350,
                                                    error_info={"script_test": record}))
        if change == "superseded":
            # A newer server PASS takes ownership during the CLI request's last read.
            def overtake(*args):
                _review(queue, "newer")
                queue.enqueue(_suite("newer", "second", allow_duplicate_review=True))
                monkeypatch.setattr(github, "receipt_boundary", lambda *a: {"reason": ""})
                monkeypatch.setattr(github, "head_checks_state", lambda *a: ("red", "unit"))
                _pass(client, queue, "second", record=record)
                return {"reason": ""}
            monkeypatch.setattr(github, "receipt_boundary", overtake)
        for _ in range(2):
            result = CliRunner().invoke(cli.crew, [
                "run", "work", "--db", queue.db_path, "--auto-merge", "--repo", "owner/repo",
                "--issue", "1350", "--risk-tier", "1", "--timeout", "2"])
            assert result.exit_code == 0, (result.output, result.exception)
            gate = queue.test_pass_gate(queue.get_test_pass("suite"), "impl")
            assert gate["pass_id"] == queue.get_test_pass("suite")["pass_id"]
            assert (gate["test_task_id"], gate["review_task_id"], gate["head_sha"]) == ("suite", "latest", HEAD)
            assert gate["error"] in result.output
            if change == "superseded":
                assert "PASS_SUPERSEDED" in gate["error"]
            elif change == "red":
                assert "CI red: unit" in gate["error"]
            elif change == "review":
                assert "newer" in gate["error"]
            else:
                assert (gate["tested_base_sha"], gate["current_base_sha"]) == (BASE, MOVED)
                assert BASE in gate["error"] and MOVED in gate["error"]
    assert sum(gate["error"] in n for n in notices) == 1
    assert len(notices) == (2 if change == "superseded" else 1)
    assert merge_calls == {"red": ["latest"], "superseded": ["newer"]}.get(change, [])


def test_wait_and_final_mark_roll_back_together(queue, merge_calls, monkeypatch):
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
    queue.enqueue(_suite("latest"))
    with _client(queue, []) as client:
        _pass(client, queue)
    wait, = queue.pending_ci_merge_ops()
    key = wait["op_key"]
    before = queue.external_op_get(key)
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("CREATE TRIGGER fail_close BEFORE UPDATE OF state ON test_pass_ci "
                     "WHEN NEW.state='settled' BEGIN SELECT RAISE(ABORT, 'fail close'); END")
    with pytest.raises(sqlite3.IntegrityError, match="fail close"):
        queue.external_op_mark(key, "done", ci_op=wait)
    assert queue.external_op_get(key) == before
    assert queue.pending_ci_merge_ops() == [wait]
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("DROP TRIGGER fail_close")
    assert queue.external_op_mark(key, "done", ci_op=wait)
    assert not queue.external_op_mark(key, "reserved", pass_id=wait["pass_id"], last_error=wait["last_error"])
    assert not queue.external_op_mark(key, "failed", ci_op=wait)
    assert queue.external_op_get(key)["state"] == "done"
    assert not queue.pending_ci_merge_ops()


def _expire(queue):
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE cascade_outbox SET lease_expires_at=0 WHERE parent_task_id='suite'")


@pytest.mark.parametrize("checks,terminal", [("green", "done"), ("red", "failed")])
def test_reclaimed_same_pass_rejects_late_pending(queue, merge_calls, monkeypatch, checks, terminal):
    queue.enqueue(_suite("latest"))
    snapshots, notices = [], []
    with _client(queue, notices) as client:
        def late(*args):
            _expire(queue)
            monkeypatch.setattr(github, "head_checks_state", lambda *a: (checks, "reclaimed"))
            assert client.post("/admin/replay-suppressed").status_code == 200
            snapshots.append(queue.external_op_get("merge:pr:1350"))
            return "pending", "expired"

        monkeypatch.setattr(github, "head_checks_state", late)
        _pass(client, queue)
        op, = snapshots
        assert op["state"] == terminal
        assert queue.external_op_get("merge:pr:1350") == op
        assert not queue.pending_ci_merge_ops()
        assert queue.outbox_get("suite")["state"] == "applied"
        assert len(notices) == 1
        assert merge_calls.count("merge") == int(checks == "green")


@pytest.mark.parametrize("exhaust", [False, True])
def test_wait_recovery_unknown_retains_authority(queue, merge_calls, monkeypatch, exhaust):
    notices = []
    queue.enqueue(_suite("latest"))
    with _client(queue, notices) as client:
        def crash(*args, **kwargs):
            raise RuntimeError("simulated crash after registration")

        with monkeypatch.context() as patch:
            patch.setattr(TaskQueue, "finish_test_merge", crash)
            patch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
            _pass(client, queue)
        _expire(queue)
        before = queue.external_op_get("merge:pr:1350")
        since = re.search(r"since=[0-9.]+", before["last_error"])[0]
        monkeypatch.setattr(github, "pr_state", lambda *a, **kw: "unknown")
        assert client.post("/admin/replay-suppressed").status_code == 200
        assert queue.outbox_get("suite")["state"] == "pending"
        op = queue.external_op_get("merge:pr:1350")
        assert op["state"] == "reserved" and since in op["last_error"]
        with sqlite3.connect(queue.db_path) as conn:
            assert conn.execute("SELECT state,last_error FROM test_pass_ci").fetchall() == [
                ("pending", op["last_error"])]
        assert not notices
        if not exhaust:
            monkeypatch.setattr(github, "pr_state", lambda *a, **kw: "open")
        for _ in range(3):
            assert client.post("/admin/replay-suppressed").status_code == 200
        op = queue.external_op_get("merge:pr:1350")
        assert queue.outbox_get("suite")["state"] == "applied"
        assert not queue.pending_ci_merge_ops()
        assert len(notices) == 1
        if exhaust:
            assert op["state"] == "failed" and "pr_state_unknown" in op["last_error"]
            assert "pr_state_unknown" in notices[0]
            assert "pr_state_unknown" in queue.test_pass_gate(queue.get_test_pass("suite"), "impl")["error"]
            assert merge_calls == ["latest"]
        else:
            assert op["state"] == "done"
            assert merge_calls == ["latest", "merge"]


@pytest.mark.parametrize("seed", range(8))
def test_merge_transition_interleavings(queue, merge_calls, monkeypatch, seed):
    """Shuffle first-pass responses, replay, CI and CLI requests with a fixed seed."""
    rng = random.Random(seed)
    key = "merge:pr:1350"
    queue.enqueue(_suite("latest"))
    queue.submit_result("suite", TaskResult(
        "suite", "completed", "PASS", pr_number=1350,
        error_info={"script_test": {"outcome": "PASSED", "head_sha": HEAD}}), merge_owner="worker")
    binding = queue.get_test_pass("suite")
    pid = binding["pass_id"]
    first = MergeClaim("suite", pid, "worker", "worker")
    assert queue.external_op_reserve(key, 1350, claim=first)["admitted"]
    _expire(queue)
    # Deliberately reuse the owner string. The attempt ID must still fence A.
    lease = queue.outbox_claim("suite", "worker")
    second = MergeClaim("suite", pid, "worker", lease["attempt_id"])
    assert queue.external_op_reserve(key, 1350, claim=second)["admitted"]
    assert not queue.merge_current(key, first)
    assert queue.merge_current(key, second)
    notices, terminal = [], None
    checks = "green" if seed % 2 == 0 else "red"
    monkeypatch.setattr(github, "head_checks_state", lambda *a: (checks, "unit"))
    actions = ["first", "replay", "cli", "wait", "expire"] * 5
    rng.shuffle(actions)
    with _client(queue, notices) as client:
        for action in actions + ["expire", "replay", "first", "cli"]:
            if action == "first":
                assert not queue.external_op_mark(key, rng.choice(["done", "reserved", "failed"]),
                                                  claim=first, last_error="late")
            elif action == "expire":
                _expire(queue)
            elif action == "replay":
                assert client.post("/admin/replay-suppressed").status_code == 200
            elif action == "wait":
                queue.external_op_mark(key, "reserved", claim=second,
                                       last_error=f"head={HEAD} CI pending since=1 checked=1: old")
            else:
                response = client.post("/tasks/suite/merge", headers=HEADERS,
                                       json={"pass_id": pid, "pr_number": 1350})
                assert response.status_code == 200
                assert response.json()["state"] == queue.external_op_get(key)["state"]
            now = queue.external_op_get(key)
            if terminal:
                assert now == terminal
            if now["state"] in ("done", "failed"):
                assert MERGE_TRANSITIONS[now["state"]] == {}
                terminal = now
                assert not queue.pending_ci_merge_ops()
            assert len(notices) <= 1
    assert terminal["state"] == ("done" if checks == "green" else "failed")
    assert len(notices) == 1
    assert merge_calls.count("merge") == int(checks == "green")


def test_two_ci_workers_cannot_consume_one_scan(queue, merge_calls, monkeypatch):
    monkeypatch.setattr(github, "head_checks_state", lambda *a: ("pending", "unit"))
    queue.enqueue(_suite("latest"))
    with _client(queue, []) as client:
        _pass(client, queue)
    wait, = queue.pending_ci_merge_ops()
    key = wait["op_key"]
    old = MergeClaim.scan(wait)
    assert queue.external_op_reserve(key, 1350, claim=old)["admitted"]
    assert not queue.external_op_reserve(key, 1350, claim=old)["admitted"]
    assert not queue.external_op_mark(key, "done", claim=old)
    current, = queue.pending_ci_merge_ops()
    assert current["last_error"].split(" checked=")[0] == wait["last_error"].split(" checked=")[0]
    assert queue.merge_current(key, MergeClaim.scan(current))


def test_merge_sql_has_one_writer():
    import inspect
    from agent_crew import queue as module

    source = inspect.getsource(module)
    transition = inspect.getsource(TaskQueue._merge_transition)
    writes = re.compile(r"\b(?:insert(?: or \w+)? into|update|delete from|replace into) "
                        r"(?:external_op|test_pass_ci)\b", re.I)
    assert writes.search(transition)
    assert not writes.search(source.replace(transition, ""))
