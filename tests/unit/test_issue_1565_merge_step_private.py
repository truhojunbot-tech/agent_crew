"""#1565: GitHub plan evidence and a durable, delayed coordinator handoff."""
import json
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit import test_issue_959_replay_merge, test_issue_1100_suite_receipt
from tests.unit.test_issue_1100_publication_boundary import STRICT, _http_case

merge_case = test_issue_959_replay_merge.merge_case
run_case = test_issue_1100_suite_receipt.run_case

PLAN = "Upgrade to GitHub Pro or make this repository public to enable this feature."


@pytest.fixture(autouse=True)
def isolated_server(monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_NOTICE_WAKE_POLICY", "1")
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)


def _error(status, message):
    return SimpleNamespace(returncode=1, stdout=json.dumps(
        {"status": status, "message": message}), stderr="")


@pytest.mark.parametrize("status", ["403", 403], ids=["string", "integer"])
def test_a_plan_allows_merge(merge_case, run_case, monkeypatch, status):
    answer = _error(status, PLAN)
    queue, calls, _ = _http_case(merge_case, run_case, monkeypatch, lambda: answer)
    destination = queue.get_task_context("impl-959")["receipt_destination"]
    assert destination["reason"] == "destination_unprotected"
    assert sum("state=success" in call for call in calls) == 1
    assert sum(call[:3] == ["gh", "pr", "merge"] for call in calls) == 1
    # A later read on the same destination must still honor strict protection.
    answer.returncode, answer.stdout = 0, json.dumps(STRICT)
    assert github._required_checks_evidence("owner/repo", "main")["reason"] == ""


@pytest.mark.parametrize("answer", [
    pytest.param(_error(403, "API rate limit exceeded"), id="rate-limit"),
    pytest.param(_error(403, "Resource not accessible by integration"), id="scope"),
    pytest.param(_error(502, PLAN), id="502"),
    pytest.param(SimpleNamespace(returncode=1, stdout="", stderr=PLAN), id="stderr"),
    pytest.param(_error(404, "Not Found"), id="not-found"),
    pytest.param(SimpleNamespace(returncode=1, stdout="{", stderr=""), id="malformed"),
    pytest.param(subprocess.TimeoutExpired("gh", 20), id="timeout"),
    pytest.param(_error("403", PLAN + " "), id="inexact"),
    pytest.param(_error(None, PLAN), id="missing-status"),
])
def test_b_unreadable_refuses(monkeypatch, answer):
    def run(*args, **kwargs):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(subprocess, "run", run)
    evidence = github._required_checks_evidence("owner/repo", "main")
    assert evidence["reason"] == "protection_read_failed"
    assert not github.receipt_destination_head_only(evidence)


def _pass(queue, app, sha, task_id="test-959"):
    record_dispatch_provenance(queue, task_id)
    with TestClient(app) as client:
        response = client.post(f"/tasks/{task_id}/result", json={
            "task_id": task_id, "status": "completed", "summary": "PASS",
            "pr_number": 959, "error_info": {"script_test": {
                "outcome": "PASSED", "head_sha": sha}},
        }, headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200, response.text


@pytest.fixture
def handoff(merge_case, monkeypatch):
    queue, app, head, merges, notices = merge_case
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    start = time.time()
    clock = [start]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    published, reads = [], []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda repo, sha, *a, **kw: published.append(sha) or True)
    _pass(queue, app, head["sha"])
    assert published == [head["sha"]]
    assert queue.external_op_get("merge:pr:959")["state"] == "skipped"
    assert all("wake=none" in msg for msg in notices)
    notices.clear()

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_DISPATCH_INTERVAL", "0.02")
    monkeypatch.setattr(TaskQueue, "dequeue", lambda *a, **kw: None)
    monkeypatch.setattr("agent_crew.server._pipeline_reresolve_pending_rounds_caps",
                        lambda *a, **kw: None)
    original = TaskQueue.pending_ci_merge_ops

    def scan(seconds, state="open"):
        """Restart against the same database and observe multiple real ticks."""
        clock[0] = start + seconds
        scanned = threading.Event()
        ticks = 0

        def observe(self):
            nonlocal ticks
            ops = original(self)
            ticks = 0 if ops else ticks + 1
            if ticks >= 3:
                scanned.set()
            return ops

        def lookup(number, repo):
            reads.append((number, repo))
            if isinstance(state, Exception):
                raise state
            return state

        monkeypatch.setattr(TaskQueue, "pending_ci_merge_ops", observe)
        monkeypatch.setattr(github, "pr_state", lookup)
        restarted = create_app(queue.db_path, project="project", pane_map={},
                               watchdog_disabled=True, anomaly_disabled=True,
                               coordinator_notify_fn=lambda msg: notices.append(msg) or True)
        with TestClient(restarted):
            assert scanned.wait(10), "dispatcher did not finish its merge scans"

    return SimpleNamespace(scan=scan, reads=reads, notices=notices, merges=merges,
                           published=published, clock=clock)


def test_c_hand_merged(handoff):
    handoff.scan(899, "merged")
    handoff.scan(900, "merged")
    handoff.scan(1800)
    assert not handoff.notices


def test_d_open_once_across_restarts(handoff):
    handoff.scan(899)
    assert not handoff.reads and not handoff.notices
    handoff.scan(900)
    assert len(handoff.notices) == 1
    handoff.scan(1800)
    assert handoff.reads == [(959, "owner/repo")]
    [message] = handoff.notices
    assert "kind=merge_left_to_coordinator " in message
    assert "wake=coordinator" in message and "pr_number=959" in message


@pytest.mark.parametrize("state", ["unknown", ValueError("malformed state")],
                         ids=["unknown", "exception"])
def test_e_unreadable_wakes(handoff, state):
    handoff.scan(901, state)
    handoff.scan(1800)
    [message] = handoff.notices
    assert "kind=merge_left_to_coordinator " in message and "wake=coordinator" in message


def test_f_closed_unmerged(handoff):
    handoff.scan(901, "closed")
    handoff.scan(1800)
    assert not handoff.notices


def test_g_new_head_restarts_delay(handoff, merge_case, monkeypatch):
    queue, app, head, *_ = merge_case
    handoff.clock[0] += 600
    head["sha"] = "b" * 40
    ctx = {"pr_number": 959, "repo": "owner/repo", "reviewed_sha": head["sha"],
           "allow_duplicate_review": True, "risk_tier": 1}
    queue.enqueue(TaskRequest("review-new", "review", "new head", branch="fix/959",
                              context={**ctx, "prev_task_id": "impl-959"}))
    queue.submit_result("review-new", TaskResult("review-new", "completed", "approved",
                                                verdict="approve", pr_number=959))
    queue.enqueue(TaskRequest("test-new", "test", "new head", branch="fix/959",
                              context={**ctx, "prev_task_id": "review-new"}))
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **kw: (head["sha"], "claude", "review-new", "ok"))
    _pass(queue, app, head["sha"], "test-new")
    assert handoff.published == ["a" * 40, "b" * 40]
    assert all("wake=none" in msg for msg in handoff.notices)
    handoff.notices.clear()
    handoff.scan(1499)
    assert not handoff.reads and not handoff.notices
    handoff.scan(1500)
    handoff.scan(2400)
    [message] = handoff.notices
    assert f"head={head['sha']}" in message and "kind=merge_left_to_coordinator " in message


def test_h_opt_out_never_merges(handoff):
    handoff.scan(901)
    assert not handoff.merges


def test_i_other_failure_wakes_immediately(merge_case, monkeypatch):
    queue, app, head, merges, notices = merge_case
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    monkeypatch.setattr(github, "independent_review_for_head",
                        lambda *a, **kw: ("", "", "", "review missing"))
    _pass(queue, app, head["sha"])
    assert queue.external_op_get("merge:pr:959")["state"] == "failed"
    assert not merges
    [message] = notices
    assert "kind=lineage_end" in message and "wake=coordinator why=merge_failed" in message
