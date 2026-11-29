"""A head-only GitHub status cannot authorize a same-base merge."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester as st
from agent_crew.github import merge_pr as real_merge, publish_independent_review_status as real_publish
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_1100_suite_receipt import run_case, green, expected
from tests.unit.test_issue_959_replay_merge import merge_case


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_base_moves_after_validation(merge_case, run_case, monkeypatch, leave_to_coordinator):
    queue, app, head, merges, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = run_case(green)
    record["head_sha"] = record["receipt"]["head_sha"] = head["sha"]
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    inputs = expected(record)
    monkeypatch.setattr(st, "run_script_test", lambda *a, **kw: pytest.fail("duplicate suite"))
    live = {"base": inputs["base_sha"]}
    def validate(*args, **kwargs):
        assert has_pass(*args, **kwargs)
        live["base"] = "new-base"
        return True
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", validate)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (live["base"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    published = []
    monkeypatch.setattr(github, "publish_independent_review_status",
                        lambda *a: published.append(live["base"]) or True)
    calls = []
    def api(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "base": {"sha": live["base"]}, "head": {"sha": head["sha"]}}))
    monkeypatch.setattr(github.subprocess, "run", api)
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS",
            "pr_number": 959, "error_info": {"script_test": record}},
            headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200
    assert published == []
    assert merges == []
    assert queue.get_result("review-959").verdict == "approve"
    assert queue.get_task_context("impl-959")["merge_test_gate"]["error"] == "base_changed"
    assert any("state=pending" in call for call in calls)


@pytest.mark.parametrize("change,reason", [
    (None, "atomic_base_guard_unavailable"), ("base", "base_changed"),
    ("head", "head_changed"), ("lookup_error", "receipt_boundary_unavailable"),
])
def test_boundary_invalidates_persisted_status_and_blocks_later_merge(monkeypatch, change, reason):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    if change in ("base", "head"):
        live[change]["sha"] = "c" * 40
    calls = []
    def api(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1 if change == "lookup_error" else 0,
                               stdout=json.dumps(live))
    monkeypatch.setattr(github.subprocess, "run", api)
    evidence = github.defer_receipt_publication("o/r", 1, inputs)
    assert evidence["reason"] == reason
    assert calls[0][-1] == "repos/o/r/pulls/1"
    assert "state=pending" in calls[1]
    assert not any("state=success" in call for call in calls)
    assert evidence["invalidation_published"] is (change != "lookup_error")
    # A coordinator may arrive much later, even with a persisted old success or
    # failed invalidation. Neither the status consumer nor merge may accept it.
    live["base"]["sha"] = "d" * 40
    calls.clear()
    assert not github.independent_review_succeeded(1, "o/r")
    assert not real_merge(1, repo="o/r")
    assert calls == []


def test_direct_publisher_never_writes_receipt_mode_success(monkeypatch):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    calls = []
    monkeypatch.setattr(github.subprocess, "run", lambda args, **kw:
                        calls.append(args) or SimpleNamespace(returncode=0))
    assert not real_publish("o/r", "a" * 40, "review", "codex")
    assert len(calls) == 1 and "state=pending" in calls[0]


@pytest.mark.usefixtures("admit_crew_run")
def test_cli_base_moves_after_validation(tmp_path, monkeypatch):
    from agent_crew import cli
    from tests.unit.test_issue_588_conformance_gate import _run_auto_merge
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    (tmp_path / "state.json").write_text("{}")
    monkeypatch.setattr(cli, "_conformance_gate_allows_merge", lambda *a, **kw: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"base": inputs["base_sha"]}
    def validate(*a, **kw):
        live["base"] = "c" * 40
        return True
    monkeypatch.setattr(cli, "test_pass_for_head", validate)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (live["base"], inputs["head_sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    actual_run = github.subprocess.run
    calls = []
    def api(args, *a, **kw):
        if args[:2] == ["gh", "api"]:
            calls.append(args)
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "base": {"sha": live["base"]}, "head": {"sha": inputs["head_sha"]}}))
        return actual_run(args, *a, **kw)
    monkeypatch.setattr(github.subprocess, "run", api)
    events = []
    merges, queue, impl, output = _run_auto_merge(tmp_path, monkeypatch, events=events)
    assert merges == [] and "status" not in events
    assert "base_changed" in output
    assert queue.get_task_context(impl)["merge_test_gate"]["error"] == "base_changed"
    assert any("state=pending" in call for call in calls)
