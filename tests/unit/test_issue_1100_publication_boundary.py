"""A head-only GitHub status cannot authorize a same-base merge."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester as st
from agent_crew.github import merge_pr as real_merge, publish_independent_review_status as real_publish
from agent_crew.github import independent_review_succeeded as real_consumer
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_1100_suite_receipt import run_case, green, expected
from tests.unit.test_issue_959_replay_merge import merge_case

STRICT = {"strict": True, "contexts": ["crew/independent-review"],
          "checks": [{"context": "crew/independent-review", "app_id": None}]}
LOOSE = {**STRICT, "strict": False}
UNKNOWN_CASES = [
    ({"strict": True, "checks": [{"context": ""}]}, "protection_unknown"),
    ({"strict": True, "contexts": [" "]}, "protection_unknown"),
    ({"strict": True, "contexts": ["\t\n"]}, "protection_unknown"),
    ({"strict": True, "checks": [{"context": " "}],
      "contexts": ["crew/independent-review"]}, "protection_unknown"),
    (SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502: Branch not protected"),
     "protection_read_failed"),
    (SimpleNamespace(returncode=1, stdout="", stderr="Branch not protected (HTTP 404)"),
     "protection_read_failed"),
    (SimpleNamespace(returncode=1, stdout='{"message":"Branch not protected","status":"502"}',
                     stderr="Branch not protected (HTTP 502)"), "protection_read_failed"),
    (SimpleNamespace(returncode=1, stdout='{"message":"Not Found","status":"404"}',
                     stderr="Branch not protected (HTTP 404)"), "protection_read_failed"),
]
SUCCESS = {"statuses": [{"context": "crew/independent-review", "state": "success"}]}


def fake_gh(live, calls, protection=lambda: STRICT, status=None):
    """Route ``gh api`` reads; ``protection()`` returning None is a read error."""
    def run(args, *a, **kw):
        calls.append(args)
        url = args[-1]
        if url.endswith("/protection/required_status_checks"):
            data = protection()
            if isinstance(data, SimpleNamespace):
                return data
            return SimpleNamespace(returncode=1 if data is None else 0,
                                   stdout=json.dumps(data or {}), stderr="HTTP 502")
        if url.endswith("/status") and status is not None:
            payload = dict(status)
            if "sha" not in payload:
                payload["sha"] = (live().get("head") or {}).get("sha", "")
            if "total_count" not in payload and isinstance(payload.get("statuses"), list):
                payload["total_count"] = len(payload["statuses"])
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        if "/git/ref/heads/" in url:
            branch = url.split("/git/ref/heads/", 1)[1]
            sha = (live().get("base") or {}).get("sha")
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"ref": f"refs/heads/{branch}",
                                   "object": {"type": "commit", "sha": sha}}),
                stderr="",
            )
        pr = {key: {"ref": "main", **value} for key, value in live().items()}
        return SimpleNamespace(returncode=0, stdout=json.dumps(pr), stderr="")
    return run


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
    monkeypatch.setattr(github.subprocess, "run", fake_gh(
        lambda: {"base": {"sha": live["base"]}, "head": {"sha": head["sha"]}}, calls))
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
    (None, "receipt_invalid"), ("base", "base_changed"),
    ("head", "head_changed"), ("lookup_error", "receipt_boundary_unavailable"),
])
def test_boundary_invalidates_persisted_status_and_blocks_later_merge(monkeypatch, change, reason):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    if change in ("base", "head"):
        live[change]["sha"] = "c" * 40
    calls = []
    route = fake_gh(lambda: live, calls)
    lookup_fails = [change == "lookup_error"]
    def api(args, **kwargs):
        if lookup_fails.pop() if lookup_fails else False:
            calls.append(args)
            return SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502")
        return route(args, **kwargs)
    monkeypatch.setattr(github.subprocess, "run", api)
    evidence = github.defer_receipt_publication("o/r", 1, inputs)
    assert evidence["reason"] == reason
    assert calls[0][-1] == "repos/o/r/pulls/1"
    assert any("state=pending" in call for call in calls)
    assert not any("state=success" in call for call in calls)
    assert evidence["invalidation_published"] is True
    # A coordinator may arrive much later, even with a persisted old success or
    # failed invalidation. On a strict destination neither the head-only status
    # consumer nor merge may accept it.
    live["base"]["sha"] = "d" * 40
    calls.clear()
    refusal = {}
    assert not github.independent_review_succeeded(1, "o/r", refusal=refusal)
    assert refusal["reason"] == "receipt_missing"
    assert not real_merge(1, repo="o/r")
    assert not any(call[-1].endswith("/status") or call[:3] == ["gh", "pr", "merge"]
                   for call in calls)


def test_direct_publisher_never_writes_receipt_mode_success(monkeypatch):
    """A strict destination refuses a head-only publisher call."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    calls = []
    live = {"head": {"sha": "a" * 40}, "base": {"sha": "b" * 40}}
    monkeypatch.setattr(github.subprocess, "run", fake_gh(lambda: live, calls))
    refusal = {}
    assert not real_publish("o/r", "a" * 40, "review", "codex", pr_number=1,
                            refusal=refusal)
    assert refusal["reason"] == "receipt_missing"
    assert any("state=pending" in call for call in calls)
    assert not any("state=success" in call for call in calls)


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
    route = fake_gh(lambda: {"base": {"sha": live["base"]},
                             "head": {"sha": inputs["head_sha"]}}, calls)
    def api(args, *a, **kw):
        if args[:2] == ["gh", "api"]:
            return route(args, *a, **kw)
        return actual_run(args, *a, **kw)
    monkeypatch.setattr(github.subprocess, "run", api)
    events = []
    merges, queue, impl, output = _run_auto_merge(tmp_path, monkeypatch, events=events)
    assert merges == [] and "status" not in events
    assert "base_changed" in output
    assert queue.get_task_context(impl)["merge_test_gate"]["error"] == "base_changed"
    assert any("state=pending" in call for call in calls)


@pytest.mark.parametrize("change", [None, "base", "head"])
def test_receipt_publication_then_merge(monkeypatch, change):
    """A coordinator must recheck the receipt even after a success was published."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(lambda: live, calls, status=SUCCESS))
    assert real_publish("o/r", inputs["head_sha"], "review", "codex",
                        pr_number=1, expected=inputs)
    assert sum("state=success" in call for call in calls) == 1
    assert github.independent_review_succeeded(1, "o/r", expected=inputs)
    if change:
        live[change]["sha"] = "c" * 40
    refusal = {}
    assert real_merge(1, repo="o/r", expected=inputs, refusal=refusal) is (change is None)
    merges = [call for call in calls if call[:3] == ["gh", "pr", "merge"]]
    assert len(merges) == (0 if change else 1)
    if change:
        assert refusal["reason"] == change + "_changed"
        assert not github.independent_review_succeeded(1, "o/r", expected=inputs)
    else:
        assert merges[0][-2:] == ["--match-head-commit", inputs["head_sha"]]


@pytest.mark.parametrize("change", ["base", "head"])
def test_publisher_checks_at_call(monkeypatch, change):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    live[change]["sha"] = "c" * 40
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(lambda: live, calls))
    refusal = {}
    assert not real_publish("o/r", inputs["head_sha"], "review", "codex",
                            pr_number=1, expected=inputs, refusal=refusal)
    assert refusal["reason"] == change + "_changed"
    assert not any("state=success" in call for call in calls)


@pytest.mark.parametrize("leave_to_coordinator", [False, True])
def test_http_base_moves_after_publication(merge_case, run_case, monkeypatch, leave_to_coordinator):
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0" if leave_to_coordinator else "1")
    record = run_case(green)
    record["head_sha"] = record["receipt"]["head_sha"] = head["sha"]
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    inputs = expected(record)
    live = {"head": {"sha": head["sha"]}, "base": {"sha": inputs["base_sha"]}}
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (inputs["base_sha"], head["sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "merge_pr", real_merge)
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(lambda: live, calls))
    def checks(*a):
        live["base"]["sha"] = "new-base"
        return "green", ""
    monkeypatch.setattr(github, "head_checks_state", checks)
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS",
            "pr_number": 959, "error_info": {"script_test": record}},
            headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200
    assert sum("state=success" in call for call in calls) == 1
    if leave_to_coordinator:
        live["base"]["sha"] = "new-base"
        refusal = {}
        assert not real_merge(959, repo="owner/repo", expected=inputs, refusal=refusal)
        assert refusal["reason"] == "base_changed"
    else:
        assert queue.external_op_get("merge:pr:959")["last_error"].endswith("base_changed")
    assert not any(call[:3] == ["gh", "pr", "merge"] for call in calls)


def _http_case(merge_case, run_case, monkeypatch, protection, receipt="valid"):
    """Drive the server cascade with the real publisher/consumer/merge helpers."""
    queue, app, head, _, _ = merge_case
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    record = run_case(green)
    record["head_sha"] = record["receipt"]["head_sha"] = head["sha"]
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    inputs = expected(record)
    live = {"head": {"sha": head["sha"]}, "base": {"sha": inputs["base_sha"]}}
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
    monkeypatch.setattr(github.subprocess, "run",
                        fake_gh(lambda: live, calls, protection=protection, status=SUCCESS))
    if receipt == "missing":
        record.pop("receipt")
    elif receipt == "stale":
        record["receipt"]["base_sha"] = "stale-base"
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS",
            "pr_number": 959, "error_info": {"script_test": record}},
            headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200, response.text
    return queue, calls, inputs


def test_strict_destination_publishes_and_merges_once(merge_case, run_case, monkeypatch):
    """(a) strict destination, valid receipt, stable base."""
    queue, calls, inputs = _http_case(merge_case, run_case, monkeypatch, lambda: STRICT)
    assert sum("state=success" in call for call in calls) == 1
    merges = [call for call in calls if call[:3] == ["gh", "pr", "merge"]]
    assert len(merges) == 1
    assert merges[0][-2:] == ["--match-head-commit", inputs["head_sha"]]
    assert "receipt_destination" not in queue.get_task_context("impl-959")


@pytest.mark.parametrize("protection,reason", [
    (lambda: LOOSE, "destination_not_strict"),                    # (b)
    (lambda: {**STRICT, "contexts": [], "checks": []}, "review_check_not_required"),
])
def test_non_receipt_destination_keeps_head_only_path(merge_case, run_case, monkeypatch,
                                                      protection, reason):
    """Proven outside-scope destinations keep head-only publish and merge."""
    queue, calls, _ = _http_case(merge_case, run_case, monkeypatch, protection)
    assert queue.get_task_context("impl-959")["receipt_destination"]["reason"] == reason
    assert sum("state=success" in call for call in calls) == 1
    assert not any("state=pending" in call for call in calls)
    merges = [call for call in calls if call[:3] == ["gh", "pr", "merge"]]
    assert len(merges) == 1 and "--match-head-commit" not in merges[0]


def test_protection_read_raising_is_typed(monkeypatch):
    def boom(args, **kw):
        if args[-1].endswith("/protection/required_status_checks"):
            raise OSError("network")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"base": {"ref": "main"}}))
    monkeypatch.setattr(github.subprocess, "run", boom)
    assert github.receipt_destination("o/r", 1)["reason"] == "protection_read_failed"


def test_unprotected_destination_is_typed(monkeypatch):
    def api(args, **kw):
        if args[-1].endswith("/protection/required_status_checks"):
            return SimpleNamespace(returncode=1,
                                   stdout=json.dumps({"message": "Branch not protected", "status": "404"}),
                                   stderr="gh: Branch not protected (HTTP 404)")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"base": {"ref": "release/1"}}))
    calls = []
    monkeypatch.setattr(github.subprocess, "run", lambda args, **kw: calls.append(args) or api(args))
    assert github.receipt_destination("o/r", 1)["reason"] == "destination_unprotected"
    assert calls[-1][-1] == "repos/o/r/branches/release%2F1/protection/required_status_checks"


def test_destination_turns_non_strict_before_consume(monkeypatch):
    """(e) a success published under strict checks is not receipt authority afterwards."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    protection = {"now": STRICT}
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(
        lambda: live, calls, protection=lambda: protection["now"], status=SUCCESS))
    assert real_publish("o/r", inputs["head_sha"], "review", "codex",
                        pr_number=1, expected=inputs)
    protection["now"] = LOOSE
    refusal = {}
    assert not real_consumer(1, "o/r", expected=inputs, refusal=refusal)
    assert refusal["reason"] == "destination_not_strict"
    refusal = {}
    assert not real_merge(1, repo="o/r", expected=inputs, refusal=refusal)
    assert refusal["reason"] == "destination_not_strict"
    assert not any(call[:3] == ["gh", "pr", "merge"] for call in calls)


def test_deferred_head_only_merge_on_strict_destination_after_base_move(monkeypatch):
    """(f) a coordinator merging later without the receipt is refused; with it, base_changed."""
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    calls = []
    monkeypatch.setattr(github.subprocess, "run",
                        fake_gh(lambda: live, calls, status=SUCCESS))
    assert real_publish("o/r", inputs["head_sha"], "review", "codex",
                        pr_number=1, expected=inputs)
    live["base"]["sha"] = "c" * 40
    refusal = {}
    assert not real_merge(1, repo="o/r", refusal=refusal)
    assert refusal["reason"] == "receipt_missing"
    refusal = {}
    assert not real_merge(1, repo="o/r", expected=inputs, refusal=refusal)
    assert refusal["reason"] == "base_changed"
    assert not any(call[:3] == ["gh", "pr", "merge"] for call in calls)


@pytest.mark.parametrize("protection,reason", [
    (None, "protection_read_failed"),
    ({"contexts": ["crew/independent-review"]}, "protection_unknown"),
    ({"strict": True}, "protection_unknown"),
    ({"strict": True, "contexts": "invalid"}, "protection_unknown"),
    ({"strict": True, "checks": [{}]}, "protection_unknown"),
] + UNKNOWN_CASES)
@pytest.mark.parametrize("receipt", ["missing", "stale"])
def test_unknown_destination_refuses_decision(merge_case, run_case, monkeypatch,
                                              protection, reason, receipt):
    queue, calls, _ = _http_case(merge_case, run_case, monkeypatch,
                                lambda: protection, receipt=receipt)
    assert queue.external_op_get("merge:pr:959")["last_error"].endswith(reason)
    assert not any("state=success" in call or call[:3] == ["gh", "pr", "merge"]
                   for call in calls)


@pytest.mark.parametrize("protection_error,reason", [(None, "protection_read_failed")] + UNKNOWN_CASES)
@pytest.mark.parametrize("boundary", ["publication", "consumption", "delayed_consumption"])
@pytest.mark.parametrize("receipt", ["missing", "stale", "valid"])
def test_protection_failure_refuses_every_boundary(monkeypatch, boundary, receipt,
                                                   protection_error, reason):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    inputs = {"head_sha": "a" * 40, "base_sha": "b" * 40}
    live = {"head": {"sha": inputs["head_sha"]}, "base": {"sha": inputs["base_sha"]}}
    protection = {"now": STRICT}
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(
        lambda: live, calls, protection=lambda: protection["now"], status=SUCCESS))
    if boundary == "delayed_consumption":
        assert real_publish("o/r", inputs["head_sha"], "review", "codex",
                            pr_number=1, expected=inputs)
        calls.clear()
    assert github.receipt_destination("o/r", 1)["reason"] == ""
    protection["now"] = protection_error
    expected_inputs = None if receipt == "missing" else inputs
    if receipt == "stale":
        live["base"]["sha"] = "c" * 40
    refusal = {}
    if boundary == "publication":
        ok = real_publish("o/r", inputs["head_sha"], "review", "codex",
                          pr_number=1, expected=expected_inputs, refusal=refusal)
    else:
        ok = real_consumer(1, "o/r", expected=expected_inputs, refusal=refusal)
    assert not ok
    assert refusal["reason"] == ("base_changed" if receipt == "stale" else reason)
    assert not real_merge(1, repo="o/r", expected=expected_inputs, refusal=refusal)
    assert not any("state=success" in call or call[:3] == ["gh", "pr", "merge"]
                   for call in calls)


def test_publisher_without_destination_refuses(monkeypatch):
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    calls = []
    monkeypatch.setattr(github.subprocess, "run", fake_gh(lambda: {}, calls))
    refusal = {}
    assert not real_publish("o/r", "a" * 40, "review", "codex", refusal=refusal)
    assert refusal["reason"] == "destination_unresolved"
    assert not any("state=success" in call for call in calls)


@pytest.mark.usefixtures("admit_crew_run")
@pytest.mark.parametrize("reason", ["protection_read_failed", "protection_unknown",
                                     "destination_unresolved", "destination_not_strict"])
def test_cli_destination_decision_and_publisher_identity(tmp_path, monkeypatch, reason):
    from agent_crew import cli
    from tests.unit.test_issue_588_conformance_gate import _run_auto_merge
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(cli, "_conformance_gate_allows_merge", lambda *a, **kw: True)
    # A head-only PASS is deliberately available to expose unsafe fallback.
    monkeypatch.setattr(cli, "test_pass_for_head", lambda *a, **kw: True)
    monkeypatch.setattr(github, "merge_pr", real_merge)
    published = []
    def publish(*args, **kwargs):
        published.append(kwargs)
        return True
    merges, queue, impl, output = _run_auto_merge(
        tmp_path, monkeypatch, destination={"reason": reason}, publisher=publish)
    assert queue.get_task_context(impl)["receipt_destination"]["reason"] == reason
    if reason == "destination_not_strict":
        assert len(merges) == 1
        assert published[0]["pr_number"] == 42
        assert published[0]["expected"] is None
    else:
        assert reason in output
        assert not merges and not published
