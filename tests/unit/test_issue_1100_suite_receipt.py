"""One canonical suite receipt; consumers never launch a second suite."""
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent_crew import script_tester as st
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.host_suite import host_suite_slot, HostSuiteDeferred
from scripts import premerge_gate


@pytest.fixture
def run_case(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "slot"))
    @contextmanager
    def checkout(*args):
        yield str(tmp_path)
    monkeypatch.setattr(st, "Checkout", checkout)
    monkeypatch.setattr(st, "_git", lambda *a: SimpleNamespace(stdout="tree"))
    monkeypatch.setattr(st, "cap_xdist_workers", lambda cmd, env, cap, **kw: (cmd, env, {}))
    def run(runner, **kwargs):
        return st.run_script_test("repo", base_sha="base", head_sha="head",
                                  state={"test_command": "pytest tests"},
                                  cache_dir=str(tmp_path / "cache"), runner=runner, **kwargs)
    return run


def green(*args, **kwargs):
    return st.RunOutcome(0, counts={"passed": 12})


def expected(record):
    return {k: record["receipt"][k] for k in
            ("head_sha", "base_sha", "tree_hash", "suite_command", "env_fingerprint")}


def queue_for(record):
    review = SimpleNamespace(task_id="review", task_type="review",
                             context={"pr_number": 7, "reviewed_sha": "head"})
    test = SimpleNamespace(task_id="test", task_type="test", status="completed",
                           pr_number=7, error_info={"script_test": record},
                           context={**review.context, "prev_task_id": "review"})
    binding = {"pr_number": 7, "review_task_id": "review", "head_sha": "head",
               "tested_base_sha": record.get("receipt", {}).get("base_sha"),
               "receipt_json": json.dumps(record["receipt"], sort_keys=True) if "receipt" in record else None}
    return SimpleNamespace(get_eligible_task=lambda _: review, list_test_tasks_for_pr=lambda *a: [test],
                           get_test_pass=lambda _: binding)


def test_one_run_publishes_and_premerge_reuses(run_case, monkeypatch, tmp_path):
    runs = []
    record = run_case(lambda *a, **kw: runs.append(1) or green())
    inputs = expected(record)
    queue = queue_for(record)
    assert has_pass(queue, "review", 7, "head", expected=inputs)
    (tmp_path / "state.json").write_text("{}")
    monkeypatch.setenv("AGENT_CREW_PREMERGE_DB", str(tmp_path / "tasks.db"))
    monkeypatch.setattr("agent_crew.queue.TaskQueue", lambda *a, **kw: queue)
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr(premerge_gate, "_legacy_test_pr",
                        lambda *a: pytest.fail("duplicate suite"))
    assert premerge_gate.test_pr(7, "head", "base", None)[1] == 0
    assert runs == [1]


@pytest.mark.parametrize("key,reason", [
    ("head_sha", "head_changed"), ("base_sha", "base_changed"),
    ("tree_hash", "tree_hash_mismatch"), ("suite_command", "command_mismatch"),
    ("env_fingerprint", "env_fingerprint_mismatch"),
])
def test_changed_input_refused(run_case, key, reason):
    record = run_case(green)
    inputs = expected(record)
    inputs[key] = "changed"
    refusal = {}
    assert not has_pass(queue_for(record), "review", 7, "head",
                        expected=inputs, refusal=refusal)
    assert refusal["reason"] == reason


@pytest.mark.parametrize("damage", ["missing", "corrupt", "new_failures", "counts"])
def test_invalid_receipt_refused(run_case, damage):
    record = run_case(green)
    inputs = expected(record)
    if damage == "missing":
        record.pop("receipt")
    elif damage == "corrupt":
        record["receipt"]["tree_hash"] = "tampered"
    else:
        receipt = record["receipt"]
        receipt["counts"]["new_failures"] = 1 if damage == "new_failures" else True
        receipt["digest"] = st._receipt_digest({k: v for k, v in receipt.items() if k != "digest"})
    assert not has_pass(queue_for(record), "review", 7, "head", expected=inputs)


@pytest.mark.parametrize("persistent", [False, True])
def test_base_evidence_precedes_isolation_and_is_cached(run_case, persistent, monkeypatch):
    calls = []
    node = "tests/test_a.py::test_a"
    monkeypatch.setattr(st, "pr_test_paths", lambda *a: ({"tests/test_a.py"}, set()))

    def runner(command, *args, **kwargs):
        calls.append(command)
        failed = len(calls) == 1 or (command != "pytest tests" and persistent)
        return st.RunOutcome(
            1 if failed else 0, counts={"failed": 1} if failed else {"passed": 1},
            node_outcomes={node: "failed" if failed else "passed"})

    record = run_case(runner)
    reruns = ["pytest " + node] * (2 if persistent else 1)
    assert calls == ["pytest tests", "pytest tests", *reruns]
    assert record["base"]["cached"] is False
    assert record["outcome"] == ("FAILED" if persistent else "PASSED")
    calls.clear()
    again = run_case(runner)
    assert again["base"]["cached"] is True
    assert calls == ["pytest tests", *reruns]


def test_slot_defers_twice_without_launch_and_resumes_once(run_case, monkeypatch):
    now = [0]
    gate = st.HostLoadGate(read_load=lambda: 0, clock=lambda: now[0],
                          sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    record = {}
    with host_suite_slot(kind="holder"):
        with pytest.raises(HostSuiteDeferred), st._full_suite_slot(gate, record):
            pytest.fail("unlocked suite")
    assert now[0] == 7200
    assert record["host_suite_resume_count"] == 1
    assert [r["outcome"] for r in record["host_suite"]] == ["DEFERRED", "DEFERRED"]


def test_slot_resume_acquires_before_running(run_case):
    now = [0]
    holder = host_suite_slot(kind="holder")
    holder.__enter__()
    def sleep(seconds):
        now[0] += seconds
        if now[0] > 3600:
            holder.__exit__(None, None, None)
    gate = st.HostLoadGate(clock=lambda: now[0], sleep=sleep)
    record = {}
    with st._full_suite_slot(gate, record) as receipt:
        assert not receipt["host_suite_contended"]
    assert record["host_suite_resume_count"] == 1


def test_rollback_restores_legacy_premerge_and_gate(run_case, monkeypatch):
    record = run_case(green)
    record.pop("receipt")
    monkeypatch.setenv(st.RECEIPT_ROLLBACK_ENV, "1")
    monkeypatch.setattr(premerge_gate, "_legacy_test_pr", lambda *a: ("legacy suite", 0))
    assert premerge_gate.test_pr(7, "head", "base", None) == ("legacy suite", 0)
    assert has_pass(queue_for(record), "review", 7, "head")


def test_missing_receipt_premerge_waits_with_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_PREMERGE_DB", str(tmp_path / "absent" / "tasks.db"))
    summary, code = premerge_gate.test_pr(7, "head", "base", None)
    assert code == 75 and "WAITING" in summary and "owner=" in summary


# Exercise the actual HTTP result -> publisher path, beyond the pure validator.
from fastapi.testclient import TestClient
from tests.unit.test_issue_959_replay_merge import merge_case
from tests.dispatch_provenance import record_dispatch_provenance


@pytest.mark.parametrize("mismatch", [None, "head_sha", "base_sha", "tree_hash",
                                     "suite_command", "env_fingerprint", "missing"])
def test_publisher_consumes_receipt(merge_case, run_case, monkeypatch, mismatch):
    queue, app, head, merges, _ = merge_case
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "1")
    monkeypatch.setattr("agent_crew.github.pr_label_names", lambda *a, **kw: set())
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV)
    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", has_pass)
    record = run_case(green)
    record["head_sha"] = record["receipt"]["head_sha"] = head["sha"]
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    inputs = expected(record)
    if mismatch == "missing":
        record.pop("receipt")
    elif mismatch:
        inputs[mismatch] = "changed"
    monkeypatch.setattr(st, "pr_base_branch", lambda *a: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw:
                        (inputs["base_sha"], inputs["head_sha"]))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    monkeypatch.setattr("agent_crew.github.defer_receipt_publication",
                        lambda *a: {"reason": "receipt_invalid",
                                    "invalidation_published": True})
    monkeypatch.setattr("agent_crew.github.receipt_boundary", lambda *a: {"reason": ""})
    monkeypatch.setattr("agent_crew.github.receipt_destination", lambda *a: {"reason": ""})
    published = []
    monkeypatch.setattr("agent_crew.github.publish_independent_review_status",
                        lambda *a, **kw: published.append(a) or True)
    record_dispatch_provenance(queue, "test-959")
    with TestClient(app) as client:
        response = client.post("/tasks/test-959/result", json={
            "task_id": "test-959", "status": "completed", "summary": "PASS",
            "pr_number": 959, "error_info": {"script_test": record}},
            headers={"X-Agent-Crew-Project": "project"})
    assert response.status_code == 200, response.text
    assert len(published) == (0 if mismatch else 1)
    assert merges == ([] if mismatch else [1])


@pytest.mark.parametrize("key", ["head_sha", "base_sha", "tree_hash", "suite_command", "env_fingerprint"])
def test_premerge_changed_input_waits(run_case, tmp_path, monkeypatch, key):
    record = run_case(green)
    inputs = expected(record)
    inputs[key] = "changed"
    (tmp_path / "state.json").write_text("{}")
    monkeypatch.setenv("AGENT_CREW_PREMERGE_DB", str(tmp_path / "tasks.db"))
    monkeypatch.setattr("agent_crew.queue.TaskQueue", lambda *a, **kw: queue_for(record))
    monkeypatch.setattr(st, "expected_receipt", lambda *a: inputs)
    summary, code = premerge_gate.test_pr(7, inputs["head_sha"], inputs["base_sha"], None)
    assert code == 75 and "WAITING" in summary and "owner=" in summary


def test_terminal_deferred_cannot_pass(run_case):
    now, observations = [0], []
    gate = st.HostLoadGate(read_load=lambda: 0, clock=lambda: now[0],
                          sleep=lambda s: now.__setitem__(0, now[0] + s),
                          on_deferred=observations.append)
    with host_suite_slot(kind="holder"):
        record = run_case(lambda *a, **kw: pytest.fail("unlocked suite"), load_gate=gate)
    assert record["outcome"] == "DEFERRED"
    assert record["reason"] == "host_suite_contended"
    assert [o["will_resume"] for o in observations] == [True, False]
    assert st.record_to_result("test", record).status == "needs_human"
    assert st.validate_receipt(record, expected(record)) == "suite_not_passed"
