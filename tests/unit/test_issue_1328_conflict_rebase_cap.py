"""#1328: an upstream conflict has a separate, single-use admission."""
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, script_tester, server
from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    _project_rows,
    superseded_cap_history,
)
from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_review, auto_enqueue_test
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    exhausted,
    extra,
    finish,
    refuse,
    review,
    task,
)

PR = 1090
HEAD = "a" * 40
OLD = "b" * 40
FLOOR = "c" * 40
REBASED = "d" * 40
EVENT = "lineage_conflict_rebase_admitted"


@pytest.fixture
def crew(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "3")
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "1")
    head = [HEAD]
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: head[0])
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a, **k: "main")
    monkeypatch.setattr(server, "_is_ancestor", lambda path, old, new: (
        (old, new) in {(OLD, FLOOR), (FLOOR, "e" * 40)}))
    (tmp_path / ".git").mkdir()
    app = server.create_app(tmp_db, project="agent_crew", pane_map={}, identity_required=False,
                            worktree_map={"tester": str(tmp_path)},
                            watchdog_disabled=True, anomaly_disabled=True,
                            coordinator_notify_fn=lambda message: True)
    queue = TaskQueue(tmp_db)
    with TestClient(app) as client:
        yield queue, client, head


def approved(queue, *, verdict="approve", sha=HEAD, base=OLD, rounds=2):
    exhausted(queue)
    parent = "review"
    for i in range(rounds):
        name = f"extra{i}"
        queue.enqueue(extra(name, parent, f"c{111+i}", fix_round=3))
        if i + 1 < rounds:
            parent = review(queue, name, f"rejected{i}")
            refuse(queue, parent)
        else:
            finish(queue, name)
            parent = name
    queue.enqueue(task("last", "review", prev_task_id=parent, reviewed_sha=sha,
                       chatgpt_base_sha=base, fix_round=3))
    finish(queue, "last", verdict)
    queue.enqueue(task("conflict", "test", prev_task_id="last", reviewed_sha=HEAD,
                       fix_round=3, base_branch="main"))


def conflict(crew, test="conflict", floor=FLOOR, *, mixed=False, **overrides):
    queue, client, head = crew
    record = {"outcome": "FAILED", "reason": "merge_conflict", "head_sha": head[0],
                  "base_sha": floor, "base_branch": "main", "new_failures": []}
    record.update(overrides)
    result = script_tester.record_to_result(test, record, PR)
    if mixed:
        result.error_info["script_test"]["new_failures"] = ["also_failed"]
    record_dispatch_provenance(queue, test)
    response = client.post(f"/tasks/{test}/result", json=asdict(result))
    assert response.status_code == 200, response.text


def history(queue):
    with queue._connect() as conn:
        parsed = _project_rows(conn, "agent_crew")
        by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
        return superseded_cap_history(conn, parsed, by_id, {"root"})[0]


def admissions(queue):
    return [e for e in queue.get_exec_state("root")["events"] if e["event"] == EVENT]


def rebased_review(crew, *, round_no=3, grant=0):
    queue, _, head = crew
    rebase = queue.get_task(admissions(queue)[0]["admitted_task_id"])
    assert rebase.context["fix_round"] == round_no
    assert rebase.context["fix_round_grant"] == grant
    assert rebase.context["artifact_kind"] == "rebase"
    assert "approved behaviour unchanged" in rebase.description
    head[0] = REBASED
    result = TaskResult(rebase.task_id, "completed", "rebased", pr_number=PR, commit=REBASED)
    queue.submit_result(rebase.task_id, result)
    rid = auto_enqueue_review(queue, rebase.task_id, result=result, pr_state_fn=lambda _: "open")
    review_task = queue.get_task(rid)
    assert review_task.context["reviewed_sha"] == REBASED
    assert review_task.context["fix_round"] == round_no
    assert HEAD in review_task.description and "request_changes" in review_task.description
    return rid


@pytest.mark.parametrize("rounds", [0, 2])
def test_upstream_conflict_preserves_totals_and_requires_fresh_review_and_test(crew, rounds):
    queue, _, _ = crew
    approved(queue, rounds=rounds)
    before = history(queue)
    assert before["extra_rounds"] == rounds
    conflict(crew)
    event, = admissions(queue)
    assert (event["repo"], event["pr_number"], event["base_sha"]) == (REPO, PR, FLOOR)
    assert event["review_task_id"] == "last" and event["test_task_id"] == "conflict"
    assert event["head_sha"] == HEAD
    assert history(queue) == before
    rid = rebased_review(crew)
    finish(queue, rid, "approve")
    tid = auto_enqueue_test(queue, rid, repo=REPO, pr_state_fn=lambda _: "open")
    assert queue.get_task(tid).context["reviewed_sha"] == REBASED


def test_rejected_rebase_spends_the_next_regular_fix(crew):
    queue, _, _ = crew
    queue.enqueue(task("root", fix_round_grant=2))
    review(queue, "root", "approved", verdict="approve", reviewed_sha=HEAD,
           chatgpt_base_sha=OLD, fix_round=1, fix_round_grant=2)
    tid = auto_enqueue_test(queue, "approved", repo=REPO, pr_state_fn=lambda _: "open")
    conflict(crew, tid)
    rid = rebased_review(crew, round_no=1, grant=2)
    finish(queue, rid, "request_changes")
    fix_id = auto_enqueue_fix(queue, rid, repo=REPO, pr_state_fn=lambda _: "open")
    assert queue.get_task(fix_id).context["fix_round"] == 2
    assert history(queue)["fix_rounds"] == 2


def test_rejected_rebase_gets_no_fix_credit(crew):
    queue, _, _ = crew
    approved(queue)
    conflict(crew)
    rid = rebased_review(crew)
    finish(queue, rid, "request_changes")
    refuse(queue, rid)
    with pytest.raises(LineageHumanGateError, match="extra_rounds_exhausted"):
        queue.enqueue(extra("behaviour-fix", rid, "c333"))
    assert history(queue)["extra_rounds"] == 2


def test_replay_is_idempotent_but_same_head_on_another_root_owes_floor_check(crew):
    queue, _, _ = crew
    approved(queue)
    conflict(crew)
    conflict(crew)
    assert len(admissions(queue)) == 1
    assert "cascade_outcome" not in queue.get_task_context("conflict")
    queue.enqueue(task("other-review", "review", reviewed_sha=HEAD,
                       chatgpt_base_sha=OLD, allow_duplicate_review=True))
    finish(queue, "other-review", "approve")
    queue.enqueue(task("other-test", "test", prev_task_id="other-review",
                       reviewed_sha=HEAD, allow_duplicate_review=True))
    conflict(crew, "other-test")
    assert queue.get_task_context("other-test")["cascade_outcome"] == (
        "successor_refused: conflict_rebase_floor_exhausted")
    assert len(admissions(queue)) == 1


@pytest.mark.parametrize("next_floor", [FLOOR, "e" * 40])
def test_second_conflict_is_bounded_by_floor(crew, next_floor):
    queue, _, _ = crew
    approved(queue)
    conflict(crew)
    rid = rebased_review(crew)
    queue.merge_task_context(rid, {"chatgpt_base_sha": FLOOR})
    finish(queue, rid, "approve")
    tid = auto_enqueue_test(queue, rid, repo=REPO, pr_state_fn=lambda _: "open")
    conflict(crew, tid, next_floor)
    if next_floor == FLOOR:
        assert queue.get_task_context(tid)["cascade_outcome"] == (
            "successor_refused: conflict_rebase_floor_exhausted")
        assert len(admissions(queue)) == 1
    else:
        assert [e["base_sha"] for e in admissions(queue)] == [FLOOR, next_floor]
    assert history(queue)["extra_rounds"] == 2


@pytest.mark.parametrize("kwargs", [
    {"verdict": "request_changes"}, {"sha": REBASED}, {"base": FLOOR},
    {"base": None}, {"base": "f" * 40},
])
def test_missing_exact_approval_or_unproven_advance_keeps_cap(crew, kwargs):
    queue, _, _ = crew
    approved(queue, **kwargs)
    conflict(crew)
    assert queue.get_task_context("conflict")["cascade_outcome"] == "successor_refused: fix_budget_exhausted"
    assert not admissions(queue)


def test_later_rejection_invalidates_earlier_approval(crew):
    queue, _, _ = crew
    approved(queue)
    queue.enqueue(task("later", "review", prev_task_id="extra1", reviewed_sha=HEAD,
                       allow_duplicate_review=True))
    finish(queue, "later", "request_changes")
    conflict(crew)
    assert not admissions(queue)
    assert "fix_budget_exhausted" in queue.get_task_context("conflict")["cascade_outcome"]


def test_actionable_test_failure_uses_normal_fix_budget(crew):
    queue, _, _ = crew
    approved(queue)
    conflict(crew, new_failures=["failure"])
    assert not admissions(queue)
    assert "fix_grant_exhausted" in queue.get_task_context("conflict")["cascade_outcome"]


@pytest.mark.parametrize("extra_info", [{"mixed": True}, {"base_branch": "other"}])
def test_only_the_upstream_squash_conflict_qualifies(crew, extra_info):
    queue, _, _ = crew
    approved(queue)
    conflict(crew, **extra_info)
    assert not admissions(queue)
    assert "fix_budget_exhausted" in queue.get_task_context("conflict")["cascade_outcome"]


@pytest.mark.parametrize("omit", ["auto_rebase_of", "artifact_kind", None])
def test_hand_built_rebase_cannot_claim_exemption(crew, omit):
    queue, _, _ = crew
    approved(queue)
    result = script_tester.record_to_result("conflict", {
        "outcome": "FAILED", "reason": "merge_conflict", "head_sha": HEAD, "base_sha": FLOOR}, PR)
    queue.submit_result("conflict", result)
    ctx = {"artifact_kind": "rebase", "prev_task_id": "conflict", "auto_rebase_of": "conflict",
               "rebase_source_sha": HEAD, "rebase_onto": "main", "rebase_onto_sha": FLOOR}
    ctx.pop(omit, None)
    with pytest.raises(LineageHumanGateError, match="fix_budget_exhausted"):
        queue.enqueue(task(f"rebase-pr{PR}-{HEAD}", **ctx), ingress="cascade.fix",
                      _conflict_rebase_base=OLD)
    assert not admissions(queue)


@pytest.mark.parametrize("ctx,reason", [
    ({"owner_gate": "HOLD"}, "owner_gate"), ({"owner_status": "STOP"}, "owner_gate"),
    ({"risk_tier": 3}, "owner_gate"), ({"external_impact": True}, "excluded_capability"),
    ({}, "owner_gate:canary_HELD"),
])
def test_technical_and_owner_guards_apply_to_exemption(crew, ctx, reason):
    queue, _, _ = crew
    approved(queue)
    if ctx:
        queue.merge_task_context("root", ctx)
    else:
        with queue._connect() as conn:
            assert conn.execute("UPDATE tokenomics_shadow_receipts SET canary_applied=1, "
                                "canary_cea_receipt_id='held' WHERE task_id='root'").rowcount
    conflict(crew)
    assert not admissions(queue)
    assert queue.get_task_context("conflict")["cascade_outcome"] == f"successor_refused: {reason}"
