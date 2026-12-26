"""#1328: an upstream conflict has a separate, single-use admission."""
import subprocess
import sys
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, pipeline, script_tester, server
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
IS_ANCESTOR = server._is_ancestor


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


def approved(queue, *, verdict="approve", sha=HEAD, base=OLD, rounds=2, tested=HEAD):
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
    queue.enqueue(task("conflict", "test", prev_task_id="last", reviewed_sha=tested,
                       fix_round=3, base_branch="main"))


def conflict(crew, test="conflict", floor=FLOOR, *, mixed=False, **overrides):
    queue, client, head = crew
    record = {"outcome": "FAILED", "reason": "merge_conflict", "head_sha": head[0],
              "base_sha": floor, "base_branch": "main", "new_failures": [],
              "unmerged_entries": 3}
    record.update(overrides)
    result = script_tester.record_to_result(test, record, PR)
    if mixed:
        result.error_info["script_test"]["new_failures"] = ["also_failed"]
    record_dispatch_provenance(queue, test, agent="script")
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
    result = TaskResult(rebase.task_id, "completed", "rebased", pr_number=PR,
                        branch=rebase.branch, commit=REBASED)
    queue.record_attribution(rebase.task_id, agent="codex")
    queue.submit_result(rebase.task_id, result, verified_rebase=pipeline.verified_artifact(
        rebase, result, "fixture candidate"))
    rid = auto_enqueue_review(queue, rebase.task_id, result=result, pr_state_fn=lambda _: "open")
    queue.record_attribution(rid, agent="chatgpt")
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
        "outcome": "FAILED", "reason": "merge_conflict", "head_sha": HEAD, "base_sha": FLOOR,
        "unmerged_entries": 3}, PR)
    record_dispatch_provenance(queue, "conflict", agent="script")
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


@pytest.mark.parametrize("kind", ["review", "test"])
def test_independent_root_can_invalidate_approval_before_first_admission(crew, kind):
    queue, _, _ = crew
    approved(queue)
    queue.enqueue(task("independent", kind, reviewed_sha=HEAD, allow_duplicate_review=True))
    if kind == "review":
        finish(queue, "independent", "request_changes")
    else:
        queue.submit_result("independent", TaskResult(
            "independent", "failed", "suite failed", pr_number=PR,
            error_info={"kind": "test_failure"}))
    conflict(crew)
    assert not admissions(queue)
    assert "fix_budget_exhausted" in queue.get_task_context("conflict")["cascade_outcome"]


def test_missing_unmerged_evidence_does_not_spend_floor(crew):
    queue, _, _ = crew
    approved(queue)
    conflict(crew, unmerged_entries=None)
    assert not admissions(queue)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, timeout=10).stdout.strip()


@pytest.fixture
def upstream(crew, tmp_path, monkeypatch, request):
    whitespace = getattr(request, "param", None)
    queue, _, head = crew
    monkeypatch.setattr(server, "_is_ancestor", IS_ANCESTOR)
    monkeypatch.setattr(script_tester, "integration_test_task", lambda *a: True)
    monkeypatch.setattr(github, "post_review_comment", lambda **kwargs: True)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)
    monkeypatch.setattr(github, "post_pr_comment", lambda *a, **k: True)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "Fixture")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "init", "-q", "--bare", "origin.git")
    git(tmp_path, "remote", "add", "origin", str(tmp_path / "origin.git"))

    def commit(flags):
        (tmp_path / "flags").write_text(flags + "\n")
        git(tmp_path, "add", "flags")
        git(tmp_path, "commit", "-qm", flags)
        return git(tmp_path, "rev-parse", "HEAD")

    base = commit("A")
    branch = task("root").branch
    git(tmp_path, "checkout", "-qb", branch)
    if whitespace:
        (tmp_path / "label.py").write_text("label='New York'\n")
        git(tmp_path, "add", "label.py")
        if whitespace == "squash":
            git(tmp_path, "commit", "-qm", "Add label")
    head[0] = commit("A,B")
    git(tmp_path, "push", "-q", "origin", branch, f"HEAD:refs/pull/{PR}/head")
    git(tmp_path, "checkout", "-q", "main")
    floor = commit("A " if whitespace else "A,C")
    git(tmp_path, "push", "-q", "origin", "main")
    approved(queue, sha=head[0], tested=head[0], base=base)
    return floor, branch, commit


def run_squash(crew, tmp_path):
    queue, client, _ = crew
    result = script_tester.execute_test_task(
        queue.get_task("conflict"), repo=str(tmp_path), state={}, cache_dir=str(tmp_path / "cache"))
    record_dispatch_provenance(queue, "conflict", agent="script")
    response = client.post("/tasks/conflict/result", json=asdict(result))
    assert response.status_code == 200, response.text
    return result


@pytest.mark.parametrize("exit_code", [128, 1])
def test_squash_error_without_conflict_is_setup_failure(crew, upstream, tmp_path, monkeypatch, exit_code):
    real = script_tester._git

    def failed(repo, *args, **kwargs):
        if args[0] == "merge":
            return subprocess.CompletedProcess(args, exit_code, "", "Unable to create index.lock")
        return real(repo, *args, **kwargs)

    monkeypatch.setattr(script_tester, "_git", failed)
    result = run_squash(crew, tmp_path)
    assert not admissions(crew[0])
    assert result.error_info["script_test"]["outcome"] == "SETUP_ERROR"


def resolution(crew, upstream, tmp_path, *, flags="A,C,B", unrelated=False):
    queue, _, head = crew
    floor, branch, commit = upstream
    result = run_squash(crew, tmp_path)
    assert result.error_info["reason"] == "script_test_merge_conflict"
    assert result.error_info["script_test"]["unmerged_entries"] == 3
    event, = admissions(queue)
    rid = event["admitted_task_id"]
    assert queue.get_task_context(rid)["conflict_rebase_admission_id"] == event["event_id"]
    git(tmp_path, "checkout", "-qb", "resolved", floor)
    if unrelated:
        (tmp_path / "other").write_text("extra change")
        git(tmp_path, "add", "other")
    if flags == "A,B":
        (tmp_path / "label.py").write_text("label='NewYork'\n")
        git(tmp_path, "add", "label.py")
    head[0] = commit(flags)
    git(tmp_path, "push", "-q", "--force", "origin", f"HEAD:refs/heads/{branch}")
    record_dispatch_provenance(queue, rid, agent="codex")
    queue.record_attribution(rid, agent="codex")
    return TaskResult(rid, "completed", "resolved", pr_number=PR, branch=branch, commit=head[0])


@pytest.mark.parametrize("verdict", ["approve", "request_changes", "self_approve"])
def test_changed_hunk_reaches_review_via_result_endpoint(crew, upstream, tmp_path, verdict):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path,
                        flags="A,C,wrong" if verdict == "request_changes" else "A,C,B")
    rid = report.task_id
    response = client.post(f"/tasks/{rid}/result", json=asdict(report))
    assert response.status_code == 200 and not response.json().get("held"), response.text
    review_id = f"review-{rid}-r3"
    assert queue.get_task_context(review_id)["reviewed_sha"] == head[0]
    assert "candidate" in queue.get_task_context(rid)["result_artifact"]["detail"]
    agent = "codex" if verdict == "self_approve" else "chatgpt"
    queue.record_attribution(review_id, agent=agent)
    record_dispatch_provenance(queue, review_id, agent=agent)
    reply = TaskResult(review_id, "completed", "Compared the flags resolution with both original sides.",
                       pr_number=PR, verdict="approve" if verdict == "self_approve" else verdict,
                       findings=["HIGH flags:1 - behaviour changed"] if verdict == "request_changes" else [])
    response = client.post(f"/tasks/{review_id}/result", json=asdict(reply))
    assert response.status_code == 200, response.text
    if verdict == "approve":
        ctx = queue.get_task_context(f"test-{review_id}")
        assert ctx["reviewed_sha"] == head[0]
        assert ctx["conflict_rebase_admission_id"] == admissions(queue)[0]["event_id"]
    else:
        assert queue.get_task(f"test-{review_id}") is None
        reason = "fix_grant_exhausted" if verdict == "request_changes" else "conflict_resolution_unverified"
        assert reason in queue.get_task_context(review_id)["cascade_outcome"]


@pytest.mark.parametrize("moved", [False, True])
def test_stopped_resolution_rechecks_push_before_replay(crew, upstream, tmp_path, moved):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    epoch = queue.set_stop_epoch(True)
    response = client.post(f"/tasks/{rid}/result", json=asdict(report))
    assert response.json()["suppressed_by_pause"]
    review_id = f"review-{rid}-r3"
    assert queue.get_task(review_id) is None
    if moved:
        head[0] = REBASED
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    replay = client.post("/admin/replay-suppressed").json()
    assert replay["replayed"] == ([] if moved else [rid])
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    if moved:
        assert queue.get_task(review_id) is None
        assert queue.outbox_get(rid)["state"] == "expired"
    else:
        assert queue.get_task_context(review_id)["reviewed_sha"] == report.commit
    assert len(admissions(queue)) == 1


@pytest.mark.parametrize("tamper", ["event", "source", "floor", "unrelated", "head", "branch", "pr"])
def test_resolution_requires_exact_admission_and_clean_paths(crew, upstream, tmp_path, tamper):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path, unrelated=tamper == "unrelated")
    rid = report.task_id
    if tamper in ("event", "source", "floor"):
        key = {"event": "conflict_rebase_admission_id", "source": "rebase_source_sha",
               "floor": "rebase_onto_sha"}[tamper]
        queue.merge_task_context(rid, {key: -1 if tamper == "event" else OLD})
    if tamper == "head":
        head[0] = REBASED
    if tamper == "branch":
        report.branch = "other"
    if tamper == "pr":
        report.pr_number = PR + 1
    response = client.post(f"/tasks/{rid}/result", json=asdict(report))
    assert response.status_code == 200 and response.json().get("held"), response.text
    assert queue.get_task(f"review-{rid}-r3") is None


def post_result(client, report):
    response = client.post(f"/tasks/{report.task_id}/result", json=asdict(report))
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("upstream", ["single", "squash"], indirect=True)
def test_patch_equivalent_edit_on_clean_path_held(crew, upstream, tmp_path):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path, flags="A,B")
    event, = admissions(queue)
    old, source, floor = event["review_base_sha"], event["head_sha"], event["base_sha"]
    before = pipeline._patch_ids(str(tmp_path), f"{old}..{source}")
    after = pipeline._patch_ids(str(tmp_path), f"{floor}..{report.commit}")
    assert before == after or (len(before) > len(after) and
        pipeline._diff_patch_id(str(tmp_path), old, source) ==
        pipeline._diff_patch_id(str(tmp_path), floor, report.commit))
    response = post_result(client, report)
    assert response.get("held") == "no_artifact"
    assert "clean squash" in response["detail"]
    assert queue.get_task(f"review-{report.task_id}-r3") is None


@pytest.mark.parametrize("kind", ["review", "test"])
@pytest.mark.parametrize("linked", [True, False])
def test_missing_repo_cannot_hide_conflicting_evidence(crew, upstream, tmp_path, kind, linked):
    queue, _, head = crew
    other = task("other", kind, reviewed_sha=head[0], allow_duplicate_review=True)
    other.context.pop("repo")
    if linked:
        other.context["prev_task_id"] = "last"
    queue.enqueue(other)
    if kind == "review":
        finish(queue, "other", "request_changes")
    else:
        queue.submit_result("other", TaskResult("other", "failed", "failed suite", pr_number=PR))
    run_squash(crew, tmp_path)
    assert not admissions(queue)
    assert "fix_budget_exhausted" in queue.get_task_context("conflict")["cascade_outcome"]


def approve_resolution(queue, client, review_id):
    queue.record_attribution(review_id, agent="chatgpt")
    record_dispatch_provenance(queue, review_id, agent="chatgpt")
    post_result(client, TaskResult(review_id, "completed", "Compared every resolved hunk with both original sides.",
                                   verdict="approve", pr_number=PR))


@pytest.mark.parametrize("kind", ["review", "test"])
@pytest.mark.parametrize("status", ["pending", "in_progress", "completed", "same_id"])
def test_unbound_duplicate_is_held(crew, upstream, tmp_path, kind, status):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path)
    review_id = f"review-{report.task_id}-r3"
    if kind == "test":
        post_result(client, report)
    expected = review_id if kind == "review" else f"test-{review_id}"
    other = expected if status == "same_id" else "standing"
    queue.enqueue(task(other, kind, reviewed_sha=head[0], test_scope="targeted"))
    if status == "in_progress":
        with queue._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            assert queue.claim_through_gate(conn, other)[0]
    elif status == "completed":
        finish(queue, other, "approve" if kind == "review" else None)
    if kind == "review":
        post_result(client, report)
    else:
        approve_resolution(queue, client, review_id)
    parent = report.task_id if kind == "review" else review_id
    assert "conflict_resolution" in queue.get_task_context(parent).get("cascade_outcome", "")
    assert "prev_task_id" not in queue.get_task_context(other)
    if expected != other:
        assert queue.get_task(expected) is None
    if kind == "review" and status == "pending":
        approve_resolution(queue, client, other)
        assert queue.get_task(f"test-{other}") is None


def test_resolution_review_moved_head_cannot_requeue_unbound(crew, upstream, tmp_path):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path)
    post_result(client, report)
    head[0] = REBASED
    review_id = f"review-{report.task_id}-r3"
    approve_resolution(queue, client, review_id)
    assert queue.get_task(pipeline.stale_review_task_id(PR, REBASED)) is None
    assert "conflict_resolution" in queue.get_task_context(review_id)["cascade_outcome"]


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_resume_before_result_transaction_preserves_verification_debt(
        crew, upstream, tmp_path, monkeypatch, transport):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path, unrelated=True)
    rid = report.task_id
    epoch = queue.set_stop_epoch(True)
    submit = TaskQueue.submit_result

    def resume_then_submit(self, *args, **kwargs):
        assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
        return submit(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "submit_result", resume_then_submit)
        if transport == "http":
            response = post_result(client, report)
        else:
            from agent_crew.mcp_server import build_mcp_server
            tool = build_mcp_server(queue.db_path)._tool_manager._tools["submit_result"].fn
            response = tool(task_id=rid, summary=report.summary, branch=report.branch,
                            commit=report.commit, pr_number=PR)
    assert queue.outbox_get(rid)["state"] == "pending"
    assert response["cascade_suppressed"]
    assert queue.get_task(f"review-{rid}-r3") is None
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get(rid)["state"] == "expired"
    assert queue.get_task(f"review-{rid}-r3") is None


@pytest.mark.parametrize("failure", ["head", "base", "fetch", "verifier"])
def test_resolution_unknown_retries_once(crew, upstream, tmp_path, monkeypatch, failure):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    epoch = queue.set_stop_epoch(True)
    assert post_result(client, report)["suppressed_by_pause"]
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    with monkeypatch.context() as patch:
        if failure == "head":
            patch.setattr(github, "pr_head_sha", lambda *a, **k: "")
        elif failure == "base":
            patch.setattr(script_tester, "pr_base_branch", lambda *a, **k: "")
        elif failure == "fetch":
            patch.setattr(pipeline, "_git", lambda *a, **k: subprocess.CompletedProcess(a, 128))
        else:
            def unavailable(*args):
                raise TimeoutError()
            patch.setattr(pipeline, "_resolution_candidate", unavailable)
        assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    row = queue.outbox_get(rid)
    assert row["state"] == "pending" and not row["lease_owner"]
    assert queue.get_task(f"review-{rid}-r3") is None
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [rid]
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.get_task_context(f"review-{rid}-r3")["reviewed_sha"] == report.commit
    assert len(admissions(queue)) == 1


@pytest.mark.parametrize("kind", ["review", "test"])
@pytest.mark.parametrize("moved", [True, False])
def test_resolution_preparation_never_retargets_or_adopts(crew, upstream, tmp_path, kind, moved):
    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    target = review_id
    if kind == "test":
        approve_resolution(queue, client, review_id)
        target = f"test-{review_id}"
    if not moved:
        queue.enqueue(task("standing", kind, reviewed_sha=head[0], allow_duplicate_review=True))
        finish(queue, "standing", "approve" if kind == "review" else None)
    with queue._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        assert queue.claim_through_gate(conn, target)[0]
    assert not queue.record_prepared_review_base(target, {"reviewed_sha": REBASED if moved else head[0]})
    blocked = queue.get_task(target)
    assert blocked.status == "blocked" and blocked.context["reviewed_sha"] == report.commit
    assert "conflict_resolution" in blocked.context["cascade_outcome"]
    assert "duplicate_review_survivor" not in blocked.context
    if not moved:
        assert "prev_task_id" not in queue.get_task_context("standing")


@pytest.mark.parametrize("scope", ["targeted", "full_suite"])
def test_only_verified_resolution_and_full_pass_can_be_reused(crew, upstream, tmp_path, scope):
    from agent_crew.conformance_gate import test_pass_for_head

    queue, client, head = crew
    report = resolution(crew, upstream, tmp_path)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    assert auto_enqueue_review(queue, report.task_id, result=report) == review_id
    approve_resolution(queue, client, review_id)
    test_id = f"test-{review_id}"
    assert auto_enqueue_test(queue, review_id) == test_id
    record_dispatch_provenance(queue, test_id, agent="script")
    queue.submit_result(test_id, script_tester.record_to_result(test_id, {
        "head_sha": head[0], "outcome": "PASSED", "effective_test_scope": scope}, PR))
    assert test_pass_for_head(queue, review_id, PR, head[0], head_only=True) == (scope == "full_suite")
    assert auto_enqueue_test(queue, review_id) == (test_id if scope == "full_suite" else None)


def test_verified_candidate_survives_postcommit_ref_write_failure(crew, upstream, tmp_path, monkeypatch):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    merge = TaskQueue.merge_task_context

    def fail_ref_write(self, task_id, fields):
        if task_id == report.task_id:
            raise OSError("ref metadata unavailable")
        return merge(self, task_id, fields)

    monkeypatch.setattr(TaskQueue, "merge_task_context", fail_ref_write)
    post_result(client, report)
    proof = queue.get_task_context(report.task_id)["result_artifact"]
    assert proof["commit"] == report.commit
    assert proof["conflict_rebase_admission_id"] == admissions(queue)[0]["event_id"]
    assert queue.get_task(f"review-{report.task_id}-r3")


def test_reclaimed_lease_cannot_publish_old_verification(crew, upstream, tmp_path, monkeypatch):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    epoch = queue.set_stop_epoch(True)
    assert post_result(client, report)["suppressed_by_pause"]
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    verify = server.check_rebase_artifact

    def reclaim(*args, **kwargs):
        checked = verify(*args, **kwargs)
        assert checked[0]
        assert queue.outbox_reopen(rid)
        assert queue.outbox_claim(rid, "next-owner")
        return checked

    monkeypatch.setattr(server, "check_rebase_artifact", reclaim)
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get(rid)["lease_owner"] == "next-owner"
    assert "result_artifact" not in queue.get_task_context(rid)
    assert queue.get_task(f"review-{rid}-r3") is None


def implement_ids(queue):
    with queue._connect() as conn:
        return {row[0] for row in conn.execute("SELECT task_id FROM tasks WHERE task_type='implement'")}


def recover_to_one_full_test(crew, report, implements):
    """After recovery: one admission, one bound review, one test, no new implement."""
    queue, client, _ = crew
    review_id = f"review-{report.task_id}-r3"
    assert queue.get_task_context(review_id)["reviewed_sha"] == report.commit
    approve_resolution(queue, client, review_id)
    test = queue.get_task(f"test-{review_id}")
    assert test is not None and test.context["reviewed_sha"] == report.commit
    assert test.context.get("test_scope") != "targeted"
    with queue._connect() as conn:
        reviews, tests = (conn.execute(
            "SELECT count(*) FROM tasks WHERE task_type=? AND json_extract(context,'$.reviewed_sha')=?",
            (kind, report.commit)).fetchone()[0] for kind in ("review", "test"))
    assert (reviews, tests) == (1, 1)
    assert len(admissions(queue)) == 1
    assert implement_ids(queue) == implements


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_active_lookup_loss_keeps_resolution_pending(crew, upstream, tmp_path, monkeypatch, transport):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    implements = implement_ids(queue)
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", lambda *a, **k: "")
        if transport == "http":
            response = post_result(client, report)
        else:
            from agent_crew.mcp_server import build_mcp_server
            patch.chdir(tmp_path)
            tool = build_mcp_server(queue.db_path)._tool_manager._tools["submit_result"].fn
            response = tool(task_id=rid, summary=report.summary, branch=report.branch,
                            commit=report.commit, pr_number=PR)
        assert not response.get("held") and response["cascade_suppressed"], response
        assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    stored = queue.get_task(rid)
    assert stored.status == "completed" and "result_artifact" not in stored.context
    row = queue.outbox_get(rid)
    assert row["state"] == "pending" and not row["lease_owner"]
    assert queue.get_task(f"review-{rid}-r3") is None
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [rid]
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    recover_to_one_full_test(crew, report, implements)


def test_second_replay_lookup_failure_defers_under_age_bound(crew, upstream, tmp_path, monkeypatch):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    implements = implement_ids(queue)
    epoch = queue.set_stop_epoch(True)
    assert post_result(client, report)["suppressed_by_pause"]
    assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    with monkeypatch.context() as patch:
        # Preflight answers open; the cascade's own lookup after verification fails.
        patch.setattr(github, "pr_state", lambda *a, **k: "open" if "timeout" in k else None)
        for _ in range(2):
            replay = client.post("/admin/replay-suppressed").json()
            assert replay["replayed"] == [] and replay["pending_remaining"] == 1
    row = queue.outbox_get(rid)
    assert row["state"] == "pending" and not row["lease_owner"]
    assert queue.get_task(f"review-{rid}-r3") is None
    ctx = queue.get_task_context(rid)
    assert "pr_unknown" not in ctx.get("cascade_outcome", "")
    events = [e["event"] for e in queue.get_exec_state(rid)["events"]]
    assert "conflict_resolution_deferred" in events and "rebase_replay_refused" not in events
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [rid]
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    recover_to_one_full_test(crew, report, implements)


def test_deferred_resolution_still_expires_at_age_bound(crew, upstream, tmp_path, monkeypatch):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_state", lambda *a, **k: "open" if "timeout" in k else None)
        post_result(client, report)
    assert queue.outbox_get(rid)["state"] == "pending"
    monkeypatch.setenv("AGENT_CREW_OUTBOX_REPLAY_MAX_AGE_S", "0.000001")
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get(rid)["state"] == "expired"
    assert queue.get_task(f"review-{rid}-r3") is None


def test_pretest_head_lookup_loss_defers_the_full_test(crew, upstream, tmp_path, monkeypatch):
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    implements = implement_ids(queue)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    live = github.pr_head_sha

    def lost_in_pretest_lookup(*args, **kwargs):
        # Only the fresh lookup before the test; the #304 gate still answers.
        caller = sys._getframe(1).f_code.co_name
        return "" if caller == "independent_review_for_head" else live(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", lost_in_pretest_lookup)
        approve_resolution(queue, client, review_id)
        assert queue.get_task(f"test-{review_id}") is None
        assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    assert queue.outbox_get(review_id)["state"] == "pending"
    assert "conflict_resolution" not in queue.get_task_context(review_id).get("cascade_outcome", "")
    assert client.post("/admin/replay-suppressed").json()["replayed"] == [review_id]
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    test = queue.get_task(f"test-{review_id}")
    assert test is not None and test.context["reviewed_sha"] == report.commit
    assert len(admissions(queue)) == 1 and implement_ids(queue) == implements


def _assert_one_full_test(queue, review_id, commit, implements):
    test = queue.get_task(f"test-{review_id}")
    assert test is not None and test.context["reviewed_sha"] == commit
    assert test.context.get("test_scope") != "targeted"
    with queue._connect() as conn:
        reviews, tests = (conn.execute(
            "SELECT count(*) FROM tasks WHERE task_type=? AND json_extract(context,'$.reviewed_sha')=?",
            (kind, commit)).fetchone()[0] for kind in ("review", "test"))
    assert (reviews, tests) == (1, 1)
    assert len(admissions(queue)) == 1
    assert implement_ids(queue) == implements


@pytest.mark.parametrize("miss", ["publication", "independent", "pr_state"])
def test_review_test_replay_succeeds_under_cea_receipt_consumed_enforcement(
        tmp_db, tmp_path, monkeypatch, miss):
    """Finding 1: replay owed full test without resubmitting the review or reusing its consumed receipt."""
    import types
    from agent_crew.cea import signed_receipt, wiring
    from tests.unit.test_no_artifact_missing_ref import WIRED

    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "3")
    monkeypatch.setenv("AGENT_CREW_AUTO_REBASE_ON_CONFLICT", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "test")
    monkeypatch.setenv("AGENT_CREW_CEA_ENFORCE_CODES", "RECEIPT_CONSUMED")
    original_init = TaskQueue.__init__

    def queue_init(self, db_path, **kwargs):
        kwargs["cea_providers"] = dict(WIRED)
        original_init(self, db_path, **kwargs)

    monkeypatch.setattr(TaskQueue, "__init__", queue_init)
    monkeypatch.setattr(wiring, "install_from_env", lambda *a, **k: types.SimpleNamespace(
        providers=dict(WIRED), authority=None, mode="enforce", statuses=()))
    monkeypatch.setattr(signed_receipt, "load_public", lambda *_: object())
    monkeypatch.setattr(signed_receipt, "verify", lambda *_a, task_id, **_k: (True, task_id))

    head = [HEAD]
    monkeypatch.setattr(github, "pr_state", lambda *a, **k: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: head[0])
    monkeypatch.setattr(script_tester, "pr_base_branch", lambda *a, **k: "main")
    monkeypatch.setattr(script_tester, "integration_test_task", lambda *a: True)
    comments = []
    monkeypatch.setattr(github, "post_review_comment", lambda **k: comments.append(k) or True)
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **k: False)
    monkeypatch.setattr(github, "post_pr_comment", lambda *a, **k: True)
    (tmp_path / ".git").mkdir()
    app = server.create_app(tmp_db, project="agent_crew", pane_map={}, identity_required=False,
                            worktree_map={"tester": str(tmp_path)},
                            watchdog_disabled=True, anomaly_disabled=True,
                            coordinator_notify_fn=lambda message: True)
    queue = TaskQueue(tmp_db)
    with TestClient(app) as client:
        crew_tuple = (queue, client, head)
        git(tmp_path, "init", "-q", "-b", "main")
        git(tmp_path, "config", "user.name", "Fixture")
        git(tmp_path, "config", "user.email", "test@example.invalid")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(tmp_path, "remote", "add", "origin", str(tmp_path / "origin.git"))

        def commit_file(flags):
            (tmp_path / "flags").write_text(flags + "\n")
            git(tmp_path, "add", "flags")
            git(tmp_path, "commit", "-qm", flags)
            return git(tmp_path, "rev-parse", "HEAD")

        base = commit_file("A")
        branch = task("root").branch
        git(tmp_path, "checkout", "-qb", branch)
        head[0] = commit_file("A,B")
        git(tmp_path, "push", "-q", "origin", branch, f"HEAD:refs/pull/{PR}/head")
        git(tmp_path, "checkout", "-q", "main")
        floor = commit_file("A,C")
        git(tmp_path, "push", "-q", "origin", "main")
        approved(queue, sha=head[0], tested=head[0], base=base)
        report = resolution(crew_tuple, (floor, branch, commit_file), tmp_path)
        implements = implement_ids(queue)

        post_result(client, report)
        review_id = f"review-{report.task_id}-r3"
        review_task = queue.get_task(review_id)
        assert review_task is not None
        reviewer = (review_task.context.get("agent_override")
                    or review_task.context.get("reviewer_agent") or "claude")
        claim = client.get("/tasks/next", params={"role": "reviewer", "agent": reviewer})
        assert claim.status_code == 200 and claim.json() and claim.json()["task_id"] == review_id
        queue.record_attribution(review_id, agent=reviewer)
        nonce = claim.json()["dispatch_nonce"]
        start = client.post(f"/tasks/{review_id}/start",
                            json={"nonce": nonce, "presenter": reviewer})
        assert start.status_code == 200 and start.json()["go"] is True

        live_head = github.pr_head_sha
        live_state = github.pr_state

        def fail_lookup(*args, **kwargs):
            caller = sys._getframe(1).f_code.co_name
            if miss == "publication":
                return ""
            if miss == "independent":
                return "" if caller == "independent_review_for_head" else live_head(*args, **kwargs)
            return live_head(*args, **kwargs)

        review_body = {
            "task_id": review_id,
            "status": "completed",
            "summary": "Compared every resolved hunk with both original sides.",
            "verdict": "approve",
            "pr_number": PR,
            "executor_binding": {"nonce": nonce, "presenter": reviewer},
        }
        with monkeypatch.context() as patch:
            if miss in ("publication", "independent"):
                patch.setattr(github, "pr_head_sha", fail_lookup)
            else:
                patch.setattr(github, "pr_state", lambda *a, **k: "open" if "timeout" in k else None)
            resp = client.post(f"/tasks/{review_id}/result", json=review_body)
            assert resp.status_code == 200, resp.text
            assert queue.get_task(f"test-{review_id}") is None
            assert queue.outbox_get(review_id)["state"] == "pending"
            # Proves CEA RECEIPT_CONSUMED enforcement is genuinely active on review replay re-submit.
            from agent_crew.queue import AdmissionRefused
            with pytest.raises(AdmissionRefused, match="RECEIPT_CONSUMED"):
                queue.submit_result(
                    review_id,
                    TaskResult(review_id, "completed",
                               "Compared every resolved hunk with both original sides.",
                               verdict="approve", pr_number=PR),
                    allow_review_replay=True, validate_review=False,
                )
            assert client.post("/admin/replay-suppressed").json()["replayed"] == []

        comments_before_replay = len(comments)
        result_events_before = [
            e for e in queue.get_exec_state(review_id)["events"] if e["event"] == "result"
        ]
        assert len(result_events_before) == 1

        # Also prove the receipt is in CONSUMED state right before replay.
        with queue._connect() as conn:
            _, rcpt = queue._cea_receipt_for_task_on(conn, review_id)
        assert rcpt is not None and rcpt["state"] == "CONSUMED"

        monkeypatch.setattr(github, "pr_head_sha", live_head)
        monkeypatch.setattr(github, "pr_state", live_state)
        replay = client.post("/admin/replay-suppressed").json()
        assert replay["replayed"] == [review_id] and replay["pending_remaining"] == 0
        assert client.post("/admin/replay-suppressed").json()["replayed"] == []
        assert len(comments) == comments_before_replay
        result_events_after = [
            e for e in queue.get_exec_state(review_id)["events"] if e["event"] == "result"
        ]
        assert len(result_events_after) == 1
        _assert_one_full_test(queue, review_id, report.commit, implements)


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_review_publication_unknown_defers_full_test_on_both_transports(
        crew, upstream, tmp_path, monkeypatch, transport):
    """Finding 2A: #304 lookup miss retains retry debt on HTTP and MCP instead of applying with no test."""
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    implements = implement_ids(queue)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    queue.record_attribution(review_id, agent="chatgpt")
    record_dispatch_provenance(queue, review_id, agent="chatgpt")
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", lambda *a, **k: "")
        if transport == "http":
            post_result(client, TaskResult(
                review_id, "completed", "Compared every resolved hunk with both original sides.",
                verdict="approve", pr_number=PR))
        else:
            from agent_crew.mcp_server import build_mcp_server
            patch.chdir(tmp_path)
            tool = build_mcp_server(queue.db_path)._tool_manager._tools["submit_result"].fn
            tool(task_id=review_id, summary="Compared every resolved hunk with both original sides.",
                 verdict="approve", pr_number=PR)
        assert queue.get_task(f"test-{review_id}") is None
        row = queue.outbox_get(review_id)
        assert row["state"] == "pending" and not row["lease_owner"]
        replay = client.post("/admin/replay-suppressed").json()
        assert replay["replayed"] == [] and replay["pending_remaining"] == 1
    replay = client.post("/admin/replay-suppressed").json()
    assert replay["replayed"] == [review_id] and replay["pending_remaining"] == 0
    assert queue.outbox_get(review_id)["state"] == "applied"
    assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    _assert_one_full_test(queue, review_id, report.commit, implements)


@pytest.mark.parametrize("stage", ["live", "replay"])
def test_pretest_pr_state_unknown_defers_full_test(crew, upstream, tmp_path, monkeypatch, stage):
    """Finding 2B: unavailable PR state in auto_enqueue_test defers instead of recording pr_unknown/applied."""
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    implements = implement_ids(queue)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    if stage == "replay":
        epoch = queue.set_stop_epoch(True)
        approve_resolution(queue, client, review_id)
        assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_state", lambda *a, **k: "open" if "timeout" in k else None)
        if stage == "live":
            approve_resolution(queue, client, review_id)
        for _ in range(2):
            replay = client.post("/admin/replay-suppressed").json()
            assert replay["replayed"] == [] and replay["pending_remaining"] == 1
    row = queue.outbox_get(review_id)
    assert row["state"] == "pending" and not row["lease_owner"]
    assert queue.get_task(f"test-{review_id}") is None
    assert "pr_unknown" not in queue.get_task_context(review_id).get("cascade_outcome", "")
    replay = client.post("/admin/replay-suppressed").json()
    assert replay["replayed"] == [review_id] and replay["pending_remaining"] == 0
    assert queue.outbox_get(review_id)["state"] == "applied"
    _assert_one_full_test(queue, review_id, report.commit, implements)


def test_pretest_closed_pr_still_refuses_without_deferral(crew, upstream, tmp_path, monkeypatch):
    """Finding 2B negative: a confirmed closed PR stays refused, not deferred."""
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    post_result(client, report)
    review_id = f"review-{report.task_id}-r3"
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_state", lambda *a, **k: "closed")
        patch.setattr(github, "get_pr_closure_actor", lambda *a, **k: "owner")
        approve_resolution(queue, client, review_id)
    assert queue.get_task(f"test-{review_id}") is None
    assert queue.outbox_get(review_id)["state"] != "pending"
    assert "pr_closed" in queue.get_task_context(review_id).get("cascade_outcome", "")


def test_existing_matching_completed_review_defers_on_missing_head_not_duplicate(
        crew, upstream, tmp_path, monkeypatch):
    """Finding 2C: transient head miss on matching completed review defers instead of labeling duplicate."""
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    implements = implement_ids(queue)
    post_result(client, report)
    review_id = f"review-{rid}-r3"
    approve_resolution(queue, client, review_id)
    live_head = github.pr_head_sha

    def miss_in_independent_check(*args, **kwargs):
        caller = sys._getframe(1).f_code.co_name
        return "" if caller == "independent_review_for_head" else live_head(*args, **kwargs)

    # Direct check while rid outbox is applied: _existing_successor defers on PR_HEAD_UNAVAILABLE.
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", lambda *a, **k: "")
        outcome = auto_enqueue_review(queue, rid, pr_number=PR, result=report)
        assert isinstance(outcome, pipeline.SuccessorDeferred)
        assert "conflict_resolution_duplicate" not in queue.get_task_context(rid).get("cascade_outcome", "")
    # Full replay path: check_rebase_artifact passes, then _existing_successor hits PR_HEAD_UNAVAILABLE.
    assert queue.outbox_reopen(rid)
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", miss_in_independent_check)
        replay = client.post("/admin/replay-suppressed").json()
        assert replay["replayed"] == [] and replay["pending_remaining"] == 1
    assert queue.outbox_get(rid)["state"] == "pending"
    assert "conflict_resolution_duplicate" not in queue.get_task_context(rid).get("cascade_outcome", "")
    # Once GitHub recovers, replay verifies the existing review and marks applied.
    replay = client.post("/admin/replay-suppressed").json()
    assert replay["replayed"] == [rid] and replay["pending_remaining"] == 0
    assert queue.outbox_get(rid)["state"] == "applied"
    _assert_one_full_test(queue, review_id, report.commit, implements)
    # An unrelated duplicate review is still held, not deferred, even when head is unavailable.
    with monkeypatch.context() as patch:
        patch.setattr(github, "pr_head_sha", lambda *a, **k: "")
        unrelated = task("standing-unrelated", "review", reviewed_sha=report.commit,
                         allow_duplicate_review=True)
        queue.enqueue(unrelated)
        requested = queue.get_task(review_id)
        assert pipeline._existing_successor(queue, requested, "standing-unrelated", None) is None
    assert "conflict_resolution_duplicate" in queue.get_task_context(rid).get("cascade_outcome", "")


@pytest.mark.parametrize("stage", ["rebase_review", "review_test"])
def test_reclaimed_lease_during_post_verification_lookup_is_not_erased(
        crew, upstream, tmp_path, monkeypatch, stage):
    """Finding 3: slow replay worker hitting deferral after reclaim must not erase replacement lease."""
    queue, client, _ = crew
    report = resolution(crew, upstream, tmp_path)
    rid = report.task_id
    if stage == "rebase_review":
        epoch = queue.set_stop_epoch(True)
        assert post_result(client, report)["suppressed_by_pause"]
        assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
        target = rid
        reclaimed = [False]

        def slow_pr_state(*args, **kwargs):
            if "timeout" in kwargs:
                return "open"
            # Reclaim occurs during the lookup AFTER outbox_record_rebase_verification.
            assert "result_artifact" in queue.get_task_context(rid)
            if not reclaimed[0]:
                reclaimed[0] = True
                assert queue.outbox_reopen(rid)
                assert queue.outbox_claim(rid, "next-owner")
            return None

        with monkeypatch.context() as patch:
            patch.setattr(github, "pr_state", slow_pr_state)
            assert client.post("/admin/replay-suppressed").json()["replayed"] == []
    else:
        post_result(client, report)
        review_id = f"review-{rid}-r3"
        target = review_id
        epoch = queue.set_stop_epoch(True)
        approve_resolution(queue, client, review_id)
        assert queue.resume_stop(generation=epoch + 1, who="owner:test", decision_id="D-51-9")["resumed"]
        live_head = github.pr_head_sha
        reclaimed = [False]

        def slow_pretest_head(*args, **kwargs):
            caller = sys._getframe(1).f_code.co_name
            if caller != "independent_review_for_head":
                return live_head(*args, **kwargs)
            if not reclaimed[0]:
                reclaimed[0] = True
                assert queue.outbox_reopen(review_id)
                assert queue.outbox_claim(review_id, "next-owner")
            return ""

        with monkeypatch.context() as patch:
            patch.setattr(github, "pr_head_sha", slow_pretest_head)
            assert client.post("/admin/replay-suppressed").json()["replayed"] == []

    row = queue.outbox_get(target)
    assert row["state"] == "replaying" and row["lease_owner"] == "next-owner"
    # Live reopen must also refuse to disturb an active replay lease.
    assert not queue.outbox_reopen_applied(target)
    row = queue.outbox_get(target)
    assert row["state"] == "replaying" and row["lease_owner"] == "next-owner"
