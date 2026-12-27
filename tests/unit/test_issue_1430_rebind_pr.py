"""#1430: audited PR-identity rebind for a needs_human PR-mismatch row.

Covers:
- Design-round PR-mismatch (row.pr_number=1434 != context.pr_number=1424,
  status=needs_human): corrective on PR #1434 is refused with
  conflicting_lineage_pr before rebind, and admitted after rebind with NO
  silent column edit on tasks.
- Replacement-root (#1420) PR-mismatch: fresh corrective slot on PR #1434
  is blocked before rebind and admitted after rebind without altering any
  other lineage counting.
- Refusal cases:
  1. Old PR is still open / merged / unverified -> typed refusal, no event.
  2. New PR head SHA != row's pushed commit (or unverified) -> typed refusal, no event.
  3. Row is not needs_human, not implement, has no PR mismatch, or has no
     verified pushed commit -> typed refusal, no event.
  4. Invalid/unauthorized authority or missing authority_grant -> typed refusal.
  5. Corrupt lineage_pr_rebound event fails closed.
- Lock discipline (#1194): GitHub lookups never execute inside BEGIN IMMEDIATE,
  concurrent row mutation fails closed, and idempotent re-calls perform zero
  GitHub lookups.
- HTTP route POST /lineages/{task_id}/rebind-pr end-to-end with POST /tasks
  admitting the corrective after rebind.
"""
from dataclasses import replace
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew import github
from agent_crew.cea.store import consumed_by_execute_start
from agent_crew.lineage_human_gate import (
    LINEAGE_PR_REBOUND_EVENT,
    LineageHumanGateError,
    _design_producer,
    design_route_binding,
    successor_pr_identity,
)
from agent_crew.pipeline import hold_mismatched_pr_result, no_artifact_result
from agent_crew.protocol import RESULT_COMMIT_CONTEXT_KEY, TaskResult
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    RCA,
    REPO,
    denied,
    design,
    extra,
    q,
    refuse,
    review,
    signed_queue,
    task,
    two_plain,
)
from tests.unit.test_issue_1194_lock_hold_r2 import begins, trace  # noqa: F401
from tests.unit.test_issue_1216_supersede_rca_gate import (
    ROOT_RCA,
    corrective,
    review_of,
    root,
    two_rounds_spent,
)
from tests.unit.test_issue_1339_design_corrective import (
    correction,
    dispatch_design,
)


OLD_PR = 1090
NEW_PR = 1434
CLOSED_AT = "2026-12-26T02:30:00Z"
PUSHED_SHA = "a" * 40
OTHER_SHA = "b" * 40
GRANT_REF = "alfred:c7884479725"


@pytest.fixture(autouse=True)
def offline_github(monkeypatch):
    monkeypatch.setattr(github, "pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: "")


def _closed_unmerged(closed_at=CLOSED_AT):
    return {"state": "closed", "merged": False, "closed_at": closed_at}


def _open_pr():
    return {"state": "open", "merged": False, "closed_at": None}


def _merged_pr(closed_at=CLOSED_AT):
    return {"state": "merged", "merged": True, "closed_at": closed_at}


def _pr_meta(head_sha=PUSHED_SHA, state="open"):
    return {"state": state, "head_sha": head_sha, "merged_at": None}


def _mock_github(monkeypatch, *, closures=None, metadata=None):
    calls = []
    closures = closures or {}
    metadata = metadata or {}

    def fake_closure(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append(("closure", repo, int(pr_number)))
        val = closures.get((repo, int(pr_number)), {"state": "unknown", "merged": None, "closed_at": None})
        if isinstance(val, Exception):
            raise val
        return val

    def fake_meta(pr_number, repo=None, timeout=20.0, cwd=None):
        calls.append(("meta", repo, int(pr_number)))
        val = metadata.get((repo, int(pr_number)), {"state": "unknown", "head_sha": "", "merged_at": None})
        if isinstance(val, Exception):
            raise val
        return val

    monkeypatch.setattr(github, "pr_closure_metadata", fake_closure)
    monkeypatch.setattr(github, "pr_landing_metadata", fake_meta)
    return calls


def _rebind_events(q, task_id=None):
    with q._connect() as conn:
        if task_id is None:
            rows = conn.execute(
                "SELECT event_id, task_id, at, fields FROM task_exec_events "
                "WHERE event=? ORDER BY event_id",
                (LINEAGE_PR_REBOUND_EVENT,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT event_id, task_id, at, fields FROM task_exec_events "
                "WHERE task_id=? AND event=? ORDER BY event_id",
                (task_id, LINEAGE_PR_REBOUND_EVENT),
            ).fetchall()
    return [(r["task_id"], json.loads(r["fields"])) for r in rows]


def _setup_design_mismatch(q, tmp_path, *, old_pr=OLD_PR, new_pr=NEW_PR, commit=PUSHED_SHA):
    """Build a design round held as needs_human (PR MISMATCH) + refused review on new_pr."""
    two_plain(q)
    req = design("third", "review3")
    assert req.context["pr_number"] == old_pr
    signed_queue(q, tmp_path).enqueue(req)
    nonce = dispatch_design(q, "claude")
    assert q.start_execution("third", nonce)["nonce_spent"]

    raw_result = TaskResult(
        task_id="third", status="completed", summary="opened replacement PR",
        pr_number=new_pr, commit=commit, branch="agent/third-new-pr",
    )
    held_result, mismatch = hold_mismatched_pr_result("third", raw_result, q.get_task("third").context)
    assert mismatch == (old_pr, new_pr)
    assert held_result.status == "needs_human"
    q.submit_result("third", held_result, nonce=nonce)
    q.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: commit})

    # Review runs on the newly opened PR and requests changes, exhausting the cap.
    q.enqueue(task("review4", "review", prev_task_id="third", pr_number=new_pr))
    q.submit_result(
        "review4",
        TaskResult(
            task_id="review4", status="completed", summary="review findings",
            pr_number=new_pr, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "review4")
    return q


def _setup_simple_mismatch(q, name="root-mm", *, old_pr=OLD_PR, new_pr=NEW_PR, commit=PUSHED_SHA,
                           status="needs_human", kind="implement", record_commit=True):
    q.enqueue(task(name, kind, pr_number=old_pr))
    raw = TaskResult(
        task_id=name,
        status="completed" if status == "needs_human" else status,
        summary="opened replacement PR",
        pr_number=new_pr, commit=commit if record_commit else "",
    )
    if status == "needs_human" and old_pr != new_pr:
        res, _ = hold_mismatched_pr_result(name, raw, q.get_task(name).context)
    else:
        res = replace(raw, status=status)
    q.submit_result(name, res)
    if record_commit and commit:
        q.merge_task_context(name, {RESULT_COMMIT_CONTEXT_KEY: commit})


# ── Core mismatch-then-replaced flow ─────────────────────────────────────────


def test_design_pr_mismatch_refused_before_rebind_admitted_after(q, tmp_path, monkeypatch):
    """PR-mismatch row poisons corrective with conflicting_lineage_pr until rebound;
    rebind writes one event with no tasks column edit and unblocks the corrective."""
    _setup_design_mismatch(q, tmp_path)

    # Before rebind: corrective on NEW_PR is refused conflicting_lineage_pr.
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")
    denied(q, correction(pr=OLD_PR), "conflicting_lineage_pr")

    # Failure case: old PR still open -> refused with typed code, no event written.
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _open_pr()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == f"rebind_old_pr_open:{OLD_PR}"
    assert _rebind_events(q, "third") == []
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")

    # Failure case: new PR head != pushed commit -> refused, no event written.
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(OTHER_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == f"rebind_new_pr_head_mismatch:{NEW_PR}"
    assert _rebind_events(q, "third") == []

    # Success: old PR closed unmerged and new PR head == row's pushed commit.
    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    res = q.rebind_lineage_pr(
        "third", authority="alfred", authority_grant=GRANT_REF,
        reason="PR #1090 closed as replaced by #1434",
    )
    assert res["task_id"] == "third"
    assert res["root_task_id"] == "root"
    assert res["rebound"] is True
    assert res["already_rebound"] is False
    assert res["before_pr_number"] == OLD_PR
    assert res["after_pr_number"] == NEW_PR
    assert res["pushed_commit"] == PUSHED_SHA
    assert res["new_pr_head_sha"] == PUSHED_SHA
    assert res["authority"] == "alfred"
    assert res["authority_grant"] == GRANT_REF
    assert calls == [("closure", REPO, OLD_PR), ("meta", REPO, NEW_PR)]

    # Exactly one event written; tasks table columns/context NOT silently edited.
    events = _rebind_events(q, "third")
    assert len(events) == 1
    assert events[0][0] == "third"
    assert events[0][1]["before_pr_number"] == OLD_PR
    assert events[0][1]["after_pr_number"] == NEW_PR
    assert events[0][1]["authority_grant"] == GRANT_REF

    stored = q.get_task("third")
    assert stored.status == "needs_human"
    assert stored.pr_number == NEW_PR
    assert stored.context["pr_number"] == OLD_PR

    # Idempotent: second call makes zero GitHub calls and writes no second event.
    calls.clear()
    res2 = q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert res2["rebound"] is False
    assert res2["already_rebound"] is True
    assert calls == []
    assert len(_rebind_events(q, "third")) == 1

    # Corrective on OLD_PR is still refused; corrective on NEW_PR is admitted with zero GH calls!
    denied(q, correction(pr=OLD_PR), "conflicting_lineage_pr")
    assert q.enqueue(correction(pr=NEW_PR)) == "corr"
    assert calls == []

    # No other lineage counting changes: a second corrective is still exhausted.
    review(q, "corr", "review5", pr_number=NEW_PR)
    refuse(q, "review5")
    denied(q, correction("again", "review5", "c555", pr=NEW_PR), "corrective_rounds_exhausted")


def test_replacement_root_pr_mismatch_rebound_restores_fresh_corrective_without_counting_drift(
    q, monkeypatch,
):
    """#1420 replacement root with PR mismatch (row.pr_number != context.pr_number)
    loses its fresh corrective allowance before rebind and recovers it after rebind,
    preserving inherited history and single-corrective cap."""
    two_rounds_spent(q)
    q.enqueue(corrective(model_escalation={"claude": "claude-fable-5-1"}))
    review(q, "corr", "review4")
    refuse(q, "review4")

    # Enqueue replacement root that erroneously carries OLD_PR in context, then opens NEW_PR.
    req = root(
        "r1", supersedes=OLD_PR, fix_round_grant=0,
        failure_rca={**ROOT_RCA, "superseded_pr": OLD_PR, "evidence_ref": "review4"},
    )
    q.enqueue(req)
    # Simulate context still carrying OLD_PR when implementer opened NEW_PR and was held.
    q.merge_task_context("r1", {"pr_number": OLD_PR, RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})
    raw_r1 = TaskResult(
        task_id="r1", status="completed",
        summary="opened replacement PR", pr_number=NEW_PR, commit=PUSHED_SHA,
    )
    held_r1, mismatch = hold_mismatched_pr_result("r1", raw_r1, q.get_task("r1").context)
    assert mismatch == (OLD_PR, NEW_PR)
    q.submit_result("r1", held_r1)
    q.enqueue(task("rev-r1", "review", prev_task_id="r1", pr_number=NEW_PR))
    q.submit_result(
        "rev-r1",
        TaskResult(
            task_id="rev-r1", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "rev-r1")

    corr_req = corrective(
        "r1-corr", "rev-r1", "c666", pr_number=NEW_PR,
        rca={"evidence_ref": "rev-r1"},
        model_escalation={"claude": "claude-fable-5-1"},
    )
    # Before rebind: PR conflict disqualifies fresh replacement cap -> corrective_rounds_exhausted.
    denied(q, corr_req, "corrective_rounds_exhausted")

    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    rebound = q.rebind_lineage_pr("r1", authority="alfred", authority_grant=GRANT_REF)
    assert rebound["rebound"] is True
    assert rebound["before_pr_number"] == OLD_PR
    assert rebound["after_pr_number"] == NEW_PR

    # After rebind: corrective on NEW_PR is admitted; inherited counts stay untouched.
    assert q.enqueue(corr_req) == "r1-corr"
    r1_ctx = q.get_task("r1").context
    assert r1_ctx["cap_inherited_from"]["extra_rounds"] == 3
    assert r1_ctx["cap_inherited_from"]["corrective_rounds"] == 1
    assert r1_ctx["pr_number"] == OLD_PR

    # Cap counting unchanged: second corrective is still refused.
    review_of(q, "r1-corr", "rev-r1-2", NEW_PR)
    refuse(q, "rev-r1-2")
    denied(
        q,
        corrective(
            "r1-corr-2", "rev-r1-2", "c777", pr_number=NEW_PR,
            rca={"evidence_ref": "rev-r1-2"},
            model_escalation={"claude": "claude-fable-5-1"},
        ),
        "corrective_rounds_exhausted",
    )


# ── Refusal & edge cases ─────────────────────────────────────────────────────


@pytest.mark.parametrize("status", ["completed", "failed", "pending"])
def test_rebind_refuses_non_needs_human_row(q, monkeypatch, status):
    if status == "pending":
        q.enqueue(task("not-nh", pr_number=OLD_PR))
    else:
        _setup_simple_mismatch(q, "not-nh", status=status)
    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("not-nh", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_not_needs_human"
    assert calls == []
    assert _rebind_events(q, "not-nh") == []


def test_rebind_refuses_row_without_pr_mismatch(q, monkeypatch):
    _setup_simple_mismatch(q, "same-pr", old_pr=OLD_PR, new_pr=OLD_PR, status="needs_human")
    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, OLD_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("same-pr", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_no_pr_mismatch"
    assert calls == []
    assert _rebind_events(q, "same-pr") == []


def test_rebind_refuses_non_implement_row(q, monkeypatch):
    _setup_simple_mismatch(q, "rev-mm", kind="review", status="needs_human")
    calls = _mock_github(monkeypatch)
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("rev-mm", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_not_implement"
    assert calls == []


def test_rebind_refuses_missing_or_conflicting_pushed_commit(q, monkeypatch):
    _setup_simple_mismatch(q, "no-sha", record_commit=False)
    calls = _mock_github(monkeypatch)
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("no-sha", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"
    assert calls == []

    # Conflicting result_commit vs outbox commit also fails closed.
    _setup_simple_mismatch(q, "bad-sha", commit=PUSHED_SHA)
    q.merge_task_context("bad-sha", {RESULT_COMMIT_CONTEXT_KEY: OTHER_SHA})
    with pytest.raises(LineageHumanGateError) as exc2:
        q.rebind_lineage_pr("bad-sha", authority="alfred", authority_grant=GRANT_REF)
    assert exc2.value.reason == "rebind_pushed_commit_unresolved"


@pytest.mark.parametrize("closure,meta,expected_reason", [
    (_open_pr(), _pr_meta(PUSHED_SHA), f"rebind_old_pr_open:{OLD_PR}"),
    (_merged_pr(), _pr_meta(PUSHED_SHA), f"rebind_old_pr_merged:{OLD_PR}"),
    ({"state": "unknown", "merged": None, "closed_at": None}, _pr_meta(PUSHED_SHA),
     f"rebind_old_pr_state_unverified:{OLD_PR}"),
    (RuntimeError("gh down"), _pr_meta(PUSHED_SHA), f"rebind_old_pr_state_unverified:{OLD_PR}"),
    (_closed_unmerged(), _pr_meta(OTHER_SHA), f"rebind_new_pr_head_mismatch:{NEW_PR}"),
    (_closed_unmerged(), {"state": "unknown", "head_sha": "", "merged_at": None},
     f"rebind_new_pr_head_unverified:{NEW_PR}"),
    (_closed_unmerged(), RuntimeError("gh timeout"), f"rebind_new_pr_head_unverified:{NEW_PR}"),
])
def test_rebind_github_verification_refusals(q, monkeypatch, closure, meta, expected_reason):
    _setup_simple_mismatch(q, "gh-check")
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): closure},
        metadata={(REPO, NEW_PR): meta},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("gh-check", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == expected_reason
    assert _rebind_events(q, "gh-check") == []


def test_rebind_authority_and_grant_validation(q, monkeypatch):
    _setup_simple_mismatch(q, "auth-check")
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("auth-check", authority="unauthorized-bot", authority_grant=GRANT_REF)
    assert exc.value.reason == "invalid_rebind_authority"

    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("auth-check", authority="alfred", authority_grant="  ")
    assert exc.value.reason == "invalid_rebind_authority_grant"

    # Mapped project coordinator (agent-crew for agent_crew) is authorized.
    res = q.rebind_lineage_pr("auth-check", authority="agent-crew", authority_grant=GRANT_REF)
    assert res["rebound"] is True
    assert res["authority"] == "agent-crew"


def test_corrupt_rebind_event_fails_closed(q, tmp_path, monkeypatch):
    _setup_design_mismatch(q, tmp_path)
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            ("third", LINEAGE_PR_REBOUND_EVENT, 1796000000.0, json.dumps({"bad": True})),
        )
    # Corrupt event must NOT unlock the corrective.
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")
    # Rebinding refuses fail-closed when corrupt evidence exists.
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "UNKNOWN_LINEAGE:rebind_evidence_corrupt"


def test_successor_pr_identity_with_rebind_helper():
    ctx = {"repo": REPO, "pr_number": OLD_PR}
    assert successor_pr_identity(NEW_PR, ctx) is None
    valid = {
        "repo": REPO,
        "before_pr_number": OLD_PR,
        "after_pr_number": NEW_PR,
        "pushed_commit": PUSHED_SHA,
    }
    assert successor_pr_identity(NEW_PR, ctx, rebind=valid) == (REPO, NEW_PR)
    # Wrong repo, wrong PR numbers, missing pushed_commit, or conflicting context SHA fail closed.
    assert successor_pr_identity(NEW_PR, ctx, rebind={**valid, "repo": "other/repo"}) is None
    assert successor_pr_identity(NEW_PR, ctx, rebind={**valid, "before_pr_number": 9999}) is None
    assert successor_pr_identity(NEW_PR, ctx, rebind={**valid, "after_pr_number": 9999}) is None
    assert successor_pr_identity(NEW_PR, ctx, rebind={k: v for k, v in valid.items() if k != "pushed_commit"}) is None
    assert successor_pr_identity(
        NEW_PR, {**ctx, RESULT_COMMIT_CONTEXT_KEY: OTHER_SHA}, rebind=valid,
    ) is None


# ── Lock discipline (#1194) & concurrency ────────────────────────────────────


def test_rebind_never_calls_github_inside_write_lock(q, monkeypatch, trace):
    _setup_simple_mismatch(q, "lock-check")
    observed = []

    def guarded_closure(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append(("closure", int(pr_number), trace.write_open()))
        return _closed_unmerged()

    def guarded_meta(pr_number, repo=None, timeout=20.0, cwd=None):
        observed.append(("meta", int(pr_number), trace.write_open()))
        return _pr_meta(PUSHED_SHA)

    monkeypatch.setattr(github, "pr_closure_metadata", guarded_closure)
    monkeypatch.setattr(github, "pr_landing_metadata", guarded_meta)
    trace.statements.clear()
    res = q.rebind_lineage_pr("lock-check", authority="alfred", authority_grant=GRANT_REF)
    assert res["rebound"] is True
    assert observed == [("closure", OLD_PR, False), ("meta", NEW_PR, False)]
    assert len(begins(trace)) >= 1


def test_rebind_refuses_if_row_changes_during_github_lookup(q, monkeypatch):
    _setup_simple_mismatch(q, "race-check")

    def racing_meta(pr_number, repo=None, timeout=20.0, cwd=None):
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET status='cancelled' WHERE task_id='race-check'")
            conn.commit()
        return _pr_meta(PUSHED_SHA)

    monkeypatch.setattr(github, "pr_closure_metadata", lambda *a, **kw: _closed_unmerged())
    monkeypatch.setattr(github, "pr_landing_metadata", racing_meta)
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("race-check", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_not_needs_human"
    assert _rebind_events(q, "race-check") == []


# ── HTTP endpoint POST /lineages/{task_id}/rebind-pr ─────────────────────────


def test_http_rebind_pr_endpoint_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    from agent_crew import server as server_mod

    db_path = str(tmp_path / "crew.db")
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({
        "project": "agent_crew",
        "roles": [
            {"role": "implementer", "agent": "claude"},
            {"role": "reviewer", "agent": "chatgpt"},
            {"role": "tester", "agent": "script"},
        ],
    }))
    app = server_mod.create_app(
        db_path=db_path, project="agent_crew", state_path=str(state_path),
        watchdog_disabled=True, anomaly_disabled=True,
    )
    queue = TaskQueue(db_path)
    _setup_design_mismatch(queue, tmp_path)

    headers = {"X-Agent-Crew-Project": "agent_crew"}
    with TestClient(app) as client:
        # Missing authority_grant -> 422.
        r_422 = client.post("/lineages/third/rebind-pr", json={"authority": "alfred"}, headers=headers)
        assert r_422.status_code == 422

        # Old PR still open -> 409 LINEAGE_HUMAN_GATE.
        _mock_github(
            monkeypatch,
            closures={(REPO, OLD_PR): _open_pr()},
            metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
        )
        r_open = client.post(
            "/lineages/third/rebind-pr",
            json={"authority": "alfred", "authority_grant": GRANT_REF},
            headers=headers,
        )
        assert r_open.status_code == 409
        assert r_open.json()["detail"]["error"] == "LINEAGE_HUMAN_GATE"
        assert r_open.json()["detail"]["reason"] == f"rebind_old_pr_open:{OLD_PR}"

        # Mismatched new PR head -> 409 LINEAGE_HUMAN_GATE.
        _mock_github(
            monkeypatch,
            closures={(REPO, OLD_PR): _closed_unmerged()},
            metadata={(REPO, NEW_PR): _pr_meta(OTHER_SHA)},
        )
        r_head = client.post(
            "/lineages/third/rebind-pr",
            json={"authority": "alfred", "authority_grant": GRANT_REF},
            headers=headers,
        )
        assert r_head.status_code == 409
        assert r_head.json()["detail"]["reason"] == f"rebind_new_pr_head_mismatch:{NEW_PR}"

        # Corrective POST /tasks before rebind -> 409 conflicting_lineage_pr.
        corr_req = correction(pr=NEW_PR)
        corr_payload = {
            "task_id": corr_req.task_id,
            "task_type": corr_req.task_type,
            "description": corr_req.description,
            "branch": corr_req.branch,
            "pr_number": corr_req.pr_number,
            "project": corr_req.project,
            "context": corr_req.context,
        }
        r_before = client.post("/tasks", json=corr_payload, headers=headers)
        assert r_before.status_code == 409, r_before.text
        assert r_before.json()["detail"]["reason"] == "conflicting_lineage_pr"

        # Valid rebind -> 200.
        _mock_github(
            monkeypatch,
            closures={(REPO, OLD_PR): _closed_unmerged()},
            metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
        )
        r_ok = client.post(
            "/lineages/third/rebind-pr",
            json={
                "authority": "alfred",
                "authority_grant": GRANT_REF,
                "reason": "PR #1090 closed as replaced by #1434",
            },
            headers=headers,
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["rebound"] is True
        assert body["already_rebound"] is False
        assert body["before_pr_number"] == OLD_PR
        assert body["after_pr_number"] == NEW_PR
        assert body["authority_grant"] == GRANT_REF

        # Idempotent second call -> 200 already_rebound=True.
        r_idem = client.post(
            "/lineages/third/rebind-pr",
            json={"authority": "alfred", "authority_grant": GRANT_REF},
            headers=headers,
        )
        assert r_idem.status_code == 200
        assert r_idem.json()["rebound"] is False
        assert r_idem.json()["already_rebound"] is True

        # Corrective POST /tasks after rebind -> 201 admitted!
        r_after = client.post("/tasks", json=corr_payload, headers=headers)
        assert r_after.status_code == 201, r_after.text
        assert r_after.json()["task_id"] == "corr"


# ── Review round 1 regressions (#1430 / PR #1436) ────────────────────────────


def test_rebind_refuses_prefilled_context_sha_with_missing_result_commit(q, monkeypatch):
    """Finding 1: enqueue context carrying result_commit=A must NOT satisfy rebind
    when the authoritative held result has an empty commit."""
    req = task("prefill-sha", "implement", pr_number=OLD_PR)
    req.context[RESULT_COMMIT_CONTEXT_KEY] = PUSHED_SHA
    q.enqueue(req)
    raw = TaskResult(
        task_id="prefill-sha", status="completed",
        summary="opened replacement PR", pr_number=NEW_PR, commit="",
    )
    held, mismatch = hold_mismatched_pr_result("prefill-sha", raw, q.get_task("prefill-sha").context)
    assert mismatch == (OLD_PR, NEW_PR)
    q.submit_result("prefill-sha", held)

    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("prefill-sha", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"
    assert calls == []
    assert _rebind_events(q, "prefill-sha") == []


def test_rebind_requires_outbox_tied_to_task_pr_and_posting_time(q, monkeypatch):
    """Finding 1: outbox must exist and match task_id, new_pr, and result_posted_at;
    context alone cannot establish the commit, while a valid outbox without context
    result_commit still succeeds."""
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )

    # Missing outbox row -> refused even when context has result_commit.
    _setup_simple_mismatch(q, "no-outbox")
    with q._connect() as conn:
        conn.execute("DELETE FROM cascade_outbox WHERE parent_task_id='no-outbox'")
        conn.commit()
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("no-outbox", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"

    # Mismatched posting timestamp between tasks.result_posted_at and outbox.created_at -> refused.
    _setup_simple_mismatch(q, "bad-ts")
    with q._connect() as conn:
        conn.execute("UPDATE cascade_outbox SET created_at=created_at-1 WHERE parent_task_id='bad-ts'")
        conn.commit()
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("bad-ts", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"

    # Outbox missing pr_number -> refused.
    _setup_simple_mismatch(q, "no-pr-outbox")
    with q._connect() as conn:
        raw_json = conn.execute(
            "SELECT result_json FROM cascade_outbox WHERE parent_task_id='no-pr-outbox'"
        ).fetchone()["result_json"]
        data = json.loads(raw_json)
        data["pr_number"] = None
        conn.execute(
            "UPDATE cascade_outbox SET result_json=? WHERE parent_task_id='no-pr-outbox'",
            (json.dumps(data),),
        )
        conn.commit()
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("no-pr-outbox", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"

    # Valid authoritative outbox commit with NO result_commit in context -> succeeds.
    q.enqueue(task("outbox-only", "implement", pr_number=OLD_PR))
    raw = TaskResult(
        task_id="outbox-only", status="completed",
        summary="opened replacement PR", pr_number=NEW_PR, commit=PUSHED_SHA,
    )
    held, _ = hold_mismatched_pr_result("outbox-only", raw, q.get_task("outbox-only").context)
    q.submit_result("outbox-only", held)
    assert RESULT_COMMIT_CONTEXT_KEY not in q.get_task("outbox-only").context
    res = q.rebind_lineage_pr("outbox-only", authority="alfred", authority_grant=GRANT_REF)
    assert res["rebound"] is True
    assert res["pushed_commit"] == PUSHED_SHA


def test_rebind_preserves_no_artifact_failure_and_blocks_corrective(q, tmp_path, monkeypatch):
    """Finding 2: wrapping a result in no_artifact_result before hold_mismatched_pr_result
    (server.py order) must stay blocked from rebind and corrective admission."""
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design("third", "review3"))
    nonce = dispatch_design(q, "claude")
    assert q.start_execution("third", nonce)["nonce_spent"]

    raw_result = TaskResult(
        task_id="third", status="completed", summary="opened replacement PR",
        pr_number=NEW_PR, commit=PUSHED_SHA, branch="agent/third-new-pr",
    )
    failed_artifact = no_artifact_result(raw_result, "commit not pushed")
    held_result, mismatch = hold_mismatched_pr_result(
        "third", failed_artifact, q.get_task("third").context,
    )
    assert mismatch == (OLD_PR, NEW_PR)
    assert held_result.status == "needs_human"
    q.submit_result("third", held_result, nonce=nonce)
    q.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})
    assert q.get_task("third").error_info["reason"] == "no_artifact"

    q.enqueue(task("review4", "review", prev_task_id="third", pr_number=NEW_PR))
    q.submit_result(
        "review4",
        TaskResult(
            task_id="review4", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "review4")

    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_artifact_failed"
    assert calls == []
    assert _rebind_events(q, "third") == []
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")

    # Even if a rebind event existed in task_exec_events, admission re-checks
    # the live held-result evidence and keeps the corrective blocked.
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
            (
                "third",
                LINEAGE_PR_REBOUND_EVENT,
                1796000000.0,
                json.dumps({
                    "evidence_version": 1,
                    "project": "agent_crew",
                    "repo": REPO,
                    "task_id": "third",
                    "root_task_id": "root",
                    "before_pr_number": OLD_PR,
                    "after_pr_number": NEW_PR,
                    "old_pr_closed_at": CLOSED_AT,
                    "old_pr_merged": False,
                    "new_pr_state": "open",
                    "new_pr_head_sha": PUSHED_SHA,
                    "pushed_commit": PUSHED_SHA,
                    "authority": "alfred",
                    "authority_grant": GRANT_REF,
                }),
            ),
        )
        conn.commit()
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")


@pytest.mark.parametrize("reported_status,use_hold", [
    ("failed", True),
    ("needs_human", True),
    ("needs_human", False),
])
def test_rebind_refuses_non_completed_or_unheld_mismatch_results(
    q, monkeypatch, reported_status, use_hold,
):
    """Finding 2: only a PR mismatch that held an otherwise valid completed
    implementation may be rebound."""
    name = f"non-comp-{reported_status}-{int(use_hold)}"
    q.enqueue(task(name, "implement", pr_number=OLD_PR))
    raw = TaskResult(
        task_id=name, status=reported_status, summary="worker stopped",
        pr_number=NEW_PR, commit=PUSHED_SHA,
    )
    res = hold_mismatched_pr_result(name, raw, q.get_task(name).context)[0] if use_hold else raw
    q.submit_result(name, res)
    q.merge_task_context(name, {RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})

    calls = _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr(name, authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_result_not_valid_completion"
    assert calls == []


@pytest.mark.parametrize("bad_nonce", ["wrong-nonce", None])
def test_held_design_wrong_or_missing_result_nonce_fails_closed(q, tmp_path, monkeypatch, bad_nonce):
    """Finding 3: with CEA off, spending the start nonce and submitting a mismatched
    design result with a different or missing nonce (worker_entry=True) must NOT
    attribute the held design to Claude or admit the corrective after rebind."""
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design("third", "review3"))
    nonce = dispatch_design(q, "claude")
    assert q.start_execution("third", nonce)["nonce_spent"]

    raw_result = TaskResult(
        task_id="third", status="completed", summary="opened replacement PR",
        pr_number=NEW_PR, commit=PUSHED_SHA, branch="agent/third-new-pr",
    )
    held_result, mismatch = hold_mismatched_pr_result("third", raw_result, q.get_task("third").context)
    assert mismatch == (OLD_PR, NEW_PR)
    q.submit_result("third", held_result, nonce=bad_nonce, worker_entry=True)
    q.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})

    q.enqueue(task("review4", "review", prev_task_id="third", pr_number=NEW_PR))
    q.submit_result(
        "review4",
        TaskResult(
            task_id="review4", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "review4")

    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    res = q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert res["rebound"] is True
    denied(q, correction(pr=NEW_PR), "corrective_round:design_producer_unknown")


def test_held_design_reassignment_requires_producing_attempt_nonce(q, tmp_path, monkeypatch):
    """Finding 3: after reassigning a design round from codex (attempt 1) to claude
    (attempt 2), submitting the held mismatch with codex's stale attempt-1 nonce
    fails closed (even if attempt-1's nonce was marked spent by EXECUTE_START),
    whereas submitting with claude's spent attempt-2 nonce attributes to claude
    and admits the corrective after rebind."""
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )

    # Case A: stale attempt-1 (codex) nonce posted after reassignment to attempt 2 (claude).
    q_stale = TaskQueue(str(tmp_path / "stale_reassign.db"))
    two_plain(q_stale)
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    signed = signed_queue(q_stale, s1_dir)
    retryable = TaskQueue(
        q_stale.db_path,
        cea_config=replace(signed.cea_config(), default_max_attempts=2),
        cea_providers=signed._cea_providers,
    )
    retryable.enqueue(design("third", "review3"))
    nonce1 = dispatch_design(q_stale, "codex")
    assert nonce1
    retryable.requeue("third")
    nonce2 = dispatch_design(retryable, "claude")
    assert nonce2 and nonce2 != nonce1
    assert q_stale.start_execution("third", nonce2)["nonce_spent"]
    # Simulate attempt 1's nonce having been spent by EXECUTE_START so receipt_attempt=1 != 2.
    with q_stale._connect() as conn:
        conn.execute(
            "UPDATE dispatch_nonces SET used_at='2026-12-26T00:00:00Z', used_by='EXECUTE_START' "
            "WHERE nonce=?",
            (nonce1,),
        )
        conn.commit()

    raw_a = TaskResult(
        task_id="third", status="completed", summary="opened replacement PR",
        pr_number=NEW_PR, commit=PUSHED_SHA, branch="agent/third-new-pr",
    )
    held_a, _ = hold_mismatched_pr_result("third", raw_a, q_stale.get_task("third").context)
    q_stale.submit_result("third", held_a, nonce=nonce1, worker_entry=True)
    q_stale.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})
    q_stale.enqueue(task("review4", "review", prev_task_id="third", pr_number=NEW_PR))
    q_stale.submit_result(
        "review4",
        TaskResult(
            task_id="review4", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q_stale, "review4")
    assert q_stale.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)["rebound"]
    denied(q_stale, correction(pr=NEW_PR), "corrective_round:design_producer_unknown")

    # Case B: attempt-2 (claude) spent nonce matches producing attempt -> admitted as claude.
    two_plain(q)
    s2_dir = tmp_path / "s2"
    s2_dir.mkdir()
    signed_b = signed_queue(q, s2_dir)
    retryable_b = TaskQueue(
        q.db_path,
        cea_config=replace(signed_b.cea_config(), default_max_attempts=2),
        cea_providers=signed_b._cea_providers,
    )
    retryable_b.enqueue(design("third", "review3"))
    nonce_b1 = dispatch_design(q, "codex")
    assert nonce_b1
    retryable_b.requeue("third")
    nonce_b2 = dispatch_design(retryable_b, "claude")
    assert nonce_b2 and nonce_b2 != nonce_b1
    assert q.start_execution("third", nonce_b2)["nonce_spent"]

    raw_b = TaskResult(
        task_id="third", status="completed", summary="opened replacement PR",
        pr_number=NEW_PR, commit=PUSHED_SHA, branch="agent/third-new-pr",
    )
    held_b, _ = hold_mismatched_pr_result("third", raw_b, q.get_task("third").context)
    q.submit_result("third", held_b, nonce=nonce_b2, worker_entry=True)
    q.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})
    q.enqueue(task("review4", "review", prev_task_id="third", pr_number=NEW_PR))
    q.submit_result(
        "review4",
        TaskResult(
            task_id="review4", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "review4")
    assert q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)["rebound"]
    assert q.enqueue(correction(pr=NEW_PR)) == "corr"
    with q._connect() as conn:
        assert design_route_binding(conn, "corr")["design_producer_family"] == "claude"


def test_held_design_ambiguous_missing_provenance_fails_closed(q, tmp_path, monkeypatch):
    """Finding 3: a held needs_human design without design_dispatch/design_result
    provenance must fail closed instead of falling back to the legacy branch."""
    _setup_design_mismatch(q, tmp_path)
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    assert q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)["rebound"]
    with q._connect() as conn:
        conn.execute("ALTER TABLE authorization_receipts RENAME TO saved_receipts")
        conn.execute("CREATE TABLE authorization_receipts AS SELECT * FROM saved_receipts")
        conn.execute(
            "UPDATE authorization_receipts SET receipt_json=json_remove(receipt_json, "
            "'$.provenance.design_dispatch','$.provenance.design_result') WHERE task_id='third'"
        )
        conn.commit()
    denied(q, correction(pr=NEW_PR), "corrective_round:design_producer_unknown")


def test_conflicting_commit_after_valid_rebind_invalidates_admission_exception(
    q, tmp_path, monkeypatch,
):
    """Finding 4: after a valid rebind with pushed_commit=A, changing result_commit
    from A to B via merge_task_context must invalidate the rebind exception on
    repeat rebind, corrective admission, and direct _design_producer checks."""
    _setup_design_mismatch(q, tmp_path)
    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    rebound = q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert rebound["rebound"] is True

    # Mutate result_commit from A to B while outbox still says A.
    q.merge_task_context("third", {RESULT_COMMIT_CONTEXT_KEY: OTHER_SHA})

    with pytest.raises(LineageHumanGateError) as exc:
        q.rebind_lineage_pr("third", authority="alfred", authority_grant=GRANT_REF)
    assert exc.value.reason == "rebind_pushed_commit_unresolved"

    # Admission must recheck current result evidence against event SHA and refuse.
    denied(q, correction(pr=NEW_PR), "conflicting_lineage_pr")
    with q._connect() as conn:
        assert _design_producer(conn, "third", consumed_by_execute_start, rebind=rebound) is None


def test_conflicting_commit_after_valid_rebind_invalidates_replacement_root_cap(
    q, monkeypatch,
):
    """Finding 4 on #1420 replacement root admission path: mutating result_commit
    after a valid rebind must also revoke the fresh replacement corrective slot."""
    two_rounds_spent(q)
    q.enqueue(corrective(model_escalation={"claude": "claude-fable-5-1"}))
    review(q, "corr", "review4")
    refuse(q, "review4")

    req = root(
        "r1", supersedes=OLD_PR, fix_round_grant=0,
        failure_rca={**ROOT_RCA, "superseded_pr": OLD_PR, "evidence_ref": "review4"},
    )
    q.enqueue(req)
    q.merge_task_context("r1", {"pr_number": OLD_PR, RESULT_COMMIT_CONTEXT_KEY: PUSHED_SHA})
    raw_r1 = TaskResult(
        task_id="r1", status="completed",
        summary="opened replacement PR", pr_number=NEW_PR, commit=PUSHED_SHA,
    )
    held_r1, _ = hold_mismatched_pr_result("r1", raw_r1, q.get_task("r1").context)
    q.submit_result("r1", held_r1)
    q.enqueue(task("rev-r1", "review", prev_task_id="r1", pr_number=NEW_PR))
    q.submit_result(
        "rev-r1",
        TaskResult(
            task_id="rev-r1", status="completed", summary="review findings",
            pr_number=NEW_PR, verdict="request_changes",
            findings=["HIGH queue.py:1 - finding"],
        ),
    )
    refuse(q, "rev-r1")

    _mock_github(
        monkeypatch,
        closures={(REPO, OLD_PR): _closed_unmerged()},
        metadata={(REPO, NEW_PR): _pr_meta(PUSHED_SHA)},
    )
    assert q.rebind_lineage_pr("r1", authority="alfred", authority_grant=GRANT_REF)["rebound"]

    # Mutate result_commit after valid rebind -> replacement root loses fresh cap.
    q.merge_task_context("r1", {RESULT_COMMIT_CONTEXT_KEY: OTHER_SHA})
    corr_req = corrective(
        "r1-corr", "rev-r1", "c666", pr_number=NEW_PR,
        rca={"evidence_ref": "rev-r1"},
        model_escalation={"claude": "claude-fable-5-1"},
    )
    denied(q, corr_req, "corrective_rounds_exhausted")
