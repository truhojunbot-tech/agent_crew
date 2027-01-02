"""#1586: crew writes the first extra fix round (x1) through the real grant and gate.

One test per failure case 1..15 of docs/design/1586-auto-first-extra-round.md.
Every test exercises the real pipeline, TaskQueue and lineage_human_gate against
a temporary tasks.db, limits.json and governance files (no stubbed gate).
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from agent_crew import limits, pipeline, pool_signal
from agent_crew import lineage_shadow as shadow
from agent_crew.cea.engine import EngineConfig
from agent_crew.lineage_human_gate import (
    _SUPERSEDE_RE,
    LineageHumanGateError,
)
from agent_crew.pipeline import auto_enqueue_fix, fix_task_id
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    _CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    AdmissionRefused,
    PausedError,
    TaskAlreadyExistsError,
    TaskQueue,
)
from tests.conftest import gemini_pace_signal
from tests.unit.sev0_cea_acceptance_helpers import (
    AuthorityState,
    LiveState,
    providers,
    receipt_by_id,
)

PROJECT = "agent_crew"
REPO = "truhojunbot-tech/agent_crew"
ISSUE = 1586
ISSUE_URL = f"https://github.com/{REPO}/issues/{ISSUE}"
PR = 1587
BRANCH = "agent/1586-auto-first-extra-round"
SHA1 = "1" * 40
SHA2 = "97c7df3d" + "2" * 32
SHA3 = "3" * 40
REPLY1_ID = 8296932601
REPLY2_ID = 8296932602
REPLY3_ID = 8296932603
FINDINGS = [
    "HIGH queue.py:42 - missing guard on concurrent write",
    "MEDIUM pipeline.py:88 - empty field left unchecked",
]
EXPLICIT_RISK = {
    "safety_or_live_change": False,
    "broad_architecture_change": False,
    "bounded_routine_fix": True,
    "human_gate_required": False,
    "declaration_source": "explicit",
    "confidence": "high",
}


def _reply_url(comment_id: int) -> str:
    return f"https://github.com/{REPO}/pull/{PR}#issuecomment-{comment_id}"


def _write_governance(directory, *, bots=None, overrides=None):
    if bots is None:
        bots = [
            {"name": "agent_crew", "repo": REPO, "projects": [PROJECT]},
            {"name": "athena-ops", "repo": "truhojunbot-tech/athena", "projects": ["athena"]},
            {"name": "alfred", "repo": "truhojunbot-tech/alfred", "projects": ["alfred"]},
        ]
    if overrides is None:
        overrides = {"truhojunbot-tech/alfred": {"bot": "alfred", "project": "alfred"}}
    (directory / "bot_inventory.json").write_text(json.dumps({"bots": bots}))
    (directory / "project_coordinators.json").write_text(
        json.dumps({"version": 1, "coordinators": overrides})
    )


def _write_limits(directory, data):
    path = directory / "limits.json"
    if data is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(json.dumps(data))
    return path


def _admissions(q: TaskQueue, root_id: str = "impl-1586") -> list[dict]:
    return [
        e for e in (q.get_exec_state(root_id) or {}).get("events", [])
        if e.get("event") == "lineage_extra_round_admitted"
    ]


@pytest.fixture
def env(tmp_path, monkeypatch):
    project_dir = tmp_path / PROJECT
    project_dir.mkdir()
    gov_dir = tmp_path / "gov"
    gov_dir.mkdir()
    _write_governance(gov_dir)
    monkeypatch.setenv("AGENT_CREW_CEA_SNAPSHOT_PATH", str(gov_dir / "snapshot.json"))
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv("AGENT_CREW_LINEAGE_SHADOW", raising=False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: "")
    limits._reported.clear()
    q = TaskQueue(str(project_dir / "tasks.db"))
    return q, project_dir, gov_dir


def _run_fix(q: TaskQueue, review_id: str, *, sent: list, comments: list,
             sha: str = SHA2, suppress_side_effects: bool = False):
    return auto_enqueue_fix(
        q, review_id, repo=REPO,
        pr_state_fn=lambda _: "open",
        head_sha_fn=lambda _: sha,
        already_announced_fn=lambda *_: False,
        comment_fn=lambda pr, body, **kw: comments.append((pr, body)),
        coordinator_notify_fn=lambda msg: sent.append(msg) or True,
        suppress_side_effects=suppress_side_effects,
    )


def _setup_second_refusal(
    q: TaskQueue,
    *,
    root_ctx: dict | None = None,
    review2_ctx: dict | None = None,
    review2_findings: list[str] | None = None,
    review2_summary: str = "Two issues remain at this head.",
):
    """Drive a real lineage to its second refusal (auto budget of 1 spent)."""
    base_root = {
        "repo": REPO,
        "issue": ISSUE,
        "issue_url": ISSUE_URL,
        "pr_number": PR,
        "risk_tier": 1,
        "risk_declaration": dict(EXPLICIT_RISK),
        "implementer_agent": "codex",
        "agent_override": "codex",
        "reviewer_agent": "chatgpt",
        "crew_run_branch": True,
    }
    if root_ctx:
        base_root.update(root_ctx)
    q.enqueue(TaskRequest(
        task_id="impl-1586", task_type="implement",
        description="Build issue #1586.\n\nAcceptance:\n- All 15 cases pass.",
        project=PROJECT, branch=BRANCH, context=base_root,
    ))
    q.submit_result("impl-1586", TaskResult(
        task_id="impl-1586", status="completed", summary="root commit",
        branch=BRANCH, commit=SHA1, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="review-1", task_type="review", description="Review 1",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": "impl-1586",
            "lineage_root_task_id": "impl-1586",
            "repo": REPO,
            "issue": ISSUE,
            "issue_url": ISSUE_URL,
            "pr_number": PR,
            "risk_tier": base_root.get("risk_tier", 1),
            "implementer_agent": base_root.get("implementer_agent", "codex"),
            "reviewer_agent": "chatgpt",
            "reviewed_sha": SHA1,
            "chatgpt_reply_comment_id": REPLY1_ID,
            "chatgpt_reply_url": _reply_url(REPLY1_ID),
        },
    ))
    q.submit_result("review-1", TaskResult(
        task_id="review-1", status="completed", summary="first refusal",
        pr_number=PR, verdict="request_changes", findings=["HIGH a.py:1 - first bug"],
    ))
    r1_id = _run_fix(q, "review-1", sent=[], comments=[], sha=SHA1)
    assert r1_id == fix_task_id("review-1", 1)
    q.submit_result(r1_id, TaskResult(
        task_id=r1_id, status="completed", summary="auto fix commit",
        branch=BRANCH, commit=SHA2, pr_number=PR,
    ))
    r2_ctx = {
        "prev_task_id": r1_id,
        "lineage_root_task_id": "impl-1586",
        "fix_round": 1,
        "repo": REPO,
        "issue": ISSUE,
        "issue_url": ISSUE_URL,
        "pr_number": PR,
        "risk_tier": base_root.get("risk_tier", 1),
        "implementer_agent": base_root.get("implementer_agent", "codex"),
        "reviewer_agent": "chatgpt",
        "reviewed_sha": SHA2,
        "chatgpt_reply_comment_id": REPLY2_ID,
        "chatgpt_reply_url": _reply_url(REPLY2_ID),
    }
    if review2_ctx:
        r2_ctx.update(review2_ctx)
    q.enqueue(TaskRequest(
        task_id="review-2", task_type="review", description="Review 2",
        project=PROJECT, branch=BRANCH, context=r2_ctx,
    ))
    q.submit_result("review-2", TaskResult(
        task_id="review-2", status="completed", summary=review2_summary,
        pr_number=PR, verdict="request_changes",
        findings=FINDINGS if review2_findings is None else review2_findings,
    ))
    return r1_id


def _manual_x1(task_id: str = "manual-x1", *, review_id: str = "review-2",
               finding: str = str(REPLY2_ID), authorizer: str = "agent_crew",
               extra_grant: dict | None = None, extra_ctx: dict | None = None) -> TaskRequest:
    grant = {
        "grant_kind": "technical_extra_round",
        "authority_version": "405-v1.1",
        "issue": f"{REPO}#{ISSUE}",
        "source": "owner:17253",
        "authorizer": authorizer,
        "finding": finding,
        "failure_rca": {
            "finding": finding,
            "category": "IMPLEMENTATION",
            "observed": "Review refused head.",
            "expected": "Head satisfies acceptance.",
            "root_cause": "Missing guard.",
            "corrective_strategy": "Add guard and test.",
            "evidence_ref": review_id,
            "acceptance": "Review approves and tests pass.",
        },
    }
    if extra_grant:
        grant.update(extra_grant)
    ctx = {
        "prev_task_id": review_id,
        "lineage_root_task_id": "impl-1586",
        "fix_round": 2,
        "repo": REPO,
        "issue": ISSUE,
        "pr_number": PR,
        "risk_tier": 1,
        "risk_declaration": dict(EXPLICIT_RISK),
        "implementer_agent": "codex",
        "agent_override": "codex",
        "reviewer_agent": "chatgpt",
        "technical_extra_round": grant,
    }
    if extra_ctx:
        ctx.update(extra_ctx)
    return TaskRequest(
        task_id=task_id, task_type="implement", description="Hand-written extra round",
        project=PROJECT, branch=BRANCH, context=ctx,
    )


# ── Case 1 ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("setting,expect_warn,expect_reason", [
    (None, False, None),
    ({}, False, None),
    ({"auto_first_extra_round": ""}, False, None),
    ({"auto_first_extra_round": "   "}, False, None),
    ({"auto_first_extra_round": 42}, True, None),
    ({"auto_first_extra_round": True}, True, None),
    ({"auto_first_extra_round": "athena-ops"}, False, "invalid_technical_extra_round:authorizer"),
])
def test_case_01_setting_off_invalid_or_other_bot(
    env, caplog, setting, expect_warn, expect_reason
):
    q, project_dir, _ = env
    _write_limits(project_dir, setting)
    _setup_second_refusal(q)
    sent, comments = [], []

    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(f"{fix_task_id('review-2', 2)}-x1") is None
    assert _admissions(q) == []
    assert len(sent) == 1
    assert "fix_rounds_exhausted" in sent[0]
    assert "round=2 max=1" in sent[0]
    if expect_reason is None:
        assert "auto_x1_refused" not in sent[0]
    else:
        assert expect_reason in sent[0]
    assert len(comments) == 1
    if expect_warn:
        assert any("auto_first_extra_round" in m for m in caplog.messages)
        before = len(caplog.messages)
        assert limits.get_string_limit(project_dir, "auto_first_extra_round") is None
        assert len(caplog.messages) == before
    # get_limit stays numeric-only and does not warn on auto_first_extra_round.
    assert limits.get_limit(project_dir, "auto_first_extra_round") is None
    _write_limits(project_dir, {"same_file_lookup_seconds": 5, "auto_first_extra_round": "agent_crew"})
    caplog.clear()
    assert limits.get_limit(project_dir, "same_file_lookup_seconds") == 5
    assert not any("auto_first_extra_round" in m for m in caplog.messages)


# ── Case 2 ────────────────────────────────────────────────────────────────────


def test_case_02_second_refusal_admitted_from_numeric_reply_id(env):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    sent, comments = [], []

    x1_id = _run_fix(q, "review-2", sent=sent, comments=comments)
    expected_id = f"{fix_task_id('review-2', 2)}-x1"
    assert x1_id == expected_id
    assert sent == []
    assert comments == []

    # Durable refusal was recorded before admission.
    assert q.get_task("review-2").context["lineage_terminal_reason"] == (
        "successor_refused: fix_rounds_exhausted"
    )
    row = q.get_task(expected_id)
    assert row is not None and row.status == "pending"
    assert row.branch == BRANCH
    assert row.pr_number == PR
    assert row.context["implementer_agent"] == "codex"
    assert row.context["agent_override"] == "codex"
    assert row.context["reviewer_agent"] == "chatgpt"
    assert row.context["issue"] == ISSUE
    assert row.context["issue_url"] == ISSUE_URL
    assert row.context["repo"] == REPO
    assert row.context["risk_declaration"]["declaration_source"] == "explicit"
    assert row.context["risk_declaration"]["inherited_from"] == "impl-1586"

    # Complete Section 2 grant shape with normalized numeric reply id.
    grant = row.context["technical_extra_round"]
    assert grant["grant_kind"] == "technical_extra_round"
    assert grant["authority_version"] == "405-v1.1"
    assert grant["issue"] == f"{REPO}#{ISSUE}"
    assert grant["source"] == "owner:17253"
    assert grant["authorizer"] == "agent_crew"
    assert grant["issued_by"] == "crew"
    assert grant["finding"] == str(REPLY2_ID)
    assert grant["task_id"] == expected_id
    assert grant["decision"] == _reply_url(REPLY2_ID)
    rca = grant["failure_rca"]
    assert rca["finding"] == str(REPLY2_ID)
    assert rca["category"] == "UNKNOWN"
    assert rca["evidence_ref"] == "review-2"
    assert rca["next_proof"].strip()
    assert rca["observed"] == (
        f"Review review-2 refused head {SHA2[:8]}. Findings:\n"
        + "\n".join(f"- {f}" for f in FINDINGS)
    )
    assert rca["expected"] == (
        f"Head of PR #{PR} meets the acceptance of root task impl-1586, "
        "and none of these findings occurs."
    )
    event, = _admissions(q)
    assert event["admitted_task_id"] == expected_id
    assert event["issued_by"] == "crew"
    assert event["authorizer"] == "agent_crew"
    assert event["finding"] == str(REPLY2_ID)


# ── Case 3 ────────────────────────────────────────────────────────────────────


def test_case_03_duplicate_concurrent_and_restart_between_refusal_and_enqueue(env, monkeypatch):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    expected_id = f"{fix_task_id('review-2', 2)}-x1"

    # Restart between durable refusal and enqueue gives one row.
    orig_enqueue = TaskQueue.enqueue
    crashed = []

    def crash_once(self, task, *args, **kwargs):
        if task.task_id == expected_id and not crashed:
            crashed.append(task.task_id)
            raise RuntimeError("simulated crash after refusal before enqueue")
        return orig_enqueue(self, task, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(TaskQueue, "enqueue", crash_once)
        assert _run_fix(q, "review-2", sent=[], comments=[]) is None
    assert crashed == [expected_id]
    assert q.get_task("review-2").context["lineage_terminal_reason"] == (
        "successor_refused: fix_rounds_exhausted"
    )
    assert q.get_task(expected_id) is None

    # Replay after restart creates the single row; second replay is idempotent.
    sent, comments = [], []
    assert _run_fix(q, "review-2", sent=sent, comments=comments, suppress_side_effects=True) == expected_id
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert sent == [] and comments == []
    assert len(_admissions(q)) == 1

    # Concurrent double delivery on a fresh queue produces one row, no notice, no comment.
    sub = project_dir / "concurrent"
    sub.mkdir()
    _write_limits(sub, {"auto_first_extra_round": "agent_crew"})
    q2 = TaskQueue(str(sub / "tasks.db"))
    _setup_second_refusal(q2)
    barrier = Barrier(2)
    c_sent, c_comments = [], []

    def deliver(_):
        barrier.wait()
        return _run_fix(q2, "review-2", sent=c_sent, comments=c_comments)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(deliver, range(2)))
    assert sorted(r or "" for r in results) == ["", expected_id]
    assert len(_admissions(q2)) == 1
    assert c_sent == [] and c_comments == []


# ── Case 4 ────────────────────────────────────────────────────────────────────


def test_case_04_x1_refused_sends_notice_no_second_auto_row(env):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    x1_id = _run_fix(q, "review-2", sent=[], comments=[])
    assert x1_id == f"{fix_task_id('review-2', 2)}-x1"
    q.submit_result(x1_id, TaskResult(
        task_id=x1_id, status="completed", summary="x1 commit",
        branch=BRANCH, commit=SHA3, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="review-3", task_type="review", description="Review 3",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": x1_id,
            "lineage_root_task_id": "impl-1586",
            "fix_round": 2,
            "repo": REPO,
            "issue": ISSUE,
            "issue_url": ISSUE_URL,
            "pr_number": PR,
            "risk_tier": 1,
            "implementer_agent": "codex",
            "reviewer_agent": "chatgpt",
            "reviewed_sha": SHA3,
            "chatgpt_reply_comment_id": REPLY3_ID,
            "chatgpt_reply_url": _reply_url(REPLY3_ID),
        },
    ))
    q.submit_result("review-3", TaskResult(
        task_id="review-3", status="completed", summary="still failing",
        pr_number=PR, verdict="request_changes", findings=["HIGH x.py:9 - still broken"],
    ))
    sent, comments = [], []
    assert _run_fix(q, "review-3", sent=sent, comments=comments, sha=SHA3) is None
    assert q.get_task(f"{fix_task_id('review-3', 3)}-x1") is None
    assert len(_admissions(q)) == 1
    assert len(sent) == 1 and "auto_extra_round_not_first" in sent[0]
    assert len(comments) == 1


# ── Case 5 ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("prior_kind", [
    "own_extra", "own_corrective", "own_terminal",
    "inherited_extra", "inherited_extra_on_replacement_root",
    "inherited_corrective", "inherited_terminal",
])
def test_case_05_prior_extra_corrective_or_terminal_refused(env, prior_kind):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    root_ctx = {}
    if prior_kind == "inherited_extra_on_replacement_root":
        # Replacement roots get a fresh cap for hand-written rounds (#1420),
        # but Check 3.3 must still count cap_inherited_from before that exemption.
        root_ctx["cap_inherited_from"] = {
            "fix_rounds": 0, "extra_rounds": 1, "corrective_rounds": 0, "terminal_rounds": 0,
            "root_task_ids": ["prior-root"], "pr_numbers": [1500],
        }
        root_ctx["failure_rca"] = {
            "category": "IMPLEMENTATION", "observed": "prior failed", "expected": "passes",
            "root_cause": "root cause", "corrective_strategy": "fix", "evidence_ref": "prior-root",
            "acceptance": "approved", "superseded_pr": 1500,
        }
    elif prior_kind.startswith("inherited_"):
        key = prior_kind.removeprefix("inherited_") + "_rounds"
        root_ctx["cap_inherited_from"] = {
            "fix_rounds": 0, "extra_rounds": 0, "corrective_rounds": 0, "terminal_rounds": 0,
            key: 1, "root_task_ids": ["prior-root"],
        }
    _setup_second_refusal(q, root_ctx=root_ctx)
    if prior_kind.startswith("own_"):
        grant_kind = {
            "own_extra": "technical_extra_round",
            "own_corrective": "corrective_round",
            "own_terminal": "terminal_cause_round",
        }[prior_kind]
        q.record_exec_event(
            "impl-1586", "lineage_extra_round_admitted",
            grant_kind=grant_kind, root_task_id="impl-1586",
            review_task_id="review-1", admitted_task_id="prior-round",
            finding=str(REPLY1_ID), authorizer="agent_crew", project=PROJECT,
        )
    sent, comments = [], []
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(f"{fix_task_id('review-2', 2)}-x1") is None
    assert len(sent) == 1 and "auto_extra_round_not_first" in sent[0]
    assert len(comments) == 1

    # Also verify Check 3.1 shape guards directly against the real gate.
    if prior_kind == "own_extra":
        for bad_grant, bad_ctx in [
            ({"issued_by": "human"}, {}),
            ({"issued_by": "crew", "grant_kind": "corrective_round"}, {}),
            ({"issued_by": "crew", "replaces_task_id": "prior-round"}, {"replaces_task_id": "prior-round"}),
            ({"issued_by": "crew", "design_reconciliation": 1}, {"capability_id": "lineage_design_round"}),
        ]:
            req = _manual_x1("bad-shape", extra_grant=bad_grant, extra_ctx=bad_ctx)
            with pytest.raises(LineageHumanGateError, match="invalid_technical_extra_round:issued_by"):
                q.enqueue(req)


# ── Case 6 ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("interleave_target", ["same_review", "earlier_review"])
def test_case_06_handwritten_extra_round_commits_between_read_and_enqueue(
    env, monkeypatch, interleave_target
):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    target_review = "review-2"
    target_finding = str(REPLY2_ID)
    if interleave_target == "earlier_review":
        # A separate refused review on the same lineage with no child yet.
        q.enqueue(TaskRequest(
            task_id="review-earlier", task_type="review", description="Earlier review",
            project=PROJECT, branch=BRANCH,
            context={
                "prev_task_id": "impl-1586", "lineage_root_task_id": "impl-1586",
                "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
                "risk_tier": 1, "implementer_agent": "codex", "reviewer_agent": "chatgpt",
                "reviewed_sha": SHA3, "allow_duplicate_review": True,
                "chatgpt_reply_comment_id": REPLY3_ID,
                "chatgpt_reply_url": _reply_url(REPLY3_ID),
            },
        ))
        q.submit_result("review-earlier", TaskResult(
            task_id="review-earlier", status="completed", summary="earlier refusal",
            pr_number=PR, verdict="request_changes", findings=["HIGH a.py:2 - earlier"],
        ))
        q.record_successor_refusal("review-earlier", "fix_rounds_exhausted")
        target_review = "review-earlier"
        target_finding = str(REPLY3_ID)

    expected_id = f"{fix_task_id('review-2', 2)}-x1"
    orig_precheck = TaskQueue._admission_precheck
    interleaved = []

    def precheck_then_commit_manual(self, conn, task, context, **kwargs):
        snap = orig_precheck(self, conn, task, context, **kwargs)
        if task.task_id == expected_id and not interleaved:
            interleaved.append(interleave_target)
            q.enqueue(_manual_x1("manual-x1", review_id=target_review, finding=target_finding))
        return snap

    monkeypatch.setattr(TaskQueue, "_admission_precheck", precheck_then_commit_manual)
    sent, comments = [], []
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert interleaved == [interleave_target]
    assert q.get_task(expected_id) is None
    assert q.get_task("manual-x1") is not None
    if interleave_target == "earlier_review":
        assert len(sent) == 1 and "auto_extra_round_not_first" in sent[0]


# ── Case 7 ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("reason_case,expected_token", [
    ("owner_hold", "owner_gate"),
    ("human_gate_required", "owner_gate"),
    ("safety_or_live_change", "excluded_capability"),
    ("risk_tier_3", "owner_gate"),
    ("runtime_stop", "owner_gate:runtime_STOP"),
    ("no_explicit_declaration", "unknown_capability"),
])
def test_case_07_holds_risk_stop_and_missing_root_declaration(env, reason_case, expected_token):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    root_ctx = {}
    if reason_case == "owner_hold":
        root_ctx["owner_gate"] = "HOLD"
    elif reason_case == "human_gate_required":
        root_ctx["risk_declaration"] = {**EXPLICIT_RISK, "human_gate_required": True}
    elif reason_case == "safety_or_live_change":
        root_ctx["risk_declaration"] = {**EXPLICIT_RISK, "safety_or_live_change": True}
    elif reason_case == "risk_tier_3":
        root_ctx["risk_tier"] = 3
        root_ctx["risk_declaration"] = {
            **EXPLICIT_RISK, "safety_or_live_change": True, "human_gate_required": True,
        }
    _setup_second_refusal(q, root_ctx=root_ctx)
    if reason_case == "no_explicit_declaration":
        with q._connect() as conn:
            conn.execute(
                "UPDATE tasks SET context=json_remove(context, '$.risk_declaration', '$.risk_tier') "
                "WHERE task_id='impl-1586'"
            )
    if reason_case == "runtime_stop":
        q.set_stop_epoch(True, incident="test-stop")

    sent, comments = [], []
    if reason_case == "runtime_stop":
        with pytest.raises(PausedError):
            _run_fix(q, "review-2", sent=sent, comments=comments)
    else:
        assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(f"{fix_task_id('review-2', 2)}-x1") is None
    assert _admissions(q) == []
    assert len(sent) == 1 and expected_token in sent[0]


# ── Case 8 ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stop_case", [
    "failed_test", "no_reply_id", "no_findings", "blank_findings",
    "fix_grant_exhausted", "canary_stop",
])
def test_case_08_out_of_scope_stops(env, monkeypatch, stop_case):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    sent, comments = [], []

    if stop_case == "failed_test":
        r1_id = _setup_second_refusal(q)
        q.enqueue(TaskRequest(
            task_id="test-2", task_type="test", description="Test 2",
            project=PROJECT, branch=BRANCH,
            context={
                "prev_task_id": r1_id, "lineage_root_task_id": "impl-1586",
                "fix_round": 1, "repo": REPO, "issue": ISSUE, "pr_number": PR,
                "risk_tier": 1, "implementer_agent": "codex",
            },
        ))
        q.submit_result("test-2", TaskResult(
            task_id="test-2", status="failed", summary="unit test failed",
            pr_number=PR, findings=["FAIL tests/test_x.py::test_a"],
        ))
        assert _run_fix(q, "test-2", sent=sent, comments=comments) is None
        assert q.get_task(f"{fix_task_id('test-2', 2)}-x1") is None
        assert _admissions(q) == []
        return

    if stop_case == "no_reply_id":
        _setup_second_refusal(q, review2_ctx={
            "chatgpt_reply_comment_id": None, "chatgpt_reply_url": "",
        })
    elif stop_case == "no_findings":
        _setup_second_refusal(q, review2_findings=[], review2_summary="Please rework.")
    elif stop_case == "blank_findings":
        _setup_second_refusal(q, review2_findings=["   "], review2_summary="Please rework.")
    elif stop_case == "fix_grant_exhausted":
        monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "3")
        _setup_second_refusal(q, root_ctx={"fix_round_grant": 1})
    elif stop_case == "canary_stop":
        monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "3")
        _setup_second_refusal(q)
        monkeypatch.setattr(pipeline._tokenomics_canary, "rounds_cap_enabled", lambda: True)
        monkeypatch.setattr(pipeline, "_round_cap_pinned", lambda *a, **kw: True)
        monkeypatch.setattr(pipeline, "_canary_round_cap", lambda *a, **kw: (1, {}, "cap_not_reached"))

    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(f"{fix_task_id('review-2', 2)}-x1") is None
    assert _admissions(q) == []
    if stop_case == "no_findings":
        assert sent == []
        return
    assert len(sent) == 1
    if stop_case == "canary_stop":
        assert "owner_gate:canary_HELD" in sent[0]
    elif stop_case == "fix_grant_exhausted":
        assert "fix_grant_exhausted" in sent[0]


# ── Case 9 ────────────────────────────────────────────────────────────────────


def test_case_09_cancel_x1_post_own_and_replay_never_revives(env):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    x1_id = _run_fix(q, "review-2", sent=[], comments=[])
    assert x1_id == f"{fix_task_id('review-2', 2)}-x1"

    cancelled, prior, _ = q.cancel_with_binding(x1_id, reason="coordinator_takeover")
    assert (cancelled, prior) == (True, "pending")
    assert q.get_task(x1_id).status == "cancelled"

    # Replay before coordinator posts does not revive the cancelled x1 row.
    sent, comments = [], []
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(x1_id).status == "cancelled"
    assert sent == [] and comments == []

    # Coordinator posts their own x1 for the same review after release.
    coord = _manual_x1("coord-x1", review_id="review-2", finding=str(REPLY2_ID))
    assert q.enqueue(coord) == "coord-x1"
    assert q.get_task("coord-x1").status == "pending"

    # Another replay still leaves cancelled x1 dead and coordinator's row intact.
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(x1_id).status == "cancelled"
    assert q.get_task("coord-x1").status == "pending"
    assert sent == [] and comments == []


# ── Case 10 ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fault,expected_token", [
    ("missing_map", "MAP_UNAVAILABLE"),
    ("two_signers", "AMBIGUOUS"),
    ("map_other_signer", "invalid_technical_extra_round:authorizer"),
    ("race_gov_file", "auto_extra_round_delegation_changed"),
    ("race_limits_file", "auto_extra_round_delegation_changed"),
])
def test_case_10_signer_map_faults_and_precheck_to_lock_file_change(
    env, monkeypatch, fault, expected_token
):
    q, project_dir, gov_dir = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    _setup_second_refusal(q)
    expected_id = f"{fix_task_id('review-2', 2)}-x1"

    if fault == "missing_map":
        (gov_dir / "project_coordinators.json").unlink()
    elif fault == "two_signers":
        _write_governance(gov_dir, bots=[
            {"name": "agent_crew", "repo": REPO, "projects": [PROJECT]},
            {"name": "second-bot", "repo": REPO, "projects": [PROJECT]},
            {"name": "alfred", "repo": "truhojunbot-tech/alfred", "projects": ["alfred"]},
        ])
    elif fault == "map_other_signer":
        _write_governance(gov_dir, bots=[
            {"name": "other-bot", "repo": REPO, "projects": [PROJECT]},
            {"name": "alfred", "repo": "truhojunbot-tech/alfred", "projects": ["alfred"]},
        ])
    else:
        # Mutate ONLY the governance file or limits.json right after precheck returns,
        # leaving tasks.db (and PRAGMA data_version) completely untouched.
        orig_precheck = TaskQueue._admission_precheck
        mutated = []

        def mutate_after_precheck(self, conn, task, context, **kwargs):
            snap = orig_precheck(self, conn, task, context, **kwargs)
            if task.task_id == expected_id and not mutated:
                mutated.append(fault)
                if fault == "race_gov_file":
                    _write_governance(gov_dir, bots=[
                        {"name": "other-bot", "repo": REPO, "projects": [PROJECT]},
                        {"name": "alfred", "repo": "truhojunbot-tech/alfred", "projects": ["alfred"]},
                    ])
                else:
                    _write_limits(project_dir, {"auto_first_extra_round": ""})
            return snap

        monkeypatch.setattr(TaskQueue, "_admission_precheck", mutate_after_precheck)

    sent, comments = [], []
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(expected_id) is None
    assert _admissions(q) == []
    assert len(sent) == 1 and expected_token in sent[0]
    assert len(comments) == 1


# ── Case 11 ───────────────────────────────────────────────────────────────────


def test_case_11_quoted_superseding_phrase_admitted_not_read_as_root(env):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    quoted = [
        "HIGH gate.py:12 - quoted review mentions superseding #1584 without noting why",
        "MEDIUM docs.md:4 - example also says supersedes pull/1584",
    ]
    _setup_second_refusal(
        q,
        review2_ctx={
            "issue_title": "Follow-up superseding #1584",
            "issue_body": "Context: supersedes #1584 and pull/1584.",
        },
        review2_findings=quoted,
        review2_summary="See findings on superseding #1584.",
    )
    sent, comments = [], []
    x1_id = _run_fix(q, "review-2", sent=sent, comments=comments)
    assert x1_id == f"{fix_task_id('review-2', 2)}-x1"
    assert sent == [] and comments == []

    row = q.get_task(x1_id)
    assert row.context["review_findings"] == quoted
    observed = row.context["technical_extra_round"]["failure_rca"]["observed"]
    for item in quoted:
        assert item in observed
    assert "issue_title" not in row.context
    assert "issue_body" not in row.context
    assert row.context["issue"] == ISSUE
    assert row.context["issue_url"] == ISSUE_URL
    assert row.context["repo"] == REPO
    assert _SUPERSEDE_RE.search(row.description) is None


# ── Case 12 ───────────────────────────────────────────────────────────────────


def test_case_12_pool_closed_waits_in_waiting_pool(env, monkeypatch):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    signal_path = project_dir / "pace_signal.json"
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(signal_path))
    data = gemini_pace_signal(0.95)
    data["balance"] = {"numbers": {"admissions_effective": {"codex": "open", "claude": "open"}}}
    signal_path.write_text(json.dumps(data))

    _setup_second_refusal(q, root_ctx={"implementer_agent": "gemini", "agent_override": "gemini"})
    # Close all pools right before the second refusal triggers x1.
    closed = gemini_pace_signal(0.033)
    closed["balance"] = {"numbers": {"admissions_effective": {"codex": "hold", "claude": "hold"}}}
    signal_path.write_text(json.dumps(closed))

    sent, comments = [], []
    x1_id = _run_fix(q, "review-2", sent=sent, comments=comments)
    assert x1_id == f"{fix_task_id('review-2', 2)}-x1"
    assert q.get_task_status(x1_id) == "waiting_pool"
    assert sent == [] and comments == []


# ── Case 13 ───────────────────────────────────────────────────────────────────


def test_case_13_1092_shadow_reads_x1_as_ordinary_automatic_step(env, monkeypatch):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})

    # Create a real tiny git repo so lineage_shadow.evaluate computes real digests.
    repo_dir = project_dir / "repo"
    repo_dir.mkdir()
    git = lambda *args: subprocess.check_output(
        ["git", "-C", str(repo_dir), *args], text=True, stderr=subprocess.DEVNULL,
    ).strip()
    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("remote", "add", "origin", f"https://github.com/{REPO}.git")
    (repo_dir / "app.py").write_text("x = 0\n")
    git("add", "app.py")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", base_sha)
    git("checkout", "-b", BRANCH)
    (repo_dir / "app.py").write_text("x = 1\n")
    git("commit", "-am", "root commit")
    head1 = git("rev-parse", "HEAD")
    (repo_dir / "app.py").write_text("x = 2\n")
    git("commit", "-am", "r1 commit")
    head2 = git("rev-parse", "HEAD")
    # Advance origin/<branch> step by step as each round pushes its commit.
    git("update-ref", f"refs/remotes/origin/{BRANCH}", base_sha)
    (project_dir / "state.json").write_text(json.dumps({
        "project": PROJECT, "repo_path": str(repo_dir),
    }))

    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "1")
    monkeypatch.setattr(shadow, "wake", lambda *args: None)

    q.enqueue(TaskRequest(
        task_id="impl-1586", task_type="implement", description="Root build",
        project=PROJECT, branch=BRANCH,
        context={
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "risk_declaration": dict(EXPLICIT_RISK),
            "implementer_agent": "codex", "agent_override": "codex",
            "reviewer_agent": "chatgpt", "crew_run_branch": True,
        },
    ))
    q.dequeue(agent="codex", role="implementer")
    q.record_dispatch("impl-1586", agent="codex", channel="dispatcher")
    git("update-ref", f"refs/remotes/origin/{BRANCH}", head1)
    q.submit_result("impl-1586", TaskResult(
        task_id="impl-1586", status="completed", summary="root",
        branch=BRANCH, commit=head1, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="review-1", task_type="review", description="Review 1",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": "impl-1586", "lineage_root_task_id": "impl-1586",
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "implementer_agent": "codex", "reviewer_agent": "chatgpt",
            "reviewed_sha": head1, "chatgpt_reply_comment_id": REPLY1_ID,
            "chatgpt_reply_url": _reply_url(REPLY1_ID),
        },
    ))
    q.submit_result("review-1", TaskResult(
        task_id="review-1", status="completed", summary="refuse 1",
        pr_number=PR, verdict="request_changes", findings=["HIGH a.py:1 - bug"],
    ))
    r1_id = _run_fix(q, "review-1", sent=[], comments=[], sha=head1)
    q.dequeue(agent="codex", role="implementer")
    q.record_dispatch(r1_id, agent="codex", channel="dispatcher")
    git("update-ref", f"refs/remotes/origin/{BRANCH}", head2)
    q.submit_result(r1_id, TaskResult(
        task_id=r1_id, status="completed", summary="r1",
        branch=BRANCH, commit=head2, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="review-2", task_type="review", description="Review 2",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": r1_id, "lineage_root_task_id": "impl-1586", "fix_round": 1,
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "implementer_agent": "codex", "reviewer_agent": "chatgpt",
            "reviewed_sha": head2, "chatgpt_reply_comment_id": REPLY2_ID,
            "chatgpt_reply_url": _reply_url(REPLY2_ID),
        },
    ))
    q.submit_result("review-2", TaskResult(
        task_id="review-2", status="completed", summary="refuse 2",
        pr_number=PR, verdict="request_changes", findings=FINDINGS,
    ))
    x1_id = _run_fix(q, "review-2", sent=[], comments=[], sha=head2)
    assert x1_id == f"{fix_task_id('review-2', 2)}-x1"

    shadow.drain(q.db_path)
    with sqlite3.connect(q.db_path) as db:
        adm_raw, dec_raw = db.execute(
            "SELECT admission, decision FROM lineage_facts WHERE task_id=?", (x1_id,)
        ).fetchone()
    admission = json.loads(adm_raw)
    decision = json.loads(dec_raw)
    assert admission["automatic"] is True
    assert admission["proof"]["poster"] == "crew"
    assert decision["code"] == ""
    assert decision["step"] == 2


# ── Case 14 ───────────────────────────────────────────────────────────────────


def _slot_queue(project_dir, cea_mode: str) -> TaskQueue:
    (project_dir / "state.json").write_text(json.dumps({
        "project": PROJECT, "max_open_implement": 1,
    }))
    db = str(project_dir / "tasks.db")
    if cea_mode == "off":
        return TaskQueue(db)
    codes = (frozenset({"IMPLEMENT_SLOT_BUSY"}) if cea_mode == "enforce"
             else frozenset({"RUNTIME_STATE_FORBIDS"}))
    return TaskQueue(
        db,
        cea_config=EngineConfig(mode="test", enforce_codes=codes),
        cea_providers=providers(LiveState(AuthorityState("active"))),
    )


@pytest.mark.parametrize("cea_mode", ["off", "advisory", "enforce"])
def test_case_14_max_open_implement_slot_check(env, cea_mode):
    _q_unused, project_dir, _ = env
    sub = project_dir / f"slot_{cea_mode}"
    sub.mkdir()
    _write_limits(sub, {"auto_first_extra_round": "agent_crew"})
    q = _slot_queue(sub, cea_mode)

    # Drive root -> review-1 while another PR holds the single implement slot:
    # the automatic fix round r1 must STILL be exempt in every CEA mode.
    q.enqueue(TaskRequest(
        task_id="impl-1586", task_type="implement", description="Root build",
        project=PROJECT, branch=BRANCH,
        context={
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "risk_declaration": dict(EXPLICIT_RISK),
            "implementer_agent": "codex", "agent_override": "codex",
            "reviewer_agent": "chatgpt", "crew_run_branch": True,
        },
    ))
    q.submit_result("impl-1586", TaskResult(
        task_id="impl-1586", status="completed", summary="root",
        branch=BRANCH, commit=SHA1, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="other-pr-impl", task_type="implement", description="Other PR work",
        project=PROJECT, branch="agent/other-pr",
        context={"repo": REPO, "issue": 2000, "pr_number": 2000, "risk_tier": 1},
    ))
    q.enqueue(TaskRequest(
        task_id="review-1", task_type="review", description="Review 1",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": "impl-1586", "lineage_root_task_id": "impl-1586",
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "implementer_agent": "codex", "reviewer_agent": "chatgpt",
            "reviewed_sha": SHA1, "chatgpt_reply_comment_id": REPLY1_ID,
            "chatgpt_reply_url": _reply_url(REPLY1_ID),
        },
    ))
    q.submit_result("review-1", TaskResult(
        task_id="review-1", status="completed", summary="refuse 1",
        pr_number=PR, verdict="request_changes", findings=["HIGH a.py:1 - bug"],
    ))
    # Automatic round r1 is exempt even though other-pr-impl is open.
    r1_id = _run_fix(q, "review-1", sent=[], comments=[], sha=SHA1)
    assert r1_id == fix_task_id("review-1", 1)
    q.submit_result(r1_id, TaskResult(
        task_id=r1_id, status="completed", summary="r1",
        branch=BRANCH, commit=SHA2, pr_number=PR,
    ))
    q.enqueue(TaskRequest(
        task_id="review-2", task_type="review", description="Review 2",
        project=PROJECT, branch=BRANCH,
        context={
            "prev_task_id": r1_id, "lineage_root_task_id": "impl-1586", "fix_round": 1,
            "repo": REPO, "issue": ISSUE, "issue_url": ISSUE_URL, "pr_number": PR,
            "risk_tier": 1, "implementer_agent": "codex", "reviewer_agent": "chatgpt",
            "reviewed_sha": SHA2, "chatgpt_reply_comment_id": REPLY2_ID,
            "chatgpt_reply_url": _reply_url(REPLY2_ID),
        },
    ))
    q.submit_result("review-2", TaskResult(
        task_id="review-2", status="completed", summary="refuse 2",
        pr_number=PR, verdict="request_changes", findings=FINDINGS,
    ))

    # Crew x1 is NOT exempt in ANY CEA mode: zero rows, zero admission events,
    # BLOCK/IMPLEMENT_SLOT_BUSY receipt kept, busy notice + exhaustion comment sent.
    sent, comments = [], []
    x1_id = f"{fix_task_id('review-2', 2)}-x1"
    assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
    assert q.get_task(x1_id) is None
    assert _admissions(q) == []
    assert len(sent) == 1 and "IMPLEMENT_SLOT_BUSY" in sent[0]
    assert len(comments) == 1
    with sqlite3.connect(q.db_path) as conn:
        row = conn.execute(
            "SELECT receipt_id FROM authorization_receipts WHERE task_id=? ORDER BY row_id DESC LIMIT 1",
            (x1_id,),
        ).fetchone()
    assert row is not None
    stored_receipt = receipt_by_id(q, row[0])
    assert stored_receipt["decision"] == "BLOCK"
    assert stored_receipt["reason"]["code"] == "IMPLEMENT_SLOT_BUSY"

    # Other ingress (ordinary http.tasks) preserves its existing CEA-mode behaviour.
    other_http = TaskRequest(
        task_id="other-http-impl", task_type="implement", description="Other HTTP PR",
        project=PROJECT, branch="agent/other-http",
        context={
            "repo": REPO, "issue": 2002, "pr_number": 2002,
            "risk_tier": 1, "risk_declaration": dict(EXPLICIT_RISK),
        },
    )
    if cea_mode == "enforce":
        with pytest.raises(AdmissionRefused):
            q.enqueue(other_http, ingress="http.tasks")
        assert q.get_task("other-http-impl") is None
    else:
        assert q.enqueue(other_http, ingress="http.tasks") == "other-http-impl"
        q.submit_result("other-http-impl", TaskResult(
            task_id="other-http-impl", status="completed", summary="other http done",
            branch="agent/other-http", commit=SHA3, pr_number=2002,
        ))

    # Free the slot: crew x1 is admitted with zero new notices or comments.
    q.submit_result("other-pr-impl", TaskResult(
        task_id="other-pr-impl", status="completed", summary="other done",
        branch="agent/other-pr", commit=SHA3, pr_number=2000,
    ))
    free_sent, free_comments = [], []
    assert _run_fix(q, "review-2", sent=free_sent, comments=free_comments) == x1_id
    admitted = q.get_task(x1_id)
    assert admitted is not None and admitted.status == "pending"
    assert len(_admissions(q)) == 1
    assert free_sent == [] and free_comments == []

    # Retry of an admitted x1 row (ingress retry.failed_task) keeps its exemption
    # even when another PR occupies the single implement slot.
    assert q.cancel_with_binding(x1_id, reason="pre_dispatch_retry")[0] is True
    q.enqueue(TaskRequest(
        task_id="other-pr-impl-2", task_type="implement", description="Busy slot again",
        project=PROJECT, branch="agent/other-pr-2",
        context={"repo": REPO, "issue": 2001, "pr_number": 2001, "risk_tier": 1},
    ))
    retry_ctx = pipeline.successor_context(admitted.context)
    retry_ctx.update(original_task_id=x1_id, retry_of=x1_id, retry_attempt=1)
    retry_id = q.enqueue(
        TaskRequest(
            task_id=f"retry-{x1_id}-a1", task_type="implement",
            description=admitted.description, project=PROJECT,
            branch=BRANCH, context=retry_ctx,
        ),
        ingress="retry.failed_task",
        _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
    )
    assert retry_id == f"retry-{x1_id}-a1"
    assert q.get_task_status(retry_id) == "pending"


# ── Case 15 ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad_case", [
    "wrong_comment_id_in_gate",
    "empty_reply_url",
    "mismatched_reply_url",
    "empty_reviewed_sha",
    "empty_rca_text_in_gate",
])
def test_case_15_wrong_finding_or_empty_text_field_refused(env, bad_case):
    q, project_dir, _ = env
    _write_limits(project_dir, {"auto_first_extra_round": "agent_crew"})
    extra_r2 = {}
    if bad_case == "empty_reply_url":
        extra_r2["chatgpt_reply_url"] = ""
    elif bad_case == "mismatched_reply_url":
        extra_r2["chatgpt_reply_url"] = _reply_url(REPLY1_ID)
    elif bad_case == "empty_reviewed_sha":
        extra_r2["reviewed_sha"] = ""
    _setup_second_refusal(q, review2_ctx=extra_r2)

    if bad_case in ("empty_reply_url", "mismatched_reply_url", "empty_reviewed_sha"):
        sent, comments = [], []
        assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
        assert q.get_task(f"{fix_task_id('review-2', 2)}-x1") is None
        assert _admissions(q) == []
        assert len(sent) == 1
        assert len(comments) == 1
        return

    q.record_successor_refusal("review-2", "fix_rounds_exhausted")
    if bad_case == "wrong_comment_id_in_gate":
        # Both review-1's reply id and review-2's request comment id belong to
        # the lineage, but neither is predecessor review-2's reply id.
        q.patch_context("review-2", {"chatgpt_request_comment_id": 8296932600})
        for wrong_id in (REPLY1_ID, 8296932600):
            req = _manual_x1(
                f"crew-wrong-finding-{wrong_id}",
                review_id="review-2",
                finding=str(wrong_id),
                extra_grant={"issued_by": "crew", "decision": _reply_url(wrong_id)},
            )
            with pytest.raises(LineageHumanGateError, match="invalid_technical_extra_round:finding"):
                q.enqueue(req)
            assert q.get_task(f"crew-wrong-finding-{wrong_id}") is None
        assert _admissions(q) == []
    else:
        for field in ("observed", "expected", "root_cause", "corrective_strategy",
                      "evidence_ref", "acceptance", "next_proof"):
            rca = {
                "finding": str(REPLY2_ID),
                "category": "UNKNOWN",
                "observed": "Review refused.",
                "expected": "Head passes.",
                "root_cause": "Unknown.",
                "corrective_strategy": "Reproduce first.",
                "next_proof": "Failing test.",
                "evidence_ref": "review-2",
                "acceptance": "Review approves.",
            }
            rca[field] = ""
            req = _manual_x1(
                f"crew-empty-{field}",
                review_id="review-2",
                finding=str(REPLY2_ID),
                extra_grant={
                    "issued_by": "crew",
                    "decision": _reply_url(REPLY2_ID),
                    "failure_rca": rca,
                },
            )
            with pytest.raises(LineageHumanGateError, match=f"invalid_failure_rca:{field}"):
                q.enqueue(req)
            assert q.get_task(f"crew-empty-{field}") is None
        assert _admissions(q) == []


# ── Shared-cause audit table (#1518 / review-impl-1586-auto-first-extra-round-gm-r0) ──


@pytest.mark.parametrize("place", [
    "queue_slot_cap_local_enforcement",
    "pipeline_admission_refused_winner_race",
    "pipeline_pre_comment_winner_recheck",
    "pipeline_integrity_collision_recheck",
    "pipeline_gate_error_winner_race",
    "queue_delegation_in_txn_off_mode",
    "gate_crew_checks_off_mode",
    "limits_live_string_read",
])
def test_shared_cause_crew_x1_local_invariants_and_winner_recheck(env, monkeypatch, place):
    """One row per PR-diff place audited for the shared cause:
    crew x1 admission must verify authoritative local/persisted state directly
    instead of trusting the CEA receipt gate's allow/refuse outcome.
    """
    _q, project_dir, _gov_dir = env
    sub = project_dir / f"audit_{place}"
    sub.mkdir()
    _write_limits(sub, {"auto_first_extra_round": "agent_crew"})
    x1_id = f"{fix_task_id('review-2', 2)}-x1"

    if place == "queue_slot_cap_local_enforcement":
        for mode in ("off", "advisory", "enforce"):
            mdir = sub / mode
            mdir.mkdir()
            _write_limits(mdir, {"auto_first_extra_round": "agent_crew"})
            q = _slot_queue(mdir, mode)
            _setup_second_refusal(q)
            q.enqueue(TaskRequest(
                task_id="other-pr", task_type="implement", description="Other PR",
                project=PROJECT, branch="agent/other-pr",
                context={"repo": REPO, "issue": 2000, "pr_number": 2000, "risk_tier": 1},
            ))
            sent, comments = [], []
            assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
            assert q.get_task(x1_id) is None
            assert _admissions(q) == []
            assert len(sent) == 1 and "IMPLEMENT_SLOT_BUSY" in sent[0]
            assert len(comments) == 1
            with sqlite3.connect(q.db_path) as conn:
                rid = conn.execute(
                    "SELECT receipt_id FROM authorization_receipts WHERE task_id=? "
                    "ORDER BY row_id DESC LIMIT 1", (x1_id,),
                ).fetchone()[0]
            assert receipt_by_id(q, rid)["reason"]["code"] == "IMPLEMENT_SLOT_BUSY"
            # Free slot admits x1.
            q.submit_result("other-pr", TaskResult(
                task_id="other-pr", status="completed", summary="done",
                branch="agent/other-pr", commit=SHA3, pr_number=2000,
            ))
            free_sent, free_comments = [], []
            assert _run_fix(q, "review-2", sent=free_sent, comments=free_comments) == x1_id
            assert len(_admissions(q)) == 1
            assert free_sent == [] and free_comments == []
        return

    if place in ("pipeline_admission_refused_winner_race", "pipeline_gate_error_winner_race"):
        mode = "enforce" if place == "pipeline_admission_refused_winner_race" else "off"
        expected_exc = AdmissionRefused if mode == "enforce" else LineageHumanGateError

        # 1) Race: 1 free slot, 2 concurrent deliveries synced after initial x1
        # lookup and right before queue.enqueue.
        race_dir = sub / "race"
        race_dir.mkdir()
        _write_limits(race_dir, {"auto_first_extra_round": "agent_crew"})
        q_race = _slot_queue(race_dir, mode)
        _setup_second_refusal(q_race)
        barrier = Barrier(2)
        seen_exc: list[Exception] = []
        orig_enqueue = q_race.enqueue

        def synced_enqueue(task, *args, **kwargs):
            if task.task_id == x1_id:
                barrier.wait()
            try:
                return orig_enqueue(task, *args, **kwargs)
            except Exception as exc:
                if task.task_id == x1_id:
                    seen_exc.append(exc)
                raise

        q_race.enqueue = synced_enqueue
        sent, comments = [], []
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda _: _run_fix(q_race, "review-2", sent=sent, comments=comments),
                range(2),
            ))
        assert sorted(r or "" for r in results) == ["", x1_id]
        assert len(seen_exc) == 1 and isinstance(seen_exc[0], expected_exc)
        if isinstance(seen_exc[0], LineageHumanGateError):
            assert seen_exc[0].reason == TaskQueue.IMPLEMENT_SLOT_BUSY
        with sqlite3.connect(q_race.db_path) as conn:
            x1_rows = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE task_id=?", (x1_id,)
            ).fetchone()[0]
        assert x1_rows == 1
        assert len(_admissions(q_race)) == 1
        assert sent == []
        assert comments == []

        # 2) Control: genuine other-PR busy slot still announces refusal + comment.
        ctrl_dir = sub / "control"
        ctrl_dir.mkdir()
        _write_limits(ctrl_dir, {"auto_first_extra_round": "agent_crew"})
        q_ctrl = _slot_queue(ctrl_dir, mode)
        _setup_second_refusal(q_ctrl)
        q_ctrl.enqueue(TaskRequest(
            task_id="other-pr-control", task_type="implement", description="Other PR",
            project=PROJECT, branch="agent/other-pr-ctrl",
            context={"repo": REPO, "issue": 2003, "pr_number": 2003, "risk_tier": 1},
        ))
        c_sent, c_comments = [], []
        assert _run_fix(q_ctrl, "review-2", sent=c_sent, comments=c_comments) is None
        assert q_ctrl.get_task(x1_id) is None
        assert _admissions(q_ctrl) == []
        assert len(c_sent) == 1 and "IMPLEMENT_SLOT_BUSY" in c_sent[0]
        assert len(c_comments) == 1
        return

    if place == "pipeline_pre_comment_winner_recheck":
        q = TaskQueue(str(sub / "tasks.db"))
        _setup_second_refusal(q)
        orig_get_string = limits.get_string_limit
        interleaved = []

        def win_then_toggle_off(pdir, name):
            if name == "auto_first_extra_round" and not interleaved:
                interleaved.append(True)
                # Another delivery wins and writes x1_id before limits.json toggles off.
                assert _run_fix(q, "review-2", sent=[], comments=[]) == x1_id
                _write_limits(sub, {"auto_first_extra_round": ""})
            return orig_get_string(pdir, name)

        monkeypatch.setattr(limits, "get_string_limit", win_then_toggle_off)
        sent, comments = [], []
        assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
        assert interleaved == [True]
        assert q.get_task(x1_id) is not None
        assert len(_admissions(q)) == 1
        assert sent == []
        assert comments == []
        return

    if place == "pipeline_integrity_collision_recheck":
        q = TaskQueue(str(sub / "tasks.db"))
        _setup_second_refusal(q)
        # Winner commits x1; a racing delivery that passed initial lookup hits
        # TaskAlreadyExistsError and rechecks persisted x1_id before announcing.
        orig_enqueue = q.enqueue
        collided = []

        def commit_then_collide(task, *args, **kwargs):
            if task.task_id == x1_id and not collided:
                collided.append(True)
                orig_enqueue(task, *args, **kwargs)
                raise TaskAlreadyExistsError(task.task_id)
            return orig_enqueue(task, *args, **kwargs)

        q.enqueue = commit_then_collide
        sent, comments = [], []
        assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
        assert collided == [True]
        assert q.get_task(x1_id) is not None
        assert len(_admissions(q)) == 1
        assert sent == []
        assert comments == []
        return

    if place == "queue_delegation_in_txn_off_mode":
        q = TaskQueue(str(sub / "tasks.db"))
        _setup_second_refusal(q)
        orig_precheck = TaskQueue._admission_precheck
        mutated = []

        def clear_limits_after_precheck(self, conn, task, context, **kwargs):
            snap = orig_precheck(self, conn, task, context, **kwargs)
            if task.task_id == x1_id and not mutated:
                mutated.append(True)
                _write_limits(sub, {"auto_first_extra_round": ""})
            return snap

        monkeypatch.setattr(TaskQueue, "_admission_precheck", clear_limits_after_precheck)
        sent, comments = [], []
        assert _run_fix(q, "review-2", sent=sent, comments=comments) is None
        assert q.get_task(x1_id) is None
        assert _admissions(q) == []
        assert len(sent) == 1 and "auto_extra_round_delegation_changed" in sent[0]
        assert len(comments) == 1
        return

    if place == "gate_crew_checks_off_mode":
        q = TaskQueue(str(sub / "tasks.db"))
        _setup_second_refusal(q)
        q.record_successor_refusal("review-2", "fix_rounds_exhausted")
        bad = _manual_x1(
            "crew-off-wrong-finding", review_id="review-2", finding=str(REPLY1_ID),
            extra_grant={"issued_by": "crew", "decision": _reply_url(REPLY1_ID)},
        )
        with pytest.raises(LineageHumanGateError, match="invalid_technical_extra_round:finding"):
            q.enqueue(bad)
        assert q.get_task("crew-off-wrong-finding") is None
        assert _admissions(q) == []
        return

    assert place == "limits_live_string_read"
    assert limits.get_string_limit(sub, "auto_first_extra_round") == "agent_crew"
    _write_limits(sub, {"auto_first_extra_round": ""})
    assert limits.get_string_limit(sub, "auto_first_extra_round") is None
    _write_limits(sub, {"auto_first_extra_round": "agent_crew"})
    assert limits.get_string_limit(sub, "auto_first_extra_round") == "agent_crew"
