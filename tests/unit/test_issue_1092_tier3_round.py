"""Tier-3 grants spend one tier decision per reviewed head alongside any design authority."""

import base64
import hashlib
import json
import os
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from agent_crew.cea.wiring import build_wiring
from agent_crew.lineage_human_gate import (
    LineageHumanGateError,
    _project_rows,
    admit_lineage_extra_round,
    check_design_route,
    record_lineage_extra_round,
    superseded_cap_history,
)
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    design,
    exhausted,
    extra,
    refuse,
    review,
    signed_queue,
    signer_map,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    decision_id as design_id,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - shared queue fixture
)
from tests.unit.test_issue_1216_supersede_rca_gate import corrective
from tests.unit.test_issue_1296_successor_identity import BINDING as REPLACEMENT
from tests.unit.test_issue_1296_successor_identity import named

CAP = "lineage_tier3_round"
DESIGN_CAP = "lineage_design_round"
SHA = "a" * 40
BINDING = {
    "repo": REPO,
    "issue": "1081",
    "pr_number": "1090",
    "root_task_id": "root",
    "review_task_id": "review",
    "reviewed_sha": SHA,
    "admitted_task_id": "x1",
}
RISK = {
    "risk_tier": 3,
    "human_gate_required": True,
    "requires_human_gate": True,
    "risk_declaration": {
        "declaration_source": "explicit",
        "safety_or_live_change": True,
        "human_gate_required": True,
        "requires_human_gate": True,
    },
}


@pytest.fixture(autouse=True)
def offline_comments(monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)


@pytest.fixture
def chain(q):
    q.enqueue(task("root", **RISK))
    refused_review(q, "root", "review", SHA)
    return q


def refused_review(q, parent, name, head):
    review(q, parent, name, reviewed_sha=head, **RISK)
    assert (
        auto_enqueue_fix(
            q,
            name,
            repo=REPO,
            pr_state_fn=lambda _: "open",
            head_sha_fn=lambda _: head,
            comment_fn=lambda *a: None,
            coordinator_notify_fn=lambda _: True,
        )
        is None
    )


def signed_request(tmp_path, monkeypatch, fault=None, *, request=None, kind=None, dr=None, head=SHA,
                   projects=("agent_crew",), principals=("agent_crew",)):
    signer_map(tmp_path, monkeypatch)
    if request is None:
        request = extra("x1", capability_id=CAP)
    binding = dict(BINDING, reviewed_sha=head, review_task_id=request.context["prev_task_id"],
                   admitted_task_id=request.task_id)
    if fault in binding:
        binding[fault] += "9"
    decision_id = "|".join(["D-17983-T3", *binding.values()])
    if kind:
        decision_id += "|" + kind
    request.context.update(**RISK, tier3_decision_id=decision_id)
    now = int(time.time())
    record = {
        "decision_id": decision_id,
        "body_hash": "c" * 64,
        "authority_kind": "technical_self_approval",
        "principals": list(principals),
        "effective_at": now,
        "expires_at": now + 48 * 3600,
        "scope": {
            "projects": list(projects),
            "capabilities": [CAP],
            "capability_id": CAP,
        },
    }
    doc = {"generation": 7, "produced_at": now, "tier": "T0", "decisions": [record]}
    if dr and fault != "missing_dr":
        doc["decisions"].append(dict(
            record, decision_id=dr, body_hash="d" * 64,
            scope=dict(record["scope"], capabilities=[DESIGN_CAP], capability_id=DESIGN_CAP),
        ))
    if fault == "wrong_repo":
        record["scope"]["repo"] = "other/repo"
    elif fault == "none":
        request.context.pop("tier3_decision_id")
    elif fault == "expired":
        record["expires_at"] = now - 1
    elif fault == "long":
        record["effective_at"] -= 1
    elif fault == "future":
        record["effective_at"] += 60
    elif fault == "undated":
        record.pop("effective_at")
    elif fault == "principal":
        record["principals"] = ["someone"]
    elif fault == "kind":
        record["authority_kind"] = "owner"
    elif fault == "capability":
        record["scope"]["capabilities"] = ["lineage_design_round"]
    elif fault == "project":
        record["scope"]["projects"] = ["other"]
    elif fault == "ambiguous":
        doc["decisions"].append(record)
    elif fault == "superseded":
        doc["decisions"].append(
            {"decision_id": "new", "body_hash": "d" * 64, "supersedes": [decision_id]}
        )
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    if fault != "unsigned":
        doc["signature"] = {
            "ed25519": {
                "key_id": hashlib.sha256(public).hexdigest()[:16],
                "value": base64.b64encode(key.sign(body)).decode(),
            }
        }
    if fault == "tampered":
        doc["generation"] += 1
    for name, content in [("PATH", json.dumps(doc).encode()), ("PUBKEY_FILE", public)]:
        path = tmp_path / name
        path.write_bytes(content)
        monkeypatch.setenv("AGENT_CREW_CEA_SNAPSHOT_" + name, str(path))
    monkeypatch.setenv("AGENT_CREW_CEA_SNAPSHOT_HWM_FILE", str(tmp_path / "hwm"))
    return request


def admissions(queue):
    return [
        e
        for e in queue.get_exec_state("root")["events"]
        if e["event"] == "lineage_extra_round_admitted"
    ]


@pytest.mark.parametrize(
    "fault,reason",
    [
        *((field, "tier3_authority:binding_mismatch:" + field) for field in BINDING),
        ("expired", "tier3_authority:expired"),
        ("long", "tier3_authority:invalid_decision"),
        ("future", "tier3_authority:invalid_decision"),
        ("undated", "tier3_authority:invalid_decision"),
        ("superseded", "tier3_authority:superseded"),
        ("principal", "tier3_authority:invalid_principal"),
        ("project", "tier3_authority:missing_or_ambiguous"),
        ("kind", "tier3_authority:invalid_decision"),
        ("capability", "tier3_authority:invalid_decision"),
        ("withdrawn", "tier3_authority:unverified"),
        ("incoming_cascade", "owner_gate"),
        ("ambiguous", "tier3_authority:missing_or_ambiguous"),
        ("unsigned", "tier3_authority:unverified"),
        ("tampered", "tier3_authority:unverified"),
        ("none", "owner_gate"),
        ("used", "tier3_authority:already_used"),
        ("owner_gate", "owner_gate"),
        ("owner_status", "owner_gate"),
        ("owner_conflict", "owner_gate"),
        ("cea_cascade", "owner_gate"),
        ("external_impact", "excluded_capability"),
        ("irreversible", "excluded_capability"),
        ("capability_tags", "excluded_or_unknown_capability:orders"),
        ("nonexplicit", "unknown_capability"),
        ("missing", "unknown_capability"),
        ("moving_head", "tier3_authority:binding_mismatch:reviewed_sha"),
        (None, None),
    ],
)
def test_tier3_round(chain, tmp_path, monkeypatch, fault, reason):
    request = signed_request(tmp_path, monkeypatch, fault)
    queue = wired_queue(chain)
    flags = {
        "owner_gate": "HOLD",
        "owner_status": "STOP",
        "owner_conflict": True,
        "cea_cascade": {"human_gate_required": True},
        "external_impact": True,
        "irreversible": True,
        "capability_tags": ["orders"],
    }
    if fault in flags:
        queue.patch_context("root", {fault: flags[fault]})
    elif fault == "nonexplicit":
        queue.patch_context(
            "review",
            {
                "risk_declaration": dict(
                    RISK["risk_declaration"], declaration_source="heuristic"
                )
            },
        )
    elif fault == "missing":
        request.context.pop("risk_declaration")
    elif fault == "incoming_cascade":
        request.context["cea_cascade"] = flags["cea_cascade"]
    elif fault == "withdrawn":
        precheck = queue._admission_precheck

        def withdraw(*args, **kwargs):
            result = precheck(*args, **kwargs)
            (tmp_path / "PATH").unlink()
            return result

        monkeypatch.setattr(queue, "_admission_precheck", withdraw)
    elif fault == "moving_head":
        monkeypatch.setattr(TaskQueue, "_resolve_implement_head", lambda *a: "b" * 40)
    elif fault == "used":
        assert queue.enqueue(request) == "x1"
    if reason:
        with pytest.raises(LineageHumanGateError) as caught:
            queue.enqueue(request)
        assert caught.value.reason == reason
        assert len(admissions(queue)) == int(fault == "used")
        return
    assert queue.enqueue(request) == "x1"
    (event,) = admissions(queue)
    assert event["tier3_decision_id"] == request.context["tier3_decision_id"]
    assert len(event["tier3_decision_id"].split("|")) == 8
    assert event["tier3_policy_generation"] == 7
    assert queue.get_task("x1").context["risk_tier"] == 3


def test_http_tier3_round(chain, tmp_path, monkeypatch):
    request = signed_request(tmp_path, monkeypatch)
    decision = request.context.pop("tier3_decision_id")
    headers = {"X-Agent-Crew-Project": "agent_crew"}
    with TestClient(create_app(str(chain.db_path), project="agent_crew")) as client:
        response = client.post("/tasks", json=request.__dict__, headers=headers)
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["reason"] == "owner_gate"
        request.context["tier3_decision_id"] = decision
        request.context["risk_declaration"] = {"declaration_source": "heuristic"}
        response = client.post("/tasks", json=request.__dict__, headers=headers)
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["reason"] == "unknown_capability"
        request.context["risk_declaration"] = RISK["risk_declaration"]
        response = client.post("/tasks", json=request.__dict__, headers=headers)
        assert response.status_code == 201, response.text
    (event,) = admissions(chain)
    assert event["tier3_decision_id"] == decision


def test_dry_run_and_locked_recheck(chain, tmp_path, monkeypatch):
    request = signed_request(tmp_path, monkeypatch)
    queue = wired_queue(chain)
    snapshot = queue._round_snapshot(request, request.context, "agent_crew")
    args = {
        "project": "agent_crew",
        "pr_number": 1090,
        "issue_number": 1081,
        "task_id": "x1",
        "task_context": request.context,
        "record": False,
    }
    with queue._connect() as conn:
        with pytest.raises(LineageHumanGateError, match="tier3_authority:unverified"):
            admit_lineage_extra_round(conn, **args)
        grant = admit_lineage_extra_round(conn, verified_snapshot=snapshot, **args)
        assert not admissions(queue)
        conn.execute("BEGIN IMMEDIATE")
        with monkeypatch.context() as patch:
            patch.setattr(time, "time", lambda: snapshot.produced_at + 48 * 3600)
            with pytest.raises(LineageHumanGateError, match="tier3_authority:expired"):
                record_lineage_extra_round(conn, grant, verified_snapshot=snapshot)
        record_lineage_extra_round(conn, grant, verified_snapshot=snapshot)
        with pytest.raises(LineageHumanGateError, match="tier3_authority:already_used"):
            record_lineage_extra_round(conn, grant, verified_snapshot=snapshot)
    assert len(admissions(queue)) == 1


def wired_queue(q):
    wiring = build_wiring(dict(os.environ), db_path=q.db_path, project="agent_crew")
    return TaskQueue(q.db_path, cea_providers=wiring.providers)


@pytest.fixture
def after_two(q, tmp_path, monkeypatch):
    q.enqueue(task("root", **RISK))
    refused_review(q, "root", "review", "c" * 40)
    for task_id, parent, finding, head, next_review, next_head in [
        ("x1", "review", "c111", "c" * 40, "review2", "b" * 40),
        ("x2", "review2", "c222", "b" * 40, "review3", SHA),
    ]:
        path = tmp_path / task_id
        path.mkdir()
        request = extra(task_id, parent, finding, capability_id=CAP)
        signed_request(path, monkeypatch, request=request, head=head)
        assert wired_queue(q).enqueue(request) == task_id
        refused_review(q, task_id, next_review, next_head)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: SHA)
    return q


DR = design_id(REPO, "1081", "root", "review3", "333", "third", "7671297929")


def signed_design(tmp_path, monkeypatch, fault=None):
    return signed_request(
        tmp_path, monkeypatch, fault, request=design("third", "review3"),
        kind=None if fault == "plain" else "design_round", dr=DR,
    )


def test_design_spends_both_decisions_once(after_two, tmp_path, monkeypatch):
    request = signed_design(tmp_path, monkeypatch)
    queue = wired_queue(after_two)
    assert queue.enqueue(request) == "third"
    (event,) = admissions(queue)[2:]
    assert event["tier3_decision_id"] == request.context["tier3_decision_id"]
    assert event["design_decision_id"] == DR
    assert event["tier3_policy_hash"] == event["design_policy_hash"] == queue._round_snapshot(
        request, request.context, "agent_crew"
    ).hash
    assert event["tier3_policy_generation"] == event["design_policy_generation"] == 7
    with pytest.raises(LineageHumanGateError, match="tier3_authority:already_used"):
        queue.enqueue(request)
    assert len(admissions(queue)) == 3


@pytest.fixture
def stopped_child(q, monkeypatch):
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: SHA)
    exhausted(q)
    q.patch_context("review", {"reviewed_sha": SHA})
    q.enqueue(extra("xr1"))
    q.submit_result("xr1", TaskResult(
        task_id="xr1", status="needs_human", summary=f"Stopped at {SHA}", commit=SHA,
    ))
    q.record_exec_event("xr1", "commit_recorded", commit_sha=SHA, summary=f"At {SHA[:9]}")
    return q


def test_named_needs_human_replacement_stays_spent(stopped_child, tmp_path):
    queue = signed_queue(stopped_child, tmp_path, binding=REPLACEMENT, principals=["agent_crew"])
    assert queue.enqueue(named()) == "rep"
    child, replacement = admissions(queue)
    assert replacement["replaces_task_id"] == child["admitted_task_id"] == "xr1"
    assert replacement["replacement_kind"] == "named_post_spawn"
    with queue._connect() as conn:
        parsed = _project_rows(conn, "agent_crew")
        by_id = {row["task_id"]: (row, ctx) for row, ctx, *_ in parsed}
        history, _ = superseded_cap_history(conn, parsed, by_id, {"root"})
    assert history["extra_rounds"] == 2


@pytest.mark.parametrize("fault,reason", [
    ("none", "owner_gate"),
    ("missing_dr", "design_authority:missing_or_ambiguous"),
    ("plain", "tier3_authority:binding_mismatch:grant_kind"),
    ("expired", "tier3_authority:expired"),
    ("superseded", "tier3_authority:superseded"),
    ("wrong_repo", "tier3_authority:missing_or_ambiguous"),
    ("unsigned", "tier3_authority:unverified"),
    *((field, "tier3_authority:binding_mismatch:" + field) for field in BINDING),
])
def test_design_requires_both_signatures(after_two, tmp_path, monkeypatch, fault, reason):
    request = signed_design(tmp_path, monkeypatch, fault)
    queue = wired_queue(after_two)
    with pytest.raises(LineageHumanGateError) as caught:
        queue.enqueue(request)
    assert caught.value.reason == reason
    assert len(admissions(queue)) == 2


@pytest.mark.parametrize("kind,reviewer,reason", [
    ("design_round", "chatgpt", "tier3_authority:binding_mismatch:grant_kind"),
    ("corrective_round", "claude", "corrective_round:reviewer_not_independent"),
    ("corrective_round", "chatgpt", None),
])
def test_tier3_corrective_rules(after_two, tmp_path, monkeypatch, kind, reviewer, reason):
    request = corrective(capability_id=CAP, reviewer_agent=reviewer,
                         model_escalation={"claude": "claude-fable-5-1"})
    signed_request(tmp_path, monkeypatch, request=request, kind=kind)
    queue = wired_queue(after_two)
    if reason:
        with pytest.raises(LineageHumanGateError, match=reason):
            queue.enqueue(request)
        assert len(admissions(queue)) == 2
    else:
        assert queue.enqueue(request) == "corr"
        assert admissions(queue)[-1]["grant_kind"] == "corrective_round"


@pytest.mark.parametrize("source", ["commit", "commit_sha", "result_commit", "event", "event_sha", "event_summary", "summary",
                                    "moved", "unknown", "missing_admission"])
def test_needs_human_requires_unchanged_head(stopped_child, tmp_path, monkeypatch, source):
    queue = signed_queue(stopped_child, tmp_path, binding=REPLACEMENT, principals=["agent_crew"])
    other = "b" * 40
    reason = "commit_recorded"
    if source in ("moved", "unknown"):
        monkeypatch.setattr(TaskQueue, "_resolve_implement_head",
                            lambda *a: other if source == "moved" else "")
        reason = "unknown_or_moved_pr_head" if source == "moved" else "unknown_pr_head"
    elif source == "missing_admission":
        with queue._connect() as conn:
            conn.execute("UPDATE tasks SET context=json_remove(context,'$.admission_head_sha') "
                         "WHERE task_id='xr1'")
        reason = "unknown_or_moved_pr_head"
    elif source == "event":
        queue.record_exec_event("xr1", "progress", commit=other)
    elif source == "event_sha":
        queue.record_exec_event("xr1", "commit", sha=other)
    elif source == "event_summary":
        queue.record_exec_event("xr1", "result_posted", summary=f"pushed {other}")
    elif source == "summary":
        with queue._connect() as conn:
            conn.execute("UPDATE tasks SET summary=? WHERE task_id='xr1'",
                         (f"started at {SHA}, pushed {other[:9]}",))
    else:
        queue.patch_context("xr1", {source: other})
    with pytest.raises(LineageHumanGateError, match="invalid_replacement_target:" + reason):
        queue.enqueue(named())
    assert len(admissions(queue)) == 1


@pytest.mark.parametrize("context", [{}, {"replaces_task_id": "xr1"}])
def test_needs_human_unsigned_review_stays_used(stopped_child, context):
    with pytest.raises(LineageHumanGateError, match="review_already_used"):
        stopped_child.enqueue(extra("rep", **context))


@pytest.mark.parametrize("kind", ["named_replacement", "design_round", None])
def test_tier3_named_replacement(stopped_child, tmp_path, monkeypatch, kind):
    request = signed_request(tmp_path, monkeypatch, request=named(), kind=kind,
                             dr=design_id(*REPLACEMENT))
    queue = wired_queue(stopped_child)
    if kind == "named_replacement":
        assert queue.enqueue(request) == "rep"
        assert admissions(queue)[-1]["replacement_kind"] == "named_post_spawn"
    else:
        with pytest.raises(LineageHumanGateError, match="tier3_authority:binding_mismatch:grant_kind"):
            queue.enqueue(request)


@pytest.mark.parametrize("kind", ["terminal_cause_round", "design_rebuild_round"])
def test_tier3_disallowed_grant_kinds(chain, tmp_path, monkeypatch, kind):
    request = signed_request(tmp_path, monkeypatch, kind=kind)
    request.context["technical_extra_round"]["grant_kind"] = kind
    with pytest.raises(LineageHumanGateError, match="tier3_authority:invalid_decision"):
        wired_queue(chain).enqueue(request)
    assert not admissions(chain)


def test_design_preview_recheck_and_dispatch(after_two, tmp_path, monkeypatch):
    from dataclasses import replace

    request = signed_design(tmp_path, monkeypatch)
    queue = wired_queue(after_two)
    snapshot = queue._round_snapshot(request, request.context, "agent_crew")
    args = {"project": "agent_crew", "pr_number": 1090, "issue_number": 1081,
            "task_id": "third", "task_context": request.context, "record": False}
    with queue._connect() as conn:
        receipt = {"provenance": {"intent_identity": {"capability_id": CAP}}}
        with pytest.raises(LineageHumanGateError, match="design_capability_mismatch"):
            admit_lineage_extra_round(conn, **args, verified_snapshot=snapshot,
                                      admitted_receipt=receipt)
        receipt["provenance"]["intent_identity"]["capability_id"] = DESIGN_CAP
        grant = admit_lineage_extra_round(conn, **args, verified_snapshot=snapshot,
                                         admitted_receipt=receipt)
        for missing, authority in [(DR, "design"), (request.context["tier3_decision_id"], "tier3")]:
            partial = replace(snapshot, in_scope=tuple(
                rev for rev in snapshot.in_scope if rev.decision_id != missing
            ))
            with pytest.raises(LineageHumanGateError, match=authority + "_authority:missing"):
                admit_lineage_extra_round(conn, **args, verified_snapshot=partial)
            conn.execute("BEGIN IMMEDIATE")
            with pytest.raises(LineageHumanGateError, match=authority + "_authority:missing"):
                record_lineage_extra_round(conn, grant, verified_snapshot=partial)
            conn.rollback()
    assert len(admissions(queue)) == 2
    assert queue.enqueue(request) == "third"
    context = queue.get_task("third").context
    with queue._connect() as conn:
        check_design_route(conn, "third", context, "codex")
        with pytest.raises(LineageHumanGateError, match="tier3_authority:invalid_decision"):
            check_design_route(conn, "third", dict(context, capability_id=CAP), "codex")
        changed = dict(context, tier3_decision_id=context["tier3_decision_id"].replace(SHA, "b" * 40))
        with pytest.raises(LineageHumanGateError, match="tier3_authority:invalid_decision"):
            check_design_route(conn, "third", changed, "codex")
        with pytest.raises(LineageHumanGateError, match="owner_gate"):
            check_design_route(conn, "third", dict(context, owner_gate="HOLD"), "codex")
    assert queue.dequeue(agent="codex", role="implementer").task_id == "third"
    assert queue.record_dispatch("third", agent="codex", channel="api", raise_on_error=True)
    assert len(admissions(queue)) == 3


def start_second_round(q, monkeypatch, head=SHA):
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    exhausted(q)
    q.enqueue(extra("first"))
    review(q, "first", "review2")
    refuse(q, "review2")
    q.patch_context("review2", {"reviewed_sha": head})
    q.enqueue(extra("second", "review2", "c222"))


def replace_second_round(tmp_path, monkeypatch, fault=None):
    if fault == "plain_limit":
        request = extra("third", "review2", "c222", capability_id=DESIGN_CAP)
        kind = "named_replacement"
    elif fault in ("weak_suffix", "corrective"):
        request = corrective("third", "review2", "c222", capability_id=DESIGN_CAP,
                             model_escalation={"claude": "claude-fable-5-1"})
        kind = "named_replacement" if fault == "weak_suffix" else "corrective_round"
    else:
        request = design("third", "review2", finding="c222")
        kind = "design_round"
    request.context["replaces_task_id"] = "second"
    grant = request.context["technical_extra_round"]
    grant.update(authorizer="agent_crew", replaces_task_id="second")
    grant["failure_rca"]["evidence_ref"] = "second"
    reconciliation = ("7671297929",) if kind == "design_round" else ()
    dr = design_id("replace", REPO, "1081", "root", "review2", "222",
                   "second", "third", *reconciliation)
    return signed_request(tmp_path, monkeypatch, fault, request=request, kind=kind, dr=dr), dr


def test_design_replaces_stopped_second_round(q, tmp_path, monkeypatch):
    start_second_round(q, monkeypatch)
    q.submit_result("second", TaskResult(task_id="second", status="needs_human",
                                        summary="Stopped for design reconciliation"))
    request, dr = replace_second_round(tmp_path, monkeypatch)
    queue = wired_queue(q)
    assert queue.enqueue(request) == "third"
    (event,) = admissions(queue)[2:]
    assert event["design_decision_id"] == dr
    assert event["tier3_decision_id"].endswith("|design_round")
    assert event["replacement_kind"] == "named_post_spawn"


def design_after_second(q, tmp_path, monkeypatch, *, void):
    start_second_round(q, monkeypatch, head="b" * 40)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: SHA)
    review(q, "second", "review3")
    refuse(q, "review3")
    q.patch_context("review3", {"reviewed_sha": SHA})
    if void:
        # The old decision and reconciliation stay spent even when the slot is restored.
        old = design("old", "review3", comment=111)
        path = tmp_path / "old"
        path.mkdir()
        signed_request(path, monkeypatch, request=old, kind="design_round",
                       dr=design_id(REPO, "1081", "root", "review3", "333", "old", "111"))
        queue = wired_queue(q)
        assert queue.enqueue(old) == "old"
        assert queue.force_fail_pending("old", "no_artifact", {"kind": "no_artifact"}) == "implement"
    request = signed_design(tmp_path, monkeypatch)
    if void:
        request.context["replaces_task_id"] = "old"
    return request, DR


def stop_second_round(q, monkeypatch, case):
    start_second_round(q, monkeypatch)
    other = "b" * 40
    q.submit_result("second", TaskResult(
        task_id="second", status="needs_human", summary="Stopped",
        commit=other if case in ("submitted", "outbox") else SHA,
        error_info={"commit": other if case in ("submitted", "outbox_error") else SHA},
    ))
    # Isolate each durable copy so one cannot mask a missing check on the other.
    with q._connect() as conn:
        if case in ("task_error", "outbox_error", "bad_error"):
            raw = {"task_error": json.dumps({"commit": other}), "outbox_error": "{}", "bad_error": "{"}
            conn.execute("UPDATE tasks SET error_info=? WHERE task_id='second'", (raw[case],))
        elif case in ("bad_outbox", "duplicate_key", "bad_shape"):
            raw = {"bad_outbox": "{", "duplicate_key": '{"commit":"other","commit":""}',
                   "bad_shape": '{"error_info":[]}'}
            conn.execute("UPDATE cascade_outbox SET result_json=? WHERE parent_task_id='second'", (raw[case],))


@pytest.mark.parametrize("case,reason", [
    ("submitted", "invalid_replacement_target:commit_recorded"),
    ("outbox", "invalid_replacement_target:commit_recorded"),
    ("task_error", "invalid_replacement_target:commit_recorded"),
    ("outbox_error", "invalid_replacement_target:commit_recorded"),
    ("bad_outbox", "invalid_replacement_target:invalid_result_json"),
    ("duplicate_key", "invalid_replacement_target:invalid_result_json"),
    ("bad_shape", "invalid_replacement_target:invalid_error_info"),
    ("bad_error", "invalid_replacement_target:invalid_error_info"),
    ("plain_limit", "extra_rounds_exhausted"),
    ("weak_suffix", "tier3_authority:binding_mismatch:grant_kind"),
    ("wrong_capability", "tier3_authority:invalid_decision"),
    ("wrong_receipt", "invalid_technical_extra_round:design_capability_mismatch"),
    ("expired", "tier3_authority:expired"),
    ("missing_dr", "design_authority:missing_or_ambiguous"),
    ("corrective", None),
    ("void", None),
    ("named", None),
    ("ordinary", None),
])
def test_round_evidence(q, tmp_path, monkeypatch, case, reason):
    if case in ("void", "ordinary"):
        request, dr = design_after_second(q, tmp_path, monkeypatch, void=case == "void")
    else:
        stop_second_round(q, monkeypatch, case)
        request, dr = replace_second_round(tmp_path, monkeypatch, case)
        if case == "wrong_capability":
            request.context["capability_id"] = CAP
    queue = wired_queue(q)
    before = len(admissions(queue))
    if reason:
        with pytest.raises(LineageHumanGateError) as caught:
            if case == "wrong_receipt":
                snapshot = queue._round_snapshot(request, request.context, "agent_crew")
                receipt = {"provenance": {"intent_identity": {"capability_id": CAP}}}
                with queue._connect() as conn:
                    admit_lineage_extra_round(
                        conn, project="agent_crew", pr_number=1090, issue_number=1081,
                        task_id="third", task_context=request.context, record=False,
                        current_pr_head=SHA, verified_snapshot=snapshot, admitted_receipt=receipt,
                    )
            else:
                queue.enqueue(request)
        assert caught.value.reason == reason
        assert len(admissions(queue)) == before
        return

    assert queue.enqueue(request) == "third"
    event = admissions(queue)[-1]
    assert event["design_decision_id"] == dr
    assert event["tier3_decision_id"] == request.context["tier3_decision_id"]
    assert event["design_policy_hash"] == event["tier3_policy_hash"]
    expected = {"void": "void_predispatch", "ordinary": None}.get(case, "named_post_spawn")
    assert event.get("replacement_kind") == expected
    agent = "claude" if case == "corrective" else "codex"
    claimed = queue.dequeue(agent=agent, role="implementer")
    assert claimed is not None and claimed.task_id == "third"
    assert queue.record_dispatch("third", agent=agent, channel="api", raise_on_error=True)
    assert len(admissions(queue)) == before + 1
    context = queue.get_task("third").context
    with queue._connect() as conn:
        with pytest.raises(LineageHumanGateError, match="tier3_authority:invalid_decision"):
            check_design_route(conn, "third", dict(context, replaces_task_id="other"), agent)
        grant = dict(context["technical_extra_round"], replaces_task_id="other")
        with pytest.raises(LineageHumanGateError, match="tier3_authority:invalid_decision"):
            check_design_route(conn, "third", dict(context, technical_extra_round=grant), agent)
