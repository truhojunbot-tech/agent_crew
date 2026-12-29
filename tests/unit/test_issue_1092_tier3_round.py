"""A signed #618-style technical grant spends one decision on one reviewed head."""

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
    admit_lineage_extra_round,
    record_lineage_extra_round,
)
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    extra,
    review,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - shared queue fixture
)

CAP = "lineage_tier3_round"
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


@pytest.fixture
def chain(q):
    q.enqueue(task("root", **RISK))
    review(q, "root", reviewed_sha=SHA, **RISK)
    assert (
        auto_enqueue_fix(
            q,
            "review",
            repo=REPO,
            pr_state_fn=lambda _: "open",
            head_sha_fn=lambda _: SHA,
            comment_fn=lambda *a: None,
            coordinator_notify_fn=lambda _: True,
        )
        is None
    )
    return q


def signed_request(tmp_path, monkeypatch, fault=None):
    binding = BINDING.copy()
    if fault in binding:
        binding[fault] += "9"
    decision_id = "|".join(["D-17983-T3", *binding.values()])
    request = extra("x1", **RISK, capability_id=CAP, tier3_decision_id=decision_id)
    now = int(time.time())
    record = {
        "decision_id": decision_id,
        "body_hash": "c" * 64,
        "authority_kind": "technical_self_approval",
        "principals": ["alfred"],
        "effective_at": now,
        "expires_at": now + 48 * 3600,
        "scope": {
            "projects": ["agent_crew"],
            "capabilities": [CAP],
            "capability_id": CAP,
        },
    }
    doc = {"generation": 7, "produced_at": now, "tier": "T0", "decisions": [record]}
    if fault == "none":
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
    wiring = build_wiring(dict(os.environ), db_path=chain.db_path, project="agent_crew")
    queue = TaskQueue(chain.db_path, cea_providers=wiring.providers)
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
    wiring = build_wiring(dict(os.environ), db_path=chain.db_path, project="agent_crew")
    queue = TaskQueue(chain.db_path, cea_providers=wiring.providers)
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
