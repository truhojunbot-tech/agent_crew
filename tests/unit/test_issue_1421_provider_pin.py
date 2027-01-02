"""#1421: allow and validate context.provider_pin to opt out of pool-hold rerouting."""
import json
import uuid
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from agent_crew.cea import signed_receipt
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.role_mapping import provider_pin_refusal
from tests.conftest import gemini_pace_signal
from tests.unit.test_issue_1033_pool_hold import _events
from tests.unit.test_issue_1171_gemini_implement_projects import _app, _post

pytestmark = pytest.mark.gemini_policy
PROJECT = "agent_crew"


def pace(codex="open", claude="open", gemini=0.9):
    data = gemini_pace_signal(gemini)
    data["balance"] = {"numbers": {"admissions_effective": {
        "codex": codex, "claude": claude}}}
    Path(pool_signal.pool_signal_path()).write_text(json.dumps(data))


def setup_crew(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    app, db = _app(tmp_path, PROJECT)
    (tmp_path / PROJECT / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    return app, TaskQueue(db)


def test_post_admits_valid_provider_pin_variants(tmp_path, monkeypatch):
    pace("open", "open", 0.9)
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        bare = _post(client, PROJECT, "pin-bare", "implement", {"provider_pin": "claude"})
        assert bare.status_code == 201, bare.text
        assert q.get_task("pin-bare").context["provider_pin"] == "claude"

        matched_claude = _post(client, PROJECT, "pin-claude", "implement", {
            "provider_pin": "claude",
            "agent_override": "claude",
            "implementer_agent": "claude",
            "reviewer_agent": "codex",
        })
        assert matched_claude.status_code == 201, matched_claude.text

        matched_codex = _post(client, PROJECT, "pin-codex", "implement", {
            "provider_pin": "codex",
            "agent_override": "codex",
            "implementer_agent": "codex",
            "reviewer_agent": "claude",
        })
        assert matched_codex.status_code == 201, matched_codex.text

        matched_gemini = _post(client, PROJECT, "pin-gemini", "implement", {
            "provider_pin": "gemini",
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "reviewer_agent": "codex",
        })
        assert matched_gemini.status_code == 201, matched_gemini.text

        # On a review row, implementer_agent records the PR implementer (distinct from reviewer).
        review = client.post("/tasks", headers={"X-Agent-Crew-Project": PROJECT}, json={
            "task_id": "pin-review",
            "task_type": "review",
            "description": "review",
            "branch": "agent/pin-review",
            "pr_number": 1421,
            "context": {
                "risk_tier": 1,
                "pr_number": 1421,
                "provider_pin": "claude",
                "agent_override": "claude",
                "implementer_agent": "codex",
            },
        })
        assert review.status_code == 201, review.text


@pytest.mark.parametrize("bad_pin", [
    "chatgpt",
    "claude_cloud",
    "agy-claude",
    "CLAUDE",
    " claude ",
    "",
    None,
    True,
    123,
    ["claude"],
    {"provider": "claude"},
])
def test_post_refuses_bad_provider_pin_with_typed_422(tmp_path, monkeypatch, bad_pin):
    pace("open", "open", 0.9)
    app, _ = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        resp = _post(client, PROJECT, "pin-bad", "implement", {"provider_pin": bad_pin})
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert isinstance(detail, str) and detail.startswith("invalid_provider_pin:"), detail


@pytest.mark.parametrize("task_type,ctx,expected_detail", [
    (
        "implement",
        {"provider_pin": "claude", "agent_override": "codex"},
        "invalid_provider_pin:mismatch:agent_override",
    ),
    (
        "implement",
        {"provider_pin": "claude", "implementer_agent": "codex"},
        "invalid_provider_pin:mismatch:implementer_agent",
    ),
    (
        "implement",
        {"provider_pin": "claude", "agent_override": "claude", "implementer_agent": "codex"},
        "invalid_provider_pin:mismatch:implementer_agent",
    ),
    (
        "implement",
        {"provider_pin": "claude", "agent_override": "claude_cloud"},
        "invalid_provider_pin:mismatch:agent_override",
    ),
])
def test_post_refuses_provider_pin_mismatch_with_override_or_implementer(
        tmp_path, monkeypatch, task_type, ctx, expected_detail):
    pace("open", "open", 0.9)
    app, _ = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        resp = _post(client, PROJECT, "pin-mismatch", task_type, ctx)
        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"] == expected_detail


def test_enqueue_ingress_refuses_provider_pin_mismatch(tmp_path, monkeypatch):
    pace("open", "open", 0.9)
    _, q = setup_crew(tmp_path, monkeypatch)
    assert provider_pin_refusal(
        "fix", {"provider_pin": "claude", "implementer_agent": "codex"}
    ) == "invalid_provider_pin:mismatch:implementer_agent"
    with pytest.raises(ValueError, match="invalid_provider_pin:mismatch:implementer_agent"):
        q.enqueue(
            TaskRequest(
                "fix-bad-pin", "implement", "fix", project=PROJECT,
                context={
                    "risk_tier": 1,
                    "fix_round": 1,
                    "provider_pin": "claude",
                    "implementer_agent": "codex",
                },
            ),
            ingress="http.tasks",
        )


def test_post_review_refuses_provider_pin_mismatch_with_agent_override(tmp_path, monkeypatch):
    pace("open", "open", 0.9)
    app, _ = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        resp = client.post("/tasks", headers={"X-Agent-Crew-Project": PROJECT}, json={
            "task_id": "pin-review-mismatch",
            "task_type": "review",
            "description": "review",
            "branch": "agent/pin-review-mismatch",
            "pr_number": 1421,
            "context": {
                "risk_tier": 1,
                "pr_number": 1421,
                "provider_pin": "claude",
                "agent_override": "codex",
                "implementer_agent": "gemini",
            },
        })
        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"] == "invalid_provider_pin:mismatch:agent_override"


def test_pinned_row_parks_under_claude_hold_while_unpinned_reroutes(tmp_path, monkeypatch):
    # Claude is held; codex and gemini are open.
    pace(codex="open", claude="hold", gemini=0.9)
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        pinned = _post(client, PROJECT, "pinned-claude", "implement", {
            "provider_pin": "claude",
            "agent_override": "claude",
            "implementer_agent": "claude",
            "reviewer_agent": "codex",
        })
        assert pinned.status_code == 201, pinned.text

        unpinned = _post(client, PROJECT, "unpinned-claude", "implement", {
            "agent_override": "claude",
            "implementer_agent": "claude",
            "reviewer_agent": "codex",
        })
        assert unpinned.status_code == 201, unpinned.text

        outcome = app.state.apply_pool_signal()
        assert "pinned-claude" in outcome["parked"]
        assert "pinned-claude" not in outcome["resumed"]
        assert "unpinned-claude" in outcome["resumed"]
        assert "unpinned-claude" not in outcome["parked"]

        # Subsequent ticks under the same hold still do not reroute the pinned row.
        for _ in range(2):
            app.state.apply_pool_signal()

        pinned_row = q.get_task("pinned-claude")
        assert pinned_row.status == "waiting_pool"
        assert pinned_row.context["agent_override"] == "claude"
        assert pinned_row.context["implementer_agent"] == "claude"
        assert pinned_row.context["provider_pin"] == "claude"
        assert not _events(q, "pinned-claude", "provider_rerouted")

        unpinned_row = q.get_task("unpinned-claude")
        assert unpinned_row.status == "pending"
        assert unpinned_row.context["agent_override"] in ("codex", "gemini")
        assert unpinned_row.context["implementer_agent"] == unpinned_row.context["agent_override"]
        moves = _events(q, "unpinned-claude", "provider_rerouted")
        assert len(moves) == 1 and moves[0]["from"] == "claude"

        # Once Claude opens, the pinned row resumes on Claude.
        pace(codex="open", claude="open", gemini=0.9)
        resumed = app.state.apply_pool_signal()
        assert "pinned-claude" in resumed["resumed"]
        resumed_row = q.get_task("pinned-claude")
        assert resumed_row.status == "pending"
        assert resumed_row.context["agent_override"] == "claude"
        assert q.dequeue(
            role="implementer", agent=unpinned_row.context["agent_override"]
        ).task_id == "unpinned-claude"
        assert q.dequeue(role="implementer", agent="claude").task_id == "pinned-claude"


def test_http_gemini_pinned_row_parks_without_reroute_while_unpinned_moves(tmp_path, monkeypatch):
    # Gemini is held at enqueue; codex and claude are open.
    pace(codex="open", claude="open", gemini=0.033)
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        pinned = _post(client, PROJECT, "pinned-gemini", "implement", {
            "provider_pin": "gemini",
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "reviewer_agent": "codex",
        })
        assert pinned.status_code == 201, pinned.text
        pinned_row = q.get_task("pinned-gemini")
        assert pinned_row.status == "waiting_pool"
        assert pinned_row.context["agent_override"] == "gemini"
        assert pinned_row.context["implementer_agent"] == "gemini"
        assert not _events(q, "pinned-gemini", "provider_rerouted")

        unpinned = _post(client, PROJECT, "unpinned-gemini", "implement", {
            "agent_override": "gemini",
            "implementer_agent": "gemini",
            "reviewer_agent": "codex",
        })
        assert unpinned.status_code == 201, unpinned.text
        unpinned_row = q.get_task("unpinned-gemini")
        assert unpinned_row.status == "pending"
        assert unpinned_row.context["agent_override"] == "codex"
        assert len(_events(q, "unpinned-gemini", "provider_rerouted")) == 1


def test_signed_dispatch_receipt_binding_still_blocks_unpinned_reroute(tmp_path, monkeypatch):
    pace(codex="open", claude="hold", gemini=0.9)
    app, q = setup_crew(tmp_path, monkeypatch)
    with TestClient(app) as client:
        resp = _post(client, PROJECT, "signed-unpinned", "implement", {
            "agent_override": "claude",
            "implementer_agent": "claude",
            "reviewer_agent": "codex",
        })
        assert resp.status_code == 201, resp.text
        row = q.get_task("signed-unpinned")
        key = Ed25519PrivateKey.generate()
        receipt = {
            "task_id": "signed-unpinned",
            "receipt_id": str(uuid.uuid4()),
            "decision": "ALLOW",
            "provenance": {},
        }
        digest = signed_receipt.payload_hash(
            task_type=row.task_type,
            branch=row.branch,
            description=row.description,
            context=row.context,
        )
        signed = signed_receipt.sign(receipt, key, payload=digest, build_commit="abc123")
        monkeypatch.setattr(
            TaskQueue, "_cea_receipt_for_task_on",
            lambda self, conn, task_id: (signed["receipt_id"], signed),
        )
        outcome = app.state.apply_pool_signal()
        assert "signed-unpinned" in outcome["parked"]
        assert "signed-unpinned" not in outcome["resumed"]
        after = q.get_task("signed-unpinned")
        assert after.status == "waiting_pool"
        assert after.context["agent_override"] == "claude"
        assert not _events(q, "signed-unpinned", "provider_rerouted")

    # provider_pin is bound into payload_hash (not volatile).
    assert "provider_pin" not in signed_receipt.VOLATILE_CONTEXT
    h_unpinned = signed_receipt.payload_hash(
        task_type="implement", branch="agent/x", description="fix",
        context={"agent_override": "claude"},
    )
    h_pinned = signed_receipt.payload_hash(
        task_type="implement", branch="agent/x", description="fix",
        context={"agent_override": "claude", "provider_pin": "claude"},
    )
    assert h_unpinned != h_pinned
