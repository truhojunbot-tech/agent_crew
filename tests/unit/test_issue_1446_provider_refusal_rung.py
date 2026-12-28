"""#1446 & #1324: no-work provider refusals must not spend a lineage rung."""
import asyncio
import base64
import hashlib
import itertools
import json
import sqlite3
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew import server
from agent_crew.failure_kind import (
    FailureKind,
    classify_provider_record,
    content_policy_refusal_code,
    provider_failure_from_log,
    provider_no_work_failure_code,
    provider_num_turns_from_log,
)
from agent_crew.protocol import TaskResult
from agent_crew.queue import AdmissionRefused, TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    decision_id,
    denied,
    exhausted,
    extra,
    refuse,
    review,
)
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - expose shared pytest fixture
)
from tests.unit.test_issue_1296_successor_identity import HEAD_A, HEAD_B
from tests.unit.test_issue_1339_design_corrective import (
    design_queue as design_queue,  # noqa: PLC0414 - expose shared pytest fixture
)
from tests.unit.test_issue_1339_design_corrective import (
    offline_comments as offline_comments,  # noqa: PLC0414 - expose shared pytest fixture
)
from tests.unit.test_issue_1391_terminal_cause_round import (
    corrected as corrected,  # noqa: PLC0414 - expose shared pytest fixture
)
from tests.unit.test_issue_1391_terminal_cause_round import (
    spent as spent,  # noqa: PLC0414 - expose shared pytest fixture
)
from tests.unit.test_issue_1391_terminal_cause_round import terminal

HEAD_C = "c" * 40


def _releases(queue: TaskQueue) -> list[dict]:
    return [
        e for e in queue.get_exec_state("root")["events"]
        if e["event"] == "lineage_extra_round_released"
    ]


def _fail_dispatched(
    queue: TaskQueue,
    task_id: str,
    *,
    status: str = "failed",
    reason: str = "provider_error",
    kind: str = "agent_failed",
    provider_code: str | None = "cyber_policy",
    agent: str = "codex",
    model: str | None = "gpt-5",
    target: str = "pid:12345",
    head_sha: str = HEAD_A,
    dispatcher_failed: bool = True,
    spend_nonce: bool = False,
    summary: str | None = None,
    extra_error: dict | None = None,
    context_patch: dict | None = None,
    record_worktree_evidence: bool = True,
    worktree_clean: bool = True,
    worktree_head_sha: str | None = None,
) -> None:
    claimed = queue.dequeue(agent=agent, role="implementer", claimed_via="dispatcher")
    if claimed is None:
        claimed = queue.dequeue(role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == task_id
    patch = {"worktree_base_sha": head_sha, **(context_patch or {})}
    nonce = queue.record_dispatch(
        task_id, channel="subprocess", agent=agent, target=target,
        context_patch=patch, model=model,
    )
    if model is not None:
        queue.record_attribution(task_id, agent=agent, task_type="implement", model=model)
    if spend_nonce:
        assert queue.start_execution(task_id, nonce)["go"] is True
    error_info = {"kind": kind, "reason": reason, "final": status == "failed"}
    if provider_code is not None:
        error_info["provider_code"] = provider_code
    if extra_error:
        error_info.update(extra_error)
    queue.submit_result(
        task_id,
        TaskResult(
            task_id=task_id,
            status=status,
            summary=summary or reason,
            error_info=error_info,
        ),
        expected_status="in_progress",
        dispatcher_failed=dispatcher_failed,
    )
    if record_worktree_evidence and status == "failed":
        binding = queue.get_failed_attempt_binding(task_id)
        if binding is not None:
            queue.record_failed_worktree_evidence(
                task_id,
                worktree_clean=worktree_clean,
                expected_attempt=binding["dispatch_attempt"],
                expected_receipt_id=binding["receipt_id"],
                expected_result_posted_at=binding["result_posted_at"],
                expected_failure_event_id=binding["failure_event_id"],
                observed_at=time.time(),
                head_sha=(worktree_head_sha if worktree_head_sha is not None else head_sha),
                release=False,
            )


def _named_terminal(
    name: str,
    replaces: str,
    *,
    model: str = "strong",
    family: str = "codex",
    finding: str = "c555",
    parent: str = "review5",
    authorizer: str = "alfred",
):
    req = terminal(name, parent=parent, finding=finding, model=model, family=family)
    req.branch = f"agent/1446-{name}"
    req.context["technical_extra_round"]["authorizer"] = authorizer
    req.context["technical_extra_round"]["replaces_task_id"] = replaces
    req.context["replaces_task_id"] = replaces
    req.context["capability_id"] = "lineage_design_round"
    return req


_SNAPSHOT_GEN = itertools.count(8)


def _signed_for_replace(queue: TaskQueue, tmp_path, *, review_id: str, finding: str,
                        replaces: str, task_id: str, principals=None):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from agent_crew.cea.engine import EngineConfig
    from agent_crew.cea.input_providers.snapshot import CanonicalPolicySnapshotReader, ed25519_verifier
    from tests.unit.test_sev0_cea_engine import FakeBudget, FakeGate, FakeRegistry, FakeRuntime

    subdir = tmp_path / f"signed-{task_id}"
    subdir.mkdir(exist_ok=True)
    binding = ("replace", REPO, "1081", "root", review_id, finding, replaces, task_id)
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    cap = "lineage_design_round"
    record = dict(
        decision_id=decision_id(*binding),
        body_hash="c" * 64,
        authority_kind="technical_self_approval",
        expires_at=time.time() + 3600,
        scope=dict(projects=["agent_crew"], capabilities=[cap],
                   project="agent_crew", capability_id=cap),
        principals=list(principals or ["alfred"]),
    )
    ordinary = dict(decision_id="T0-1234", body_hash="b" * 64)
    doc = dict(generation=next(_SNAPSHOT_GEN), produced_at=time.time(), tier="T0",
               decisions=[ordinary, record])
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    doc["signature"] = dict(
        ed25519=dict(
            key_id=hashlib.sha256(public).hexdigest()[:16],
            value=base64.b64encode(key.sign(body)).decode(),
        )
    )
    path = subdir / "snapshot.json"
    path.write_text(json.dumps(doc))
    receipt_key = subdir / "receipt.key"
    receipt_key.write_bytes(b"lineage-test-signing-key")
    providers = dict(
        snapshots=CanonicalPolicySnapshotReader(str(path), verifier=ed25519_verifier(public)),
        capabilities=FakeRegistry(),
        runtime=FakeRuntime(),
        budgets=FakeBudget(),
        gates=FakeGate(),
    )
    return TaskQueue(
        queue.db_path,
        cea_config=EngineConfig(mode="test", key_path=str(receipt_key)),
        cea_providers=providers,
    )


# ---------------------------------------------------------------------------
# 1. Dispatcher provider error parsing (failure_kind.py)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("record", [
    {"type": "error", "message": "Refused by policy", "codex_error_info": "cyber_policy"},
    {"type": "error", "message": "Refused by policy", "codex_error_info": {"cyber_policy": {}}},
    {"type": "turn.failed", "error": {"message": "Refused", "codex_error_info": "cyber_policy"}},
    {"type": "turn.failed", "codex_error_info": "cyber_policy", "error": {"message": "Refused"}},
])
def test_codex_cyber_policy_error_info_parsed(record):
    parsed = classify_provider_record("codex", record)
    assert parsed == {
        "kind": FailureKind.AGENT_FAILED.value,
        "provider_code": "cyber_policy",
        "retry_after": None,
    }


def test_trailing_generic_turn_failed_does_not_clobber_policy_code(tmp_path):
    log = tmp_path / "codex.log"
    log.write_text("\n".join([
        json.dumps({"type": "error", "message": "Refused", "codex_error_info": "cyber_policy"}),
        json.dumps({"type": "turn.failed", "error": {"message": "Turn failed"}}),
    ]) + "\n")
    parsed = provider_failure_from_log(str(log), agent="codex")
    assert parsed == {
        "kind": FailureKind.AGENT_FAILED.value,
        "provider_code": "cyber_policy",
        "retry_after": None,
    }


def test_unknown_codex_error_stays_unknown_provider_code():
    parsed = classify_provider_record(
        "codex", {"type": "turn.failed", "error": {"message": "something went wrong"}}
    )
    assert parsed == {
        "kind": FailureKind.AGENT_FAILED.value,
        "provider_code": "unknown",
        "retry_after": None,
    }


@pytest.mark.parametrize("code", ["UNAUTHORIZED", "AUTHENTICATION_ERROR", "AUTH_ERROR"])
def test_auth_config_codes_classified_as_config_error(code):
    parsed = classify_provider_record("codex", {"type": "error", "codex_error_info": code})
    assert parsed["kind"] == FailureKind.CONFIG_ERROR.value
    assert parsed["provider_code"] == code.lower()


# ---------------------------------------------------------------------------
# 2. Named replacement on terminal cause round (#1446 core failure cases)
# ---------------------------------------------------------------------------

def test_provider_refusal_no_commit_admits_named_replacement_same_rung_and_model(
    spent, tmp_path, monkeypatch
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong", spend_nonce=True)

    # Cannot downgrade to a model actually used by an earlier completed round.
    signed_prior = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1-prior"
    )
    denied(signed_prior, _named_terminal("term1-prior", "term1", model="prior"), "model_reused")

    # Named replacement on the exact same rung (terminal_cause_round) and same model ("strong").
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    assert signed_rep.enqueue(_named_terminal("term1b", "term1", model="strong")) == "term1b"

    admissions = [
        e for e in q.get_exec_state("root")["events"]
        if e["event"] == "lineage_extra_round_admitted"
    ]
    assert admissions[-1]["grant_kind"] == "terminal_cause_round"
    assert admissions[-1]["replacement_kind"] == "named_post_spawn"
    assert admissions[-1]["replaces_task_id"] == "term1"
    assert admissions[-1]["model_escalation"] == {"codex": "strong"}


def test_second_refusal_of_named_replacement_is_refused(spent, tmp_path, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong", spend_nonce=True)

    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    assert signed_rep.enqueue(_named_terminal("term1b", "term1", model="strong")) == "term1b"

    # Second refusal on the replacement itself.
    _fail_dispatched(q, "term1b", provider_code="cyber_policy", model="strong", spend_nonce=True)

    # Re-citing term1 is refused.
    signed_dup = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1c"
    )
    denied(signed_dup, _named_terminal("term1c", "term1", model="strong"),
           "replaces_task_id_already_used")

    # Chaining a replacement onto term1b is also refused (one replacement only).
    signed_chain = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1b", task_id="term1d"
    )
    denied(signed_chain, _named_terminal("term1d", "term1b", model="strong"),
           "already_replacement")


@pytest.mark.parametrize("artifact_case,expected_reason", [
    ("context_commit", "commit_recorded"),
    ("result_commit", "commit_recorded"),
    ("summary_sha", "commit_recorded"),
    ("worker_result", "worker_result_or_commit"),
    ("wip_stash", "worktree_edits_recorded"),
    ("wip_stash_error", "worktree_edits_recorded"),
    ("moved_head", "unknown_or_moved_pr_head"),
])
def test_provider_error_with_commit_artifact_or_edits_still_spends_rung(
    spent, tmp_path, monkeypatch, artifact_case, expected_reason
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    kwargs = dict(provider_code="cyber_policy", model="strong")
    if artifact_case == "context_commit":
        kwargs["context_patch"] = {"commit": HEAD_B}
    elif artifact_case == "result_commit":
        kwargs["context_patch"] = {"result_commit": HEAD_B}
    elif artifact_case == "summary_sha":
        kwargs["summary"] = f"committed {HEAD_B[:12]}"
    elif artifact_case == "worker_result":
        kwargs["dispatcher_failed"] = False
    elif artifact_case == "wip_stash":
        kwargs["extra_error"] = {"wip_stash": HEAD_C}
    elif artifact_case == "wip_stash_error":
        kwargs["extra_error"] = {"wip_stash_error": "manual_recovery_required"}
    _fail_dispatched(q, "term1", **kwargs)

    if artifact_case == "moved_head":
        monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_B)

    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    denied(signed_rep, _named_terminal("term1b", "term1", model="strong"), expected_reason)


@pytest.mark.parametrize("status,kind,reason,provider_code,expected", [
    ("timed_out", "timeout", "dispatcher_timeout", None, "not_failed"),
    ("timed_out", "timeout", "idle_timeout", None, "not_failed"),
    ("failed", "timeout", "idle_timeout", "cyber_policy", "non_replaceable_failure_kind"),
    ("failed", "agent_failed", "provider_error", "unknown", "non_replaceable_failure_kind"),
    ("failed", "agent_failed", "provider_error", "internal_error", "non_replaceable_failure_kind"),
    ("failed", "agent_failed", "provider_error", None, "non_replaceable_failure_kind"),
])
def test_timeout_idle_timeout_and_unknown_provider_code_unchanged(
    spent, tmp_path, monkeypatch, status, kind, reason, provider_code, expected
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(
        q, "term1",
        status=status, kind=kind, reason=reason, provider_code=provider_code,
        model="strong", dispatcher_failed=(status == "failed"),
    )
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    denied(signed_rep, _named_terminal("term1b", "term1", model="strong"), expected)


# ---------------------------------------------------------------------------
# 3. Unified release receipt path (#1324 + #1446 via _extra_round_release_evidence_on)
# ---------------------------------------------------------------------------

def test_policy_refusal_release_receipt_admits_same_rung_and_model_once(spent, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong", spend_nonce=True)

    # Positive no-work evidence releases the rung once with a receipt.
    assert q.release_provider_no_work_failure(
        "term1", current_head_sha=HEAD_A, worktree_clean=True
    ) is True
    # Calling release twice is a no-op (once only).
    assert q.release_provider_no_work_failure(
        "term1", current_head_sha=HEAD_A, worktree_clean=True
    ) is False
    assert len(_releases(q)) == 1
    assert _releases(q)[0]["release_kind"] == "provider_no_work_failure"
    assert _releases(q)[0]["failure_code"] == "cyber_policy"

    # Retry admitted on the same rung and same model (citing replaces_task_id in context).
    retry = terminal("term1b", model="strong")
    retry.context["replaces_task_id"] = "term1"
    assert q.enqueue(retry) == "term1b"

    # Second refusal of the replacement does NOT release and cannot retry again.
    _fail_dispatched(q, "term1b", provider_code="cyber_policy", model="strong", spend_nonce=True)
    assert q.release_provider_no_work_failure(
        "term1b", current_head_sha=HEAD_A, worktree_clean=True
    ) is False
    assert len(_releases(q)) == 1
    denied(q, terminal("term1c", model="strong"), "terminal_rounds_exhausted")


@pytest.mark.parametrize("kind,reason,provider_code", [
    ("config_error", "config_error", "invalid_model"),
    ("config_error", "config_error", "authentication_required"),
    ("provider_limit", "provider_limit", "quota_exhausted"),
    ("agent_failed", "provider_error", "cyber_policy"),
])
def test_x2_no_work_provider_failure_releases_once_and_keeps_total_at_2(
    q, monkeypatch, kind, reason, provider_code
):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"

    _fail_dispatched(
        q, "x2",
        kind=kind, reason=reason, provider_code=provider_code,
        agent="codex", extra_error={"provider_num_turns": 0},
    )
    assert q.release_provider_no_work_failure(
        "x2", current_head_sha=HEAD_A, worktree_clean=True
    ) is True
    assert len(_releases(q)) == 1

    # Replacement admitted on the same finding with explicit matching provider/model pin; total remains 2.
    assert q.enqueue(extra("x2b", parent="review2", finding="c222",
                           agent_override="codex", model="gpt-5")) == "x2b"
    with q._connect() as conn:
        assert len(gate._lineage_admissions(conn, {"root"})) == 2

    # Second failure on the replacement does NOT release; third attempt is refused.
    _fail_dispatched(
        q, "x2b",
        kind=kind, reason=reason, provider_code=provider_code,
        agent="codex", model="gpt-5", extra_error={"provider_num_turns": 0},
    )
    assert q.release_provider_no_work_failure(
        "x2b", current_head_sha=HEAD_A, worktree_clean=True
    ) is False
    denied(q, extra("x2c", parent="review2", finding="c222",
                    agent_override="codex", model="gpt-5"), "review_already_used")


def test_x2_named_replacement_on_provider_limit_before_first_turn_keeps_total_at_2(
    q, tmp_path, monkeypatch
):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="provider_limit", reason="provider_limit", provider_code="quota_exhausted",
        agent="codex", model="gpt-5", extra_error={"provider_num_turns": 0},
    )
    req = extra("x2b", parent="review2", finding="c222",
                capability_id="lineage_design_round", replaces_task_id="x2",
                agent_override="codex", model="gpt-5")
    req.context["technical_extra_round"]["authorizer"] = "alfred"
    req.context["technical_extra_round"]["replaces_task_id"] = "x2"
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review2", finding="222", replaces="x2", task_id="x2b"
    )
    assert signed_rep.enqueue(req) == "x2b"
    with q._connect() as conn:
        assert len(gate._lineage_admissions(conn, {"root"})) == 2


@pytest.mark.parametrize("veto", [
    "dirty_worktree",
    "unknown_worktree",
    "wip_stash",
    "moved_head",
    "commit_recorded",
    "worker_result",
    "timeout",
    "unknown_code",
    "provider_limit_after_turn",
    "provider_limit_spent_nonce",
])
def test_release_refuses_missing_or_contradicted_no_work_evidence(q, monkeypatch, veto):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"

    fail_kw = dict(kind="agent_failed", reason="provider_error", provider_code="cyber_policy")
    head_arg = HEAD_A
    clean_arg = True

    if veto == "dirty_worktree":
        fail_kw["worktree_clean"] = False
        clean_arg = False
    elif veto == "unknown_worktree":
        fail_kw["record_worktree_evidence"] = False
        clean_arg = None
    elif veto == "wip_stash":
        fail_kw["extra_error"] = {"wip_stash": HEAD_C}
        fail_kw["record_worktree_evidence"] = False
    elif veto == "moved_head":
        fail_kw["worktree_head_sha"] = HEAD_B
        head_arg = HEAD_B
    elif veto == "commit_recorded":
        fail_kw["context_patch"] = {"result_commit": HEAD_B}
    elif veto == "worker_result":
        fail_kw["dispatcher_failed"] = False
    elif veto == "timeout":
        fail_kw.update(status="timed_out", kind="timeout", reason="idle_timeout",
                       provider_code=None, dispatcher_failed=False)
    elif veto == "unknown_code":
        fail_kw["provider_code"] = "unknown"
    elif veto == "provider_limit_after_turn":
        fail_kw.update(kind="provider_limit", reason="provider_limit",
                       provider_code="quota_exhausted", extra_error={"provider_num_turns": 1})
    elif veto == "provider_limit_spent_nonce":
        fail_kw.update(kind="provider_limit", reason="provider_limit",
                       provider_code="quota_exhausted", spend_nonce=True,
                       extra_error={"provider_num_turns": 0})

    _fail_dispatched(q, "x1", **fail_kw)
    assert q.release_provider_no_work_failure(
        "x1", current_head_sha=head_arg, worktree_clean=clean_arg
    ) is False
    assert _releases(q) == []


def test_tampered_provider_release_receipt_rejected_by_gate(spent, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong")
    assert q.release_provider_no_work_failure(
        "term1", current_head_sha=HEAD_A, worktree_clean=True
    ) is True
    with q._connect() as conn:
        conn.execute(
            "UPDATE task_exec_events SET fields=json_set(fields, '$.worktree_clean', json('false')) "
            "WHERE event='lineage_extra_round_released'"
        )
        conn.commit()
    denied(q, terminal("term1b", model="strong"), "UNKNOWN_LINEAGE:release")


# ---------------------------------------------------------------------------
# 4. End-to-end dispatcher test (provider log parsing + worktree check + release)
# ---------------------------------------------------------------------------

def _init_git_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "-C", str(path), "init"],
        ["git", "-C", str(path), "config", "user.email", "test@example.com"],
        ["git", "-C", str(path), "config", "user.name", "Test"],
    ):
        subprocess.run(cmd, check=True, capture_output=True)
    (path / "tracked.txt").write_text("clean\n")
    subprocess.run(["git", "-C", str(path), "add", "tracked.txt"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True)
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.mark.parametrize("dirty_worktree", [False, True])
def test_dispatcher_codex_cyber_policy_end_to_end(
    spent, tmp_path, monkeypatch, unused_tcp_port, dirty_worktree
):
    q = spent
    wt = tmp_path / "codex-wt"
    head = _init_git_repo(wt)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: head)
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "fix gate")

    async def fake_codex(*args, stdout, **kwargs):
        if dirty_worktree:
            (wt / "tracked.txt").write_text("partial work\n")
        stdout.write((json.dumps({
            "type": "error",
            "message": "Blocked by policy",
            "codex_error_info": "cyber_policy",
        }) + "\n").encode())
        stdout.write((json.dumps({
            "type": "turn.failed",
            "error": {"message": "Blocked by policy"},
        }) + "\n").encode())
        return SimpleNamespace(pid=12345, returncode=1, wait=AsyncMock(return_value=1))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_codex)
    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "term1"
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    failed = q.get_task("term1")
    assert failed.status == "failed"
    assert failed.error_info["reason"] == "provider_error"
    assert failed.error_info["provider_code"] == "cyber_policy"

    if dirty_worktree:
        assert failed.error_info.get("wip_stash")
        assert _releases(q) == []
        denied(q, terminal("term1b", model="strong"), "terminal_rounds_exhausted")
    else:
        assert failed.error_info.get("worktree_clean") is True
        assert failed.error_info.get("worktree_head_sha") == head
        assert len(_releases(q)) == 1
        assert q.enqueue(terminal("term1b", model="strong")) == "term1b"


# ---------------------------------------------------------------------------
# 5. Review r0 regressions (Findings 1–5)
# ---------------------------------------------------------------------------

# --- Finding 1: Both named and receipt routes require positive worktree/head proof ---

@pytest.mark.parametrize("case,expected_named", [
    ("missing_evidence", "no_work_evidence_missing"),
    ("clean_false", "worktree_not_clean"),
    ("moved_local_head", "worktree_head_moved"),
    ("dirty_flag", "worktree_edits_recorded"),
])
def test_f1_named_and_receipt_fail_closed_without_positive_worktree_proof(
    spent, tmp_path, monkeypatch, case, expected_named
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    if case == "missing_evidence":
        _fail_dispatched(
            q, "term1", provider_code="cyber_policy", model="strong",
            record_worktree_evidence=False,
        )
    elif case == "clean_false":
        _fail_dispatched(
            q, "term1", provider_code="cyber_policy", model="strong",
            worktree_clean=False, worktree_head_sha=HEAD_A,
        )
    elif case == "moved_local_head":
        # PR head is still HEAD_A, but local worktree HEAD moved to HEAD_B.
        _fail_dispatched(
            q, "term1", provider_code="cyber_policy", model="strong",
            worktree_clean=True, worktree_head_sha=HEAD_B,
        )
    elif case == "dirty_flag":
        _fail_dispatched(
            q, "term1", provider_code="cyber_policy", model="strong",
            extra_error={"worktree_dirty": True}, record_worktree_evidence=False,
        )

    # Receipt route refuses (even if kwargs try to assert clean/HEAD_A).
    assert q.release_provider_no_work_failure(
        "term1", current_head_sha=HEAD_A, worktree_clean=True
    ) is False
    assert _releases(q) == []

    # Named replacement route ALSO fails closed using the same shared predicate.
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    denied(signed_rep, _named_terminal("term1b", "term1", model="strong"), expected_named)
    assert q.get_task("term1b") is None
    assert _releases(q) == []


def test_f1_f4_restart_observation_before_and_after_worktree_evidence(
    spent, tmp_path, monkeypatch, unused_tcp_port
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    # Crash after failed state is published, BEFORE worktree evidence is recorded.
    _fail_dispatched(
        q, "term1", provider_code="cyber_policy", model="strong",
        record_worktree_evidence=False,
    )
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    wt_inspect = AsyncMock(side_effect=AssertionError("must not re-inspect worktree on restart"))
    monkeypatch.setattr(server, "_stash_dirty_worktree", wt_inspect)

    app1 = server.create_app(
        db_path=q.db_path, project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app1):
        pass
    assert _releases(q) == []
    assert wt_inspect.call_count == 0
    # Startup marked the lost observation obligation explicitly so a reused tree
    # can never be inferred clean later.
    assert q.get_task("term1").error_info.get("worktree_evidence_state") == "unobserved_lost"
    binding = q.get_failed_attempt_binding("term1")
    assert binding is not None
    lost_attempt = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=binding["dispatch_attempt"],
        expected_receipt_id=binding["receipt_id"],
        expected_result_posted_at=binding["result_posted_at"],
        expected_failure_event_id=binding["failure_event_id"],
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert lost_attempt == {"recorded": False, "released": False, "reason": "obligation_lost"}
    denied(q, terminal("term1b", model="strong"), "terminal_rounds_exhausted")


def test_f1_f4_restart_recovers_persisted_evidence_missing_release(
    spent, tmp_path, monkeypatch, unused_tcp_port
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(
        q, "term1", provider_code="cyber_policy", model="strong",
        record_worktree_evidence=False,
    )
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    wt_inspect = AsyncMock(side_effect=AssertionError("must not re-inspect worktree on restart"))
    monkeypatch.setattr(server, "_stash_dirty_worktree", wt_inspect)

    # Persist immutable positive worktree evidence WITHOUT releasing (simulating crash
    # between evidence write and release receipt insertion).
    binding = q.get_failed_attempt_binding("term1")
    assert binding is not None
    rec = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=binding["dispatch_attempt"],
        expected_receipt_id=binding["receipt_id"],
        expected_result_posted_at=binding["result_posted_at"],
        expected_failure_event_id=binding["failure_event_id"],
        observed_at=time.time(),
        head_sha=HEAD_A, release=False,
    )
    assert rec == {"recorded": True, "released": False}
    assert _releases(q) == []

    # Restart recovers the missing release receipt idempotently from stored DB evidence.
    app2 = server.create_app(
        db_path=q.db_path, project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app2):
        pass
    assert len(_releases(q)) == 1
    assert wt_inspect.call_count == 0
    # Replaying reconciliation is a no-op (no duplicate receipts).
    assert q.reconcile_provider_no_work_releases() == []
    assert len(_releases(q)) == 1
    assert q.enqueue(terminal("term1b", model="strong")) == "term1b"


# --- Finding 2: Exact rung, model, and provider pinning on both routes ---

@pytest.mark.parametrize("route", ["named", "receipt_explicit", "receipt_implicit"])
def test_f2_freed_terminal_slot_rejects_alternate_model_provider_or_rung(
    spent, tmp_path, monkeypatch, route
):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong", family="codex")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong", spend_nonce=True)

    if route != "named":
        assert q.release_provider_no_work_failure("term1") is True

    mutations = [
        ("alt_unused_model", "model_mismatch"),
        ("alt_provider", "model_mismatch"),
        ("already_used_model", "model_reused"),
        ("wrong_rung_design", "rung_mismatch"),
        ("wrong_grant_kind_corrective", "rung_mismatch"),
    ]
    for idx, (mutation, expected_reason) in enumerate(mutations):
        tid = f"term1b-bad-{idx}"
        if mutation == "alt_unused_model":
            req = (
                _named_terminal(tid, "term1", model="strongest", family="codex")
                if route == "named"
                else terminal(tid, model="strongest", family="codex")
            )
        elif mutation == "alt_provider":
            req = (
                _named_terminal(tid, "term1", model="new", family="claude")
                if route == "named"
                else terminal(tid, model="new", family="claude")
            )
        elif mutation == "already_used_model":
            req = (
                _named_terminal(tid, "term1", model="prior", family="codex")
                if route == "named"
                else terminal(tid, model="prior", family="codex")
            )
        elif mutation == "wrong_rung_design":
            req = terminal(tid, category="DESIGN")
            req.branch = f"agent/1446-{tid}"
            req.context["technical_extra_round"]["authorizer"] = "alfred"
            if route == "named":
                req.context["technical_extra_round"]["replaces_task_id"] = "term1"
                req.context["replaces_task_id"] = "term1"
        elif mutation == "wrong_grant_kind_corrective":
            req = terminal(tid, model="strong", family="codex")
            req.branch = f"agent/1446-{tid}"
            req.context["technical_extra_round"]["grant_kind"] = "corrective_round"
            if route == "named":
                req.context["technical_extra_round"]["authorizer"] = "alfred"
                req.context["technical_extra_round"]["replaces_task_id"] = "term1"
                req.context["replaces_task_id"] = "term1"
                req.context["capability_id"] = "lineage_design_round"

        if route == "receipt_explicit":
            req.context["replaces_task_id"] = "term1"

        target_queue = (
            _signed_for_replace(
                q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id=tid
            )
            if route == "named"
            else q
        )
        denied(target_queue, req, expected_reason)
        assert q.get_task(tid) is None

    # After all invalid mutations are denied (no slot/descriptor corruption),
    # the exact same rung, model, and provider retry still succeeds once.
    valid_req = (
        _named_terminal("term1b-ok", "term1", model="strong", family="codex")
        if route == "named"
        else terminal("term1b-ok", model="strong", family="codex")
    )
    if route == "receipt_explicit":
        valid_req.context["replaces_task_id"] = "term1"
    valid_queue = (
        _signed_for_replace(
            q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b-ok"
        )
        if route == "named"
        else q
    )
    assert valid_queue.enqueue(valid_req) == "term1b-ok"


def test_f2_receipt_x2_rejects_provider_or_model_drift_and_no_target_without_release(
    q, monkeypatch
):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="config_error", reason="config_error", provider_code="invalid_model",
        agent="codex", extra_error={"provider_num_turns": 0},
    )
    # Without a release receipt, no-explicit-target retry is refused.
    denied(q, extra("x2-norel", parent="review2", finding="c222"), "review_already_used")

    assert q.release_provider_no_work_failure("x2") is True
    # Attempting to swap provider to claude on the freed x2 slot is refused.
    alt_provider = extra("x2-claude", parent="review2", finding="c222",
                         agent_override="claude", model="gpt-5")
    denied(q, alt_provider, "provider_mismatch")
    # Attempting to attach a different model pin is refused.
    alt_model = extra("x2-model", parent="review2", finding="c222",
                      agent_override="codex", model="other-model")
    denied(q, alt_model, "model_mismatch")
    # Omitting pins fails closed as UNKNOWN (absent declaration cannot prove continuity).
    denied(q, extra("x2-unpinned", parent="review2", finding="c222"),
           "UNKNOWN_LINEAGE:provider_or_model_unknown")
    # Exact same provider/model/rung succeeds, consumes once, and blocks duplicate/chained transfers.
    assert q.enqueue(extra("x2b", parent="review2", finding="c222",
                           agent_override="codex", model="gpt-5")) == "x2b"
    denied(q, extra("x2-dup", parent="review2", finding="c222", replaces_task_id="x2",
                    agent_override="codex", model="gpt-5"),
           "replaces_task_id_already_used")


# --- Finding 3: Strict provider turn parsing & attempt-bound activity proof ---

@pytest.mark.parametrize("agent,lines,expected", [
    ("gemini", [{"event": "result", "result": {"status": "ERROR", "num_turns": 0}}], 0),
    ("gemini", [
        {"event": "result", "result": {"status": "ERROR", "num_turns": 0}},
        {"event": "result", "result": {"status": "ERROR", "num_turns": 0}},
    ], 0),
    ("gemini", [{"event": "result", "result": {"status": "ERROR", "num_turns": 1}}], 1),
    ("gemini", [
        {"event": "result", "result": {"status": "ERROR", "num_turns": 2}},
        {"event": "result", "result": {"status": "ERROR", "num_turns": 0}},
    ], None),
    ("gemini", [
        {"event": "result", "result": {"status": "ERROR", "num_turns": 0}},
        {"event": "result", "result": {"status": "ERROR", "num_turns": 2}},
    ], None),
    ("gemini", [
        {"event": "result", "result": {"status": "ERROR", "num_turns": 0}},
        {"event": "result", "result": {"status": "ERROR"}},
    ], None),
    ("gemini", [{"event": "result", "result": {"status": "ERROR", "num_turns": False}}], None),
    ("gemini", [{"event": "result", "result": {"status": "ERROR", "num_turns": "0"}}], None),
    ("gemini", [{"event": "result", "result": {"status": "ERROR"}}], None),
    ("claude", [{"type": "result", "is_error": True, "num_turns": 0}], 0),
    ("claude", [
        {"type": "result", "is_error": True, "num_turns": 1},
        {"type": "result", "is_error": True, "num_turns": 0},
    ], None),
    ("codex", [
        {"type": "turn.completed"},
        {"type": "turn.failed", "num_turns": 0, "error": {"message": "fail"}},
    ], None),
])
def test_f3_provider_num_turns_from_log_rejects_missing_malformed_and_conflicting(
    tmp_path, agent, lines, expected
):
    log = tmp_path / f"{agent}.log"
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    assert provider_num_turns_from_log(str(log), agent=agent) == expected


def test_f3_provider_num_turns_isolated_across_attempts_via_offset(tmp_path):
    log = tmp_path / "gem.log"
    attempt1 = json.dumps({"event": "result", "result": {"status": "ERROR", "num_turns": 2}}) + "\n"
    attempt2 = json.dumps({"event": "result", "result": {"status": "ERROR", "num_turns": 0}}) + "\n"
    log.write_text(attempt1 + attempt2)
    assert provider_num_turns_from_log(str(log), agent="gemini", since_offset=0) is None
    assert provider_num_turns_from_log(str(log), agent="gemini", since_offset=len(attempt1.encode())) == 0


@pytest.mark.parametrize("bad_case", [
    "missing_turns",
    "bool_false_turns",
    "string_zero_turns",
    "negative_turns",
    "one_turn",
    "nonce_consumed",
    "transient_retry",
    "stale_provider_attempt",
    "future_provider_attempt",
    "bool_provider_attempt",
    "wrong_provider_receipt",
    "stale_worktree_attempt",
    "wrong_worktree_receipt",
])
def test_f3_config_limit_activity_and_attempt_binding_reject_invalid_on_both_routes(
    q, tmp_path, monkeypatch, bad_case
):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"

    extra_err: dict = {"provider_num_turns": 0}
    ctx_patch: dict = {}
    spend_nonce = False
    if bad_case == "missing_turns":
        extra_err = {}
    elif bad_case == "bool_false_turns":
        extra_err = {"provider_num_turns": False}
    elif bad_case == "string_zero_turns":
        extra_err = {"provider_num_turns": "0"}
    elif bad_case == "negative_turns":
        extra_err = {"provider_num_turns": -1}
    elif bad_case == "one_turn":
        extra_err = {"provider_num_turns": 1}
    elif bad_case == "nonce_consumed":
        spend_nonce = True
    elif bad_case == "transient_retry":
        ctx_patch = {"transient_retry_attempt": 1}
    elif bad_case == "stale_provider_attempt":
        extra_err["provider_evidence_attempt"] = 0
    elif bad_case == "future_provider_attempt":
        extra_err["provider_evidence_attempt"] = 2
    elif bad_case == "bool_provider_attempt":
        extra_err["provider_evidence_attempt"] = True
    elif bad_case == "wrong_provider_receipt":
        extra_err["provider_evidence_receipt_id"] = "other-receipt"

    _fail_dispatched(
        q, "x2",
        kind="config_error", reason="config_error", provider_code="invalid_model",
        agent="codex", spend_nonce=spend_nonce, extra_error=extra_err, context_patch=ctx_patch,
    )
    if bad_case == "stale_worktree_attempt":
        with q._connect() as conn:
            conn.execute(
                "UPDATE tasks SET error_info=json_set(error_info, '$.worktree_evidence_attempt', 2) "
                "WHERE task_id='x2'"
            )
            conn.commit()
    elif bad_case == "wrong_worktree_receipt":
        with q._connect() as conn:
            conn.execute(
                "UPDATE tasks SET error_info=json_set(error_info, '$.worktree_evidence_receipt_id', 'other') "
                "WHERE task_id='x2'"
            )
            conn.commit()

    assert q.release_provider_no_work_failure("x2") is False
    assert _releases(q) == []

    req = extra("x2b", parent="review2", finding="c222",
                capability_id="lineage_design_round", replaces_task_id="x2")
    req.context["technical_extra_round"]["authorizer"] = "alfred"
    req.context["technical_extra_round"]["replaces_task_id"] = "x2"
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review2", finding="222", replaces="x2", task_id="x2b"
    )
    denied(signed_rep, req, "extra_rounds_exhausted")


def test_f3_verified_prelaunch_config_failure_eligible_without_num_turns(q, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="config_error", reason="config_error", provider_code="invalid_model",
        agent="codex", model="gpt-5", target="codex:pending", extra_error={
            "provider_launched": False, "launch_state": "not_launched", "not_run": True,
        },
    )
    assert q.release_provider_no_work_failure("x2") is True
    assert q.enqueue(extra("x2b", parent="review2", finding="c222",
                           agent_override="codex", model="gpt-5")) == "x2b"


# --- Finding 4: Durable recovery, immutability, and no spurious release after named replacement ---

def test_f4_reconcile_recovers_config_error_without_named_target_and_skips_named_replaced(
    q, tmp_path, monkeypatch
):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    _fail_dispatched(
        q, "x1",
        kind="config_error", reason="config_error", provider_code="invalid_model",
        agent="codex", model="gpt-5", extra_error={"provider_num_turns": 0},
    )
    # Worktree evidence is persisted (release=False) simulating split crash before release.
    assert _releases(q) == []
    assert q.reconcile_provider_no_work_releases() == ["x1"]
    assert len(_releases(q)) == 1
    # Replay is idempotent.
    assert q.reconcile_provider_no_work_releases() == []
    assert len(_releases(q)) == 1

    # Also verify dirty worktree evidence is immutable (cannot be overwritten as clean).
    assert q.enqueue(extra("x1b", agent_override="codex", model="gpt-5")) == "x1b"
    review(q, "x1b", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="agent_failed", reason="provider_error", provider_code="cyber_policy",
        model="gpt-5", record_worktree_evidence=False,
    )
    b2 = q.get_failed_attempt_binding("x2")
    assert b2 is not None
    q.record_failed_worktree_evidence(
        "x2", worktree_clean=False,
        expected_attempt=b2["dispatch_attempt"],
        expected_receipt_id=b2["receipt_id"],
        expected_result_posted_at=b2["result_posted_at"],
        expected_failure_event_id=b2["failure_event_id"],
        observed_at=time.time(),
        wip_stash=HEAD_C, wip_worktree="/tmp/wt", release=False,
    )
    # Second call attempting to flip dirty -> clean must NOT overwrite immutable evidence.
    res = q.record_failed_worktree_evidence(
        "x2", worktree_clean=True,
        expected_attempt=b2["dispatch_attempt"],
        expected_receipt_id=b2["receipt_id"],
        expected_result_posted_at=b2["result_posted_at"],
        expected_failure_event_id=b2["failure_event_id"],
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert res["released"] is False
    assert q.get_task("x2").error_info["worktree_clean"] is False
    assert q.reconcile_provider_no_work_releases() == []


def test_f4_reconcile_does_not_mint_receipt_after_named_replacement(spent, tmp_path, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong", spend_nonce=True)
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    assert signed_rep.enqueue(_named_terminal("term1b", "term1", model="strong")) == "term1b"
    assert q.reconcile_provider_no_work_releases() == []
    assert _releases(q) == []


# --- Finding 5: Specific structured code precedence, conflicts, and wrapper variants ---

@pytest.mark.parametrize("record,expected_code,expected_kind", [
    (
        {"type": "turn.failed", "error": {"type": "internal_error", "codex_error_info": "cyber_policy"}},
        "cyber_policy", FailureKind.AGENT_FAILED.value,
    ),
    (
        {"type": "error", "code": "server_error", "error": {"type": "api_error", "codex_error_info": {"cyber_policy": {}}}},
        "cyber_policy", FailureKind.AGENT_FAILED.value,
    ),
    (
        {"type": "turn.failed", "error": {"type": "internal_error", "message": "Refused due to cyber_policy"}},
        "internal_error", FailureKind.AGENT_FAILED.value,
    ),
    (
        {"type": "turn.failed", "error": {"code": "timeout", "message": "cyber_policy"}},
        "timeout", FailureKind.TIMEOUT.value,
    ),
])
def test_f5_same_record_nested_code_precedence_and_no_prose_promotion(
    record, expected_code, expected_kind
):
    parsed = classify_provider_record("codex", record)
    assert parsed["kind"] == expected_kind
    assert parsed["provider_code"] == expected_code


@pytest.mark.parametrize("events", [
    [
        {"type": "error", "message": "Refused", "codex_error_info": "cyber_policy"},
        {"type": "turn.failed", "error": {"type": "internal_error", "message": "Turn failed"}},
    ],
    [
        {"type": "error", "code": "internal_error", "message": "wrapper"},
        {"type": "turn.failed", "error": {"codex_error_info": "cyber_policy", "message": "Refused"}},
    ],
    [
        {"type": "error", "codex_error_info": "cyber_policy", "message": "Refused"},
        {"type": "turn.failed", "error": {"codex_error_info": "cyber_policy", "message": "Refused"}},
    ],
])
def test_f5_specific_policy_code_survives_generic_wrapper_in_either_order(tmp_path, events):
    log = tmp_path / "codex.log"
    log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    parsed = provider_failure_from_log(str(log), agent="codex")
    assert parsed == {
        "kind": FailureKind.AGENT_FAILED.value,
        "provider_code": "cyber_policy",
        "retry_after": None,
    }


def test_f5_conflicting_specific_codes_fail_closed(tmp_path):
    # Same-record conflict.
    same_rec = classify_provider_record("codex", {
        "type": "error", "code": "invalid_model", "codex_error_info": "cyber_policy",
    })
    assert same_rec["provider_code_conflict"] is True
    assert same_rec["provider_code"] == "conflict"
    assert provider_no_work_failure_code(same_rec) is None

    # Multi-event conflict in one attempt (cyber_policy + timeout, cyber_policy + invalid_model).
    for second in (
        {"type": "error", "code": "timeout"},
        {"type": "error", "code": "invalid_model"},
        {"type": "error", "code": "quota_exhausted"},
    ):
        log = tmp_path / "conflict.log"
        log.write_text("\n".join([
            json.dumps({"type": "error", "codex_error_info": "cyber_policy"}),
            json.dumps(second),
        ]) + "\n")
        parsed = provider_failure_from_log(str(log), agent="codex")
        assert parsed["provider_code_conflict"] is True
        assert parsed["provider_code"] == "conflict"
        assert provider_no_work_failure_code(parsed) is None


def test_f5_separate_attempts_and_normal_generic_error_classification(tmp_path):
    log = tmp_path / "multi_attempt.log"
    attempt1 = json.dumps({"type": "error", "codex_error_info": "cyber_policy"}) + "\n"
    attempt2 = json.dumps({"type": "turn.failed", "error": {"type": "internal_error"}}) + "\n"
    log.write_text(attempt1 + attempt2)

    # Attempt 2 alone (starting at since_offset) is a normal generic internal_error.
    parsed2 = provider_failure_from_log(str(log), agent="codex", since_offset=len(attempt1.encode()))
    assert parsed2 == {
        "kind": FailureKind.AGENT_FAILED.value,
        "provider_code": "internal_error",
        "retry_after": None,
    }
    assert provider_no_work_failure_code(parsed2) is None


# ---------------------------------------------------------------------------
# 6. Review r1 regressions (ChatGPT c8102516526 Findings 1–5)
# ---------------------------------------------------------------------------

# --- r1 Finding 1: Caller-bound CAS, observation timestamps, competing terminals, immutable release ---

def test_r1_f1_late_cleanup_from_attempt1_rejected_against_in_progress_attempt2(spent, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    # Attempt 1 dispatched and then requeued/reclaimed as attempt 2 in_progress.
    claimed1 = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    assert claimed1 is not None and claimed1.task_id == "term1"
    q.record_dispatch(
        "term1", channel="subprocess", agent="codex", target="pid:101",
        context_patch={"worktree_base_sha": HEAD_A}, model="strong",
    )
    b1 = q.get_attempt_binding("term1")
    assert b1 is not None and b1["dispatch_attempt"] == 1
    q.requeue("term1")
    assert q.get_task_status("term1") == "pending"

    claimed2 = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
    assert claimed2 is not None and claimed2.task_id == "term1"
    q.record_dispatch(
        "term1", channel="subprocess", agent="codex", target="pid:202",
        context_patch={"worktree_base_sha": HEAD_A}, model="strong",
    )
    b2 = q.get_attempt_binding("term1")
    assert b2 is not None and b2["dispatch_attempt"] == 2 and b2["status"] == "in_progress"

    # Late cleanup from attempt 1 (or even citing attempt 2 on an active row) is refused.
    res1 = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=1, expected_receipt_id=b1["receipt_id"],
        expected_result_posted_at=time.time(), expected_failure_event_id=1,
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert res1["recorded"] is False and res1["released"] is False

    res2 = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=2, expected_receipt_id=b2["receipt_id"],
        expected_result_posted_at=time.time(), expected_failure_event_id=1,
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert res2 == {"recorded": False, "released": False, "reason": "non_terminal_or_completed"}
    assert q.get_task("term1").error_info is None


def test_r1_f1_stale_future_reversed_timestamps_stale_receipt_and_competing_terminals(spent, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(
        q, "term1", provider_code="cyber_policy", model="strong",
        record_worktree_evidence=False,
    )
    b = q.get_failed_attempt_binding("term1")
    assert b is not None

    # Stale/reversed observed_at (< result_posted_at) refused by CAS.
    r_stale = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=b["dispatch_attempt"], expected_receipt_id=b["receipt_id"],
        expected_result_posted_at=b["result_posted_at"],
        expected_failure_event_id=b["failure_event_id"],
        observed_at=b["result_posted_at"] - 10.0,
        head_sha=HEAD_A, release=True,
    )
    assert r_stale == {"recorded": False, "released": False, "reason": "stale_observed_at"}

    # Future observed_at (> now) refused by CAS.
    r_future = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=b["dispatch_attempt"], expected_receipt_id=b["receipt_id"],
        expected_result_posted_at=b["result_posted_at"],
        expected_failure_event_id=b["failure_event_id"],
        observed_at=time.time() + 120.0,
        head_sha=HEAD_A, release=True,
    )
    assert r_future == {"recorded": False, "released": False, "reason": "future_observed_at"}

    # Stale receipt refused by CAS.
    r_rcpt = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=b["dispatch_attempt"], expected_receipt_id="stale-receipt-id",
        expected_result_posted_at=b["result_posted_at"],
        expected_failure_event_id=b["failure_event_id"],
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert r_rcpt == {"recorded": False, "released": False, "reason": "receipt_mismatch"}

    # Wrong failure_event_id refused by CAS.
    r_ev = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=b["dispatch_attempt"], expected_receipt_id=b["receipt_id"],
        expected_result_posted_at=b["result_posted_at"],
        expected_failure_event_id=b["failure_event_id"] + 999,
        observed_at=time.time(),
        head_sha=HEAD_A, release=True,
    )
    assert r_ev == {"recorded": False, "released": False, "reason": "failure_event_mismatch"}

    # Exact terminal clean control records cleanly (release=False first so we can test predicate tampering).
    r_ok = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True,
        expected_attempt=b["dispatch_attempt"], expected_receipt_id=b["receipt_id"],
        expected_result_posted_at=b["result_posted_at"],
        expected_failure_event_id=b["failure_event_id"],
        observed_at=time.time(),
        head_sha=HEAD_A, release=False,
    )
    assert r_ok == {"recorded": True, "released": False}

    # Exact predicate counterexample: worktree_evidence_posted_at = posted - 10 or posted + 10
    # both fail closed in provider_no_work_evidence.
    orig_err = q.get_task("term1").error_info
    for bad_patch in (
        {"worktree_evidence_posted_at": b["result_posted_at"] - 10.0},
        {"worktree_evidence_posted_at": b["result_posted_at"] + 10.0},
        {"worktree_evidence_observed_at": b["result_posted_at"] - 1.0},
        {"worktree_evidence_observed_at": time.time() + 300.0},
        # Legacy evidence lacking failure_event_id or posted_at fails closed.
        {"worktree_evidence_failure_event_id": None},
        {"worktree_evidence_posted_at": None},
        {"provider_evidence_posted_at": None},
    ):
        tampered = {**orig_err, **bad_patch}
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET error_info=? WHERE task_id='term1'", (json.dumps(tampered),))
            ev, reason = gate.provider_no_work_evidence(conn, "term1")
            assert ev is None, f"expected fail-closed for {bad_patch}, got {ev}"
            conn.execute("UPDATE tasks SET error_info=? WHERE task_id='term1'", (json.dumps(orig_err),))
            conn.commit()

    # Exact control passes and releases once.
    assert q.release_provider_no_work_failure("term1") is True
    assert len(_releases(q)) == 1

    # Legacy release receipt missing dispatch_attempt or failure_event_id fails closed at consumer.
    with q._connect() as conn:
        rel_row = conn.execute(
            "SELECT event_id, fields FROM task_exec_events "
            "WHERE event='lineage_extra_round_released'"
        ).fetchone()
        orig_rel = json.loads(rel_row["fields"])
        for drop_key in ("dispatch_attempt", "result_posted_at", "failure_event_id", "dispatch_model"):
            legacy_rel = {k: v for k, v in orig_rel.items() if k != drop_key}
            conn.execute(
                "UPDATE task_exec_events SET fields=? WHERE event_id=?",
                (json.dumps(legacy_rel), rel_row["event_id"]),
            )
            with pytest.raises(gate.LineageHumanGateError, match="UNKNOWN_LINEAGE:release"):
                gate.released_admission_records(conn)
        conn.execute(
            "UPDATE task_exec_events SET fields=? WHERE event_id=?",
            (json.dumps(orig_rel), rel_row["event_id"]),
        )
        conn.commit()


def test_r1_f1_competing_terminal_results_fail_closed(spent, monkeypatch):
    q = spent
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(q, "term1", provider_code="cyber_policy", model="strong")
    b = q.get_failed_attempt_binding("term1")
    assert b is not None

    # Inject a second competing dispatcher_failed terminal event.
    with q._connect() as conn:
        conn.execute(
            "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, 'dispatcher_failed', ?, ?)",
            ("term1", b["result_posted_at"] + 1.0, json.dumps({"status": "failed"})),
        )
        conn.commit()
        ev, reason = gate.provider_no_work_evidence(conn, "term1")
        assert ev is None and reason == "worker_result_or_commit"
    assert q.release_provider_no_work_failure("term1") is False


# --- r1 Finding 2: Actual attempt-bound provider/model comparison & dispatch pin enforcement ---

def test_r1_f2_empty_contexts_and_declared_vs_actual_provider_refused(q, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    review(q, "x1", "review2")
    refuse(q, "review2")

    # Actual dispatch was gemini / model-A even though orig_ctx is empty.
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="agent_failed", reason="provider_error", provider_code="cyber_policy",
        agent="gemini", model="model-A",
    )
    assert q.release_provider_no_work_failure("x2") is True

    # Direct helper check: both contexts empty with actual attribution gemini/model-A -> UNKNOWN.
    with q._connect() as conn:
        reason = gate._same_rung_model_provider_refusal(conn, "x2", {}, {}, context={})
        assert reason == "UNKNOWN_LINEAGE:provider_or_model_unknown"

        # Stored actual dispatch_agent=gemini while both declared implementers=codex -> provider_mismatch.
        reason_decl = gate._same_rung_model_provider_refusal(
            conn, "x2", {}, {"implementer_agent": "codex"},
            context={"implementer_agent": "codex", "model": "model-A"},
        )
        assert reason_decl == "provider_mismatch"

    # Unpinned replacement via enqueue -> denied as UNKNOWN, no rung consumed.
    denied(q, extra("x2-empty", parent="review2", finding="c222"),
           "UNKNOWN_LINEAGE:provider_or_model_unknown")

    # Matching explicit pin + actual attribution control succeeds!
    assert q.enqueue(extra("x2-match", parent="review2", finding="c222",
                           agent_override="gemini", model="model-A")) == "x2-match"
    assert q.same_rung_replacement_pin("x2-match") == ("gemini", "model-A")

    # Dispatch-time enforcement: attempting record_dispatch with a changed default model or wrong agent fails!
    claimed = q.dequeue(agent="gemini", role="implementer", claimed_via="dispatcher")
    if claimed is None:
        claimed = q.dequeue(role="implementer", claimed_via="dispatcher")
    assert claimed is not None and claimed.task_id == "x2-match"
    with pytest.raises(AdmissionRefused):
        q.record_dispatch("x2-match", channel="subprocess", agent="codex", target="pid:1", model="model-A")
    with pytest.raises(AdmissionRefused):
        q.record_dispatch("x2-match", channel="subprocess", agent="gemini", target="pid:1", model="model-B")
    with pytest.raises(AdmissionRefused):
        q.record_dispatch("x2-match", channel="subprocess", agent="gemini", target="pid:1", model="")
    # Exact pinned agent and model succeeds at dispatch!
    assert q.record_dispatch("x2-match", channel="subprocess", agent="gemini", target="pid:1", model="model-A") is not None


def test_r1_f2_missing_actual_model_fails_closed_no_rung_released(q, tmp_path, monkeypatch):
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    # Unpinned dispatch where actual model was empty / unknown.
    _fail_dispatched(
        q, "x1",
        kind="agent_failed", reason="provider_error", provider_code="cyber_policy",
        agent="codex", model=None,
    )
    with q._connect() as conn:
        ev, reason = gate.provider_no_work_evidence(conn, "x1")
        assert ev is None and reason == "UNKNOWN_LINEAGE:provider_or_model_unknown"
    assert q.release_provider_no_work_failure("x1") is False
    assert _releases(q) == []

    # Named route also refuses without releasing or consuming a rung.
    req = extra("x1b", capability_id="lineage_design_round", replaces_task_id="x1",
                agent_override="codex", model="gpt-5")
    req.context["technical_extra_round"]["authorizer"] = "alfred"
    req.context["technical_extra_round"]["replaces_task_id"] = "x1"
    signed_rep = _signed_for_replace(
        q, tmp_path, review_id="review1", finding="111", replaces="x1", task_id="x1b"
    )
    denied(signed_rep, req, "UNKNOWN_LINEAGE:provider_or_model_unknown")


def test_r1_f2_changed_runtime_default_enforces_pinned_model_at_dispatch(
    q, tmp_path, monkeypatch, unused_tcp_port
):
    wt = tmp_path / "codex-wt"
    head = _init_git_repo(wt)
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    _fail_dispatched(
        q, "x1",
        kind="agent_failed", reason="provider_error", provider_code="cyber_policy",
        agent="codex", model="model-A", head_sha=head,
    )
    assert q.release_provider_no_work_failure("x1") is True
    assert q.enqueue(extra("x1b", agent_override="codex", model="model-A")) == "x1b"

    # Runtime default changes to model-B before x1b dispatches!
    monkeypatch.setenv("AGENT_CREW_CODEX_MODEL", "model-B")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: head)
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "fix gate")

    seen_cmds: list[list[str]] = []

    async def fake_codex(*args, stdout, **kwargs):
        seen_cmds.append(list(args))
        return SimpleNamespace(pid=12346, returncode=1, wait=AsyncMock(return_value=1))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_codex)
    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "x1b"
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "model-A"
    assert q.get_attribution("x1b")["model"] == "model-A"


# --- r1 Finding 3: Codex terminal missing num_turns fails closed & strict prelaunch proof ---

@pytest.mark.parametrize("lines,expected", [
    # Exact ChatGPT counterexample: error num_turns=0 then turn.failed without num_turns -> None.
    ([
        {"type": "error", "code": "invalid_model", "num_turns": 0},
        {"type": "turn.failed", "error": {"code": "invalid_model"}},
    ], None),
    # Reversed order -> None.
    ([
        {"type": "turn.failed", "error": {"code": "invalid_model"}},
        {"type": "error", "code": "invalid_model", "num_turns": 0},
    ], None),
    # Missing / bool / string / negative turns -> None.
    ([{"type": "turn.failed", "error": {"code": "invalid_model"}}], None),
    ([{"type": "error", "code": "invalid_model", "num_turns": False}], None),
    ([{"type": "error", "code": "invalid_model", "num_turns": True}], None),
    ([{"type": "error", "code": "invalid_model", "num_turns": "0"}], None),
    ([{"type": "error", "code": "invalid_model", "num_turns": -1}], None),
    # Completed activity alongside unanimous 0 turns -> None.
    ([
        {"type": "item.completed", "item": {"type": "command_execution"}},
        {"type": "turn.failed", "num_turns": 0, "error": {"code": "invalid_model"}},
    ], None),
    # Unanimous explicit 0 turns across all terminal outcomes (with harmless thread.started) -> 0.
    ([
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "error", "code": "invalid_model", "num_turns": 0},
        {"type": "turn.failed", "num_turns": 0, "error": {"code": "invalid_model"}},
    ], 0),
])
def test_r1_f3_codex_terminal_activity_and_missing_turns_fail_closed(tmp_path, lines, expected):
    log = tmp_path / "codex.log"
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    assert provider_num_turns_from_log(str(log), agent="codex") == expected


def test_r1_f3_codex_attempt_boundary_and_fake_prelaunch_rejected(q, tmp_path, monkeypatch):
    # Attempt boundary via since_offset isolates attempt 2 from attempt 1's missing turns.
    log = tmp_path / "codex_attempts.log"
    attempt1 = json.dumps({"type": "turn.failed", "error": {"code": "invalid_model"}}) + "\n"
    attempt2 = json.dumps({"type": "turn.failed", "num_turns": 0, "error": {"code": "invalid_model"}}) + "\n"
    log.write_text(attempt1 + attempt2)
    assert provider_num_turns_from_log(str(log), agent="codex", since_offset=0) is None
    assert provider_num_turns_from_log(str(log), agent="codex", since_offset=len(attempt1.encode())) == 0

    # Fake prelaunch proof when subprocess PID was actually bound must fail closed.
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    exhausted(q)
    assert q.enqueue(extra("x1")) == "x1"
    _fail_dispatched(
        q, "x1",
        kind="config_error", reason="config_error", provider_code="invalid_model",
        agent="codex", model="gpt-5", target="pid:99999",
        extra_error={"provider_launched": False, "launch_state": "not_launched", "not_run": True},
    )
    assert q.release_provider_no_work_failure("x1") is False


# --- r1 Finding 4: Nested code conflicts and AGY structured quota+timeout fail closed ---

@pytest.mark.parametrize("agent,record", [
    ("codex", {"type": "error", "codex_error_info": {"code": "cyber_policy", "type": "timeout"}}),
    ("codex", {"type": "error", "codex_error_info": {"code": "timeout", "type": "cyber_policy"}}),
    ("codex", {"type": "turn.failed", "error": {"codex_error_info": {"cyber_policy": {"type": "timeout"}}}}),
    ("agy", {
        "event": "result",
        "result": {
            "status": "ERROR",
            "num_turns": 0,
            "error": {"status": "RESOURCE_EXHAUSTED", "code": 429, "type": "timeout"},
        },
    }),
    ("gemini", {
        "status": "RESOURCE_EXHAUSTED",
        "error_code": 429,
        "type": "timeout",
    }),
])
def test_r1_f4_nested_and_structured_quota_conflicts_fail_closed(agent, record):
    parsed = classify_provider_record(agent, record, failed_at=1000)
    assert parsed is not None
    assert parsed["kind"] == FailureKind.AGENT_FAILED.value
    assert parsed["provider_code"] == "conflict"
    assert parsed["provider_code_conflict"] is True
    assert provider_no_work_failure_code(parsed) is None


def test_r1_f4_controls_ordinary_agy_quota_and_wrapper_policy_pass():
    # Ordinary AGY structured quota stays eligible provider_limit with retry semantics intact.
    quota = classify_provider_record(
        "agy",
        {
            "event": "result",
            "result": {
                "status": "ERROR",
                "num_turns": 0,
                "error": {"status": "RESOURCE_EXHAUSTED", "code": 429, "retry_after": 30},
            },
        },
        failed_at=1000,
    )
    assert quota == {
        "kind": FailureKind.PROVIDER_LIMIT.value,
        "provider_code": "resource_exhausted",
        "retry_after": 30.0,
        "retry_at": 1030.0,
    }
    assert provider_no_work_failure_code(quota) == ("provider_limit", "resource_exhausted")

    # Genuine wrapper + policy in either field order passes.
    for info in (
        {"code": "cyber_policy", "type": "internal_error"},
        {"code": "internal_error", "type": "cyber_policy"},
    ):
        pol = classify_provider_record("codex", {"type": "error", "codex_error_info": info})
        assert pol == {
            "kind": FailureKind.AGENT_FAILED.value,
            "provider_code": "cyber_policy",
            "retry_after": None,
        }
        assert provider_no_work_failure_code({**pol, "reason": "provider_error"}) == (
            "policy_refusal", "cyber_policy"
        )

    # Direct content_policy_refusal_code rejects nested conflicts too.
    assert content_policy_refusal_code({
        "kind": "agent_failed",
        "reason": "provider_error",
        "codex_error_info": {"code": "cyber_policy", "type": "timeout"},
    }) is None


# --- r1 Finding 5: Recovery hole on DB fault before commit + no destructive cleanup ---

def test_r1_f5_db_fault_preserves_obligation_refuses_reset_and_recovers_on_reconcile(
    spent, tmp_path, monkeypatch, unused_tcp_port
):
    q = spent
    wt = tmp_path / "codex-wt"
    head = _init_git_repo(wt)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: head)
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "fix gate")

    async def fake_codex(*args, stdout, **kwargs):
        stdout.write((json.dumps({
            "type": "error", "message": "Refused", "codex_error_info": "cyber_policy",
        }) + "\n").encode())
        return SimpleNamespace(pid=12345, returncode=1, wait=AsyncMock(return_value=1))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_codex)

    # Inject a persistent DB fault on record_failed_worktree_evidence so commit fails after retries.
    orig_record = TaskQueue.record_failed_worktree_evidence
    fault_calls = {"n": 0}

    def failing_record(self, *args, **kwargs):
        fault_calls["n"] += 1
        raise sqlite3.OperationalError("simulated disk I/O error")

    monkeypatch.setattr(TaskQueue, "record_failed_worktree_evidence", failing_record)

    # Track whether git checkout/clean was destructively executed.
    orig_subproc_run = subprocess.run
    reset_calls: list[list[str]] = []

    def tracking_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 4 and cmd[0] == "git" and cmd[3] in ("checkout", "clean"):
            reset_calls.append(cmd)
        return orig_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", tracking_run)

    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "term1"
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    assert fault_calls["n"] >= 1
    # Crucial: reset_safe did NOT stay True on DB fault -> no destructive git checkout/clean!
    assert reset_calls == []
    assert _releases(q) == []
    # Durable obligation spool survived the DB fault!
    spool_dir = q._worktree_obligation_dir()
    assert spool_dir is not None and len(list(tmp_path.glob("worktree_evidence_obligations/*.json"))) == 1

    # Restore DB health and simulate a dirty/reused worktree later — recovery MUST use
    # the immutable pre-reuse spool observation without re-inspecting the worktree!
    monkeypatch.setattr(TaskQueue, "record_failed_worktree_evidence", orig_record)
    (wt / "tracked.txt").write_text("later reused tree mutation\n")
    wt_inspect = AsyncMock(side_effect=AssertionError("must not re-inspect worktree"))
    monkeypatch.setattr(server, "_stash_dirty_worktree", wt_inspect)

    # Startup/reconcile replays the durable obligation, records clean+head, and releases once.
    app2 = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app2):
        pass
    assert wt_inspect.call_count == 0
    assert len(_releases(q)) == 1
    assert list(tmp_path.glob("worktree_evidence_obligations/*.json")) == []
    # Duplicate reconciliation is idempotent.
    assert q.reconcile_provider_no_work_releases(mark_lost_obligations=True) == []
    assert len(_releases(q)) == 1
    assert q.enqueue(terminal("term1b", model="strong")) == "term1b"


def test_r1_f5_dirty_worktree_db_fault_refuses_reset_and_recovers_dirty_no_release(
    spent, tmp_path, monkeypatch, unused_tcp_port
):
    q = spent
    wt = tmp_path / "codex-wt"
    head = _init_git_repo(wt)
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: head)
    assert q.enqueue(terminal("term1", model="strong")) == "term1"

    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "script"},
        "worktrees": {"codex": str(wt)},
    }))
    monkeypatch.delenv("AGENT_CREW_CONTRACT_EMIT_CMD", raising=False)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setattr(server, "_prepare_worktree_for_task", lambda *a, **kw: head)
    monkeypatch.setattr(server, "_format_task_message", lambda *a, **kw: "fix gate")

    async def fake_codex(*args, stdout, **kwargs):
        (wt / "tracked.txt").write_text("uncommitted work\n")
        stdout.write((json.dumps({
            "type": "error", "message": "Refused", "codex_error_info": "cyber_policy",
        }) + "\n").encode())
        return SimpleNamespace(pid=12345, returncode=1, wait=AsyncMock(return_value=1))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_codex)
    orig_record = TaskQueue.record_failed_worktree_evidence
    monkeypatch.setattr(
        TaskQueue, "record_failed_worktree_evidence",
        lambda self, *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("db fault")),
    )
    orig_subproc_run = subprocess.run
    reset_calls: list[list[str]] = []

    def tracking_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and len(cmd) >= 4 and cmd[0] == "git" and cmd[3] in ("checkout", "clean"):
            reset_calls.append(cmd)
        return orig_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", tracking_run)

    app = server.create_app(
        db_path=q.db_path, state_path=str(state), project="agent_crew", port=unused_tcp_port,
        watchdog_disabled=True, anomaly_disabled=True, coordinator_notify_fn=lambda msg: True,
    )
    with TestClient(app):
        claimed = q.dequeue(agent="codex", role="implementer", claimed_via="dispatcher")
        assert claimed is not None and claimed.task_id == "term1"
        asyncio.run(app.state.dispatch_task(claimed, "implementer"))

    assert reset_calls == []
    assert _releases(q) == []

    # Recover DB: spool replays dirty wip_stash evidence and does NOT release the rung.
    monkeypatch.setattr(TaskQueue, "record_failed_worktree_evidence", orig_record)
    assert q.reconcile_provider_no_work_releases(mark_lost_obligations=True) == []
    assert _releases(q) == []
    assert q.get_task("term1").error_info["worktree_clean"] is False
    assert q.get_task("term1").error_info.get("wip_stash")
    denied(q, terminal("term1b", model="strong"), "terminal_rounds_exhausted")


@pytest.fixture
def pending_worktree_obligation(spent, monkeypatch):
    monkeypatch.setattr(TaskQueue, "_resolve_review_head", lambda *a: HEAD_A)
    assert spent.enqueue(terminal("term1", model="strong")) == "term1"
    _fail_dispatched(spent, "term1", model="strong", record_worktree_evidence=False)
    binding = spent.get_failed_attempt_binding("term1")
    assert binding is not None
    return {
        "task_id": "term1",
        "expected_attempt": binding["dispatch_attempt"],
        "expected_receipt_id": binding["receipt_id"],
        "expected_result_posted_at": binding["result_posted_at"],
        "expected_failure_event_id": binding["failure_event_id"],
        "head_sha": HEAD_A,
        "observed_at": binding["result_posted_at"],
        "worktree_clean": True,
        "release": True,
    }


@pytest.mark.parametrize("patch, omit", [
    ({"worktree_clean": "false"}, None),
    ({"release": "false"}, None),
    ({"worktree_clean": 1}, None),
    ({"release": 1}, None),
    ({}, "worktree_clean"),
    ({}, "release"),
    ({}, "observed_at"),
    ({"observed_at": None}, None),
    ({"observed_at": float("nan")}, None),
    ({"observed_at": float("inf")}, None),
    ({"observed_at": True}, None),
    ({"observed_at": 0}, None),
    ({"observed_at": 10**12}, None),
    ({"worktree_clean": "false", "release": "false"}, "observed_at"),
], ids=[
    "clean-string", "release-string", "clean-int", "release-int",
    "missing-clean", "missing-release", "missing-time", "null-time",
    "nan", "infinity", "bool-time", "stale", "future", "combined",
])
def test_restart_holds_malformed_worktree_obligation(
    spent, pending_worktree_obligation, tmp_path, patch, omit
):
    obligation = {**pending_worktree_obligation, **patch}
    if omit:
        del obligation[omit]
    assert spent.persist_worktree_evidence_obligation(obligation)

    restarted = TaskQueue(spent.db_path)
    assert restarted.reconcile_provider_no_work_releases(mark_lost_obligations=True) == []
    info = restarted.get_task("term1").error_info
    assert info["worktree_evidence_state"] == "unobserved_lost"
    assert "worktree_clean" not in info
    assert "worktree_evidence_observed_at" not in info
    assert restarted.reconcile_provider_no_work_releases(mark_lost_obligations=True) == []
    assert restarted.release_provider_no_work_failure("term1") is False
    assert _releases(restarted) == []
    denied(restarted, terminal("term1b"), "terminal_rounds_exhausted")
    signed = _signed_for_replace(
        restarted, tmp_path, review_id="review5", finding="555", replaces="term1", task_id="term1b"
    )
    denied(signed, _named_terminal("term1b", "term1"), "worktree_edits_recorded")


@pytest.mark.parametrize("clean", [True, False])
def test_restart_replays_valid_worktree_obligation_once(spent, pending_worktree_obligation, clean):
    obligation = {**pending_worktree_obligation, "worktree_clean": clean}
    assert spent.persist_worktree_evidence_obligation(obligation)
    restarted = TaskQueue(spent.db_path)
    released = restarted.reconcile_provider_no_work_releases(mark_lost_obligations=True)
    assert released == (["term1"] if clean else [])
    info = restarted.get_task("term1").error_info
    assert info["worktree_clean"] is clean
    assert info["worktree_evidence_observed_at"] == obligation["observed_at"]
    assert restarted.reconcile_provider_no_work_releases(mark_lost_obligations=True) == []
    if clean:
        assert len(_releases(restarted)) == 1
        assert restarted.enqueue(terminal("term1b")) == "term1b"
    else:
        assert _releases(restarted) == []
        denied(restarted, terminal("term1b"), "terminal_rounds_exhausted")


@pytest.mark.parametrize("field, reason", [
    ("worktree_clean", "invalid_worktree_clean"),
    ("release", "invalid_release"),
    ("observed_at", "invalid_observed_at"),
])
def test_setter_rejects_malformed_worktree_evidence(spent, pending_worktree_obligation, field, reason):
    obligation = pending_worktree_obligation.copy()
    if field == "observed_at":
        del obligation[field]
    else:
        obligation[field] = "false"
    assert spent.record_failed_worktree_evidence(**obligation) == {
        "recorded": False, "released": False, "reason": reason,
    }
    assert spent.get_task("term1").error_info["worktree_evidence_state"] == "pending"
    assert _releases(spent) == []
