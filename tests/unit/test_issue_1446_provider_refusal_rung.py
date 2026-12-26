"""#1446 & #1324: no-work provider refusals must not spend a lineage rung."""
import asyncio
import base64
import hashlib
import itertools
import json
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
    provider_failure_from_log,
    provider_no_work_failure_code,
    provider_num_turns_from_log,
)
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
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
    model: str | None = None,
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
    assert claimed is not None and claimed.task_id == task_id
    patch = {"worktree_base_sha": head_sha, **(context_patch or {})}
    nonce = queue.record_dispatch(
        task_id, channel="subprocess", agent=agent, target="pid:12345",
        context_patch=patch,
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
        queue.record_failed_worktree_evidence(
            task_id,
            worktree_clean=worktree_clean,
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

    # Replacement admitted on the same finding; total extra rounds remains 2.
    assert q.enqueue(extra("x2b", parent="review2", finding="c222")) == "x2b"
    with q._connect() as conn:
        assert len(gate._lineage_admissions(conn, {"root"})) == 2

    # Second failure on the replacement does NOT release; third attempt is refused.
    _fail_dispatched(
        q, "x2b",
        kind=kind, reason=reason, provider_code=provider_code,
        agent="codex", extra_error={"provider_num_turns": 0},
    )
    assert q.release_provider_no_work_failure(
        "x2b", current_head_sha=HEAD_A, worktree_clean=True
    ) is False
    denied(q, extra("x2c", parent="review2", finding="c222"), "review_already_used")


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
        agent="codex", extra_error={"provider_num_turns": 0},
    )
    req = extra("x2b", parent="review2", finding="c222",
                capability_id="lineage_design_round", replaces_task_id="x2")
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
    denied(q, terminal("term1b", model="strong"), "terminal_rounds_exhausted")

    # Now persist immutable positive worktree evidence WITHOUT releasing (simulating crash
    # between evidence write and release receipt insertion).
    rec = q.record_failed_worktree_evidence(
        "term1", worktree_clean=True, head_sha=HEAD_A, release=False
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
    alt_provider = extra("x2-claude", parent="review2", finding="c222", agent_override="claude")
    denied(q, alt_provider, "provider_mismatch")
    # Attempting to attach a different model pin is refused.
    alt_model = extra("x2-model", parent="review2", finding="c222", model="other-model")
    denied(q, alt_model, "model_mismatch")
    # Exact same provider/rung succeeds, consumes once, and blocks duplicate/chained transfers.
    assert q.enqueue(extra("x2b", parent="review2", finding="c222")) == "x2b"
    denied(q, extra("x2-dup", parent="review2", finding="c222", replaces_task_id="x2"),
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
        agent="codex", extra_error={
            "provider_launched": False, "launch_state": "not_launched", "not_run": True,
        },
    )
    assert q.release_provider_no_work_failure("x2") is True
    assert q.enqueue(extra("x2b", parent="review2", finding="c222")) == "x2b"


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
        agent="codex", extra_error={"provider_num_turns": 0},
    )
    # Worktree evidence is persisted (release=False) simulating split crash before release.
    assert _releases(q) == []
    assert q.reconcile_provider_no_work_releases() == ["x1"]
    assert len(_releases(q)) == 1
    # Replay is idempotent.
    assert q.reconcile_provider_no_work_releases() == []
    assert len(_releases(q)) == 1

    # Also verify dirty worktree evidence is immutable (cannot be overwritten as clean).
    assert q.enqueue(extra("x1b")) == "x1b"
    review(q, "x1b", "review2")
    refuse(q, "review2")
    assert q.enqueue(extra("x2", parent="review2", finding="c222")) == "x2"
    _fail_dispatched(
        q, "x2",
        kind="agent_failed", reason="provider_error", provider_code="cyber_policy",
        record_worktree_evidence=False,
    )
    q.record_failed_worktree_evidence(
        "x2", worktree_clean=False, wip_stash=HEAD_C, wip_worktree="/tmp/wt", release=False
    )
    # Second call attempting to flip dirty -> clean must NOT overwrite immutable evidence.
    res = q.record_failed_worktree_evidence(
        "x2", worktree_clean=True, head_sha=HEAD_A, release=True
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
