"""#1474: the watchdog should only pay for new policy and receipt inputs."""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from agent_crew import tokenomics_shadow
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.tokenomics_shadow import shadow_recommendation_for_task_id as lookup


@pytest.fixture
def policy(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    monkeypatch.setenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", str(path))
    return path


def _emit(path, *decisions):
    path.write_text(json.dumps({
        "contract_version": "1.0", "mode": "shadow",
        "produced_at": datetime.now(timezone.utc).isoformat(),
        "decisions": decisions,
    }))


def test_sweep_opens_policy_once(policy, tmp_db, monkeypatch):
    queue = TaskQueue(tmp_db)
    for i in range(5):
        queue.enqueue(TaskRequest(f"test-{i}", "test", "run", branch=f"agent/{i}"))
    _emit(policy)
    reader = Mock(wraps=open)
    monkeypatch.setattr(tokenomics_shadow, "open", reader, raising=False)
    assert queue.reresolve_tokenomics_shadow_receipts() == 5
    assert reader.call_count == 1


def test_policy_reloaded_for_mtime_or_size_change(policy, monkeypatch):
    reader = Mock(wraps=open)
    monkeypatch.setattr(tokenomics_shadow, "open", reader, raising=False)
    stamp = time.time_ns()
    for n, (value, mtime) in enumerate([
        ("a", stamp), ("b", stamp + 10**9), ("longer", stamp + 10**9),
    ], 1):
        _emit(policy, {"task_id": "t", "value": value})
        os.utime(policy, ns=(mtime, mtime))
        result = lookup("t")
        assert result["recommendation"]["value"] == value
        assert result["contract_mtime"] == policy.stat().st_mtime
        assert result["contract_sha"] == hashlib.sha256(policy.read_bytes()).hexdigest()
        assert lookup("t") == result
        assert reader.call_count == n


def test_cache_preserves_first_match_and_isolates_callers(policy):
    _emit(policy, None, {"task_id": []}, {"task_id": "t", "nested": [1]},
          {"task_id": "t", "nested": [2]})
    lookup("t")["recommendation"]["nested"].append(3)
    assert lookup("t")["raw_recommendation"]["nested"] == [1]
    policy.unlink()
    assert lookup("t") == {"decision_source": "baseline", "policy_version": None,
                           "recommendation": None, "reason": "policy_unavailable",
                           "contract_sha": None}
    policy.write_bytes(b"{")
    assert lookup("t")["contract_sha"] == hashlib.sha256(b"{").hexdigest()


def test_pending_evidence_skipped_until_inputs_change(policy, tmp_db, monkeypatch):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("pending", "test", "run", branch="agent/pending"))
    with queue._connect() as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET shadow_contract_sha='prior', "
                     "shadow_decision_source='quota_core_contract', "
                     "shadow_resolved_at=1, evidence_updated_at=2")
        conn.execute("UPDATE tasks SET result_posted_at=1")
    _emit(policy)
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    prior = queue.get_tokenomics_shadow_receipt("pending")
    assert prior["shadow_contract_sha"] == "prior"
    refresh = Mock(wraps=queue._shadow_refresh_inputs)
    monkeypatch.setattr(queue, "_shadow_refresh_inputs", refresh)
    assert queue.reresolve_tokenomics_shadow_receipts() == 0
    refresh.assert_not_called()
    assert queue.get_tokenomics_shadow_receipt("pending") == prior

    with queue._connect() as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET evidence_updated_at=3")
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    assert queue.reresolve_tokenomics_shadow_receipts() == 0
    _emit(policy, {"task_id": "pending"})
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    updated = queue.get_tokenomics_shadow_receipt("pending")
    assert updated["shadow_contract_sha"] == hashlib.sha256(policy.read_bytes()).hexdigest()
    assert updated["shadow_resolved_at"] >= updated["evidence_updated_at"]


def test_expired_baseline_retries_on_new_policy(policy, tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("expired", "test", "run", branch="agent/expired"))
    with queue._connect() as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET created_at=1")
    policy.write_bytes(b"{")
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    assert queue.reresolve_tokenomics_shadow_receipts() == 0
    _emit(policy)
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    assert queue.get_tokenomics_shadow_receipt("expired")["shadow_reason"] == "UNKNOWN_NOT_IN_CONTRACT"


def test_replaced_or_unreadable_policy_never_serves_old_decision(policy, monkeypatch):
    _emit(policy, {"task_id": "a"})
    assert lookup("a")["recommendation"] == {"task_id": "a"}
    replacement = policy.with_suffix(".new")
    _emit(replacement, {"task_id": "b"})
    replacement.replace(policy)
    with monkeypatch.context() as patch:
        patch.setattr(tokenomics_shadow, "open", Mock(side_effect=PermissionError), raising=False)
        assert lookup("a")["contract_sha"] is None
    assert lookup("b")["recommendation"] == {"task_id": "b"}


def test_resolved_path_holds_one_revision(policy, monkeypatch):
    alias = policy.with_suffix(".link")
    alias.symlink_to(policy)
    reader = Mock(wraps=open)
    monkeypatch.setattr(tokenomics_shadow, "open", reader, raising=False)
    monkeypatch.setattr(tokenomics_shadow, "_policies", tokenomics_shadow.OrderedDict())
    for i in range(5):
        _emit(policy, {"task_id": str(i)})
        os.utime(policy, (i + 1, i + 1))
        monkeypatch.setenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", str(policy))
        assert lookup(str(i))["recommendation"] == {"task_id": str(i)}
        monkeypatch.setenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", str(alias))
        assert lookup(str(i))["recommendation"] == {"task_id": str(i)}
    assert reader.call_count == 5
    assert len(tokenomics_shadow._policies) == 1


def test_changed_predecessor_result_wakes_pending_receipt(policy, tmp_db):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("parent", "implement", "run", branch="agent/parent"))
    queue.enqueue(TaskRequest("child", "test", "run", branch="agent/child",
                              context={"prev_task_id": "parent"}))
    with queue._connect() as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET evidence_updated_at=2 "
                     "WHERE task_id='child'")
    _emit(policy, {"task_id": "parent"})
    assert queue.reresolve_tokenomics_shadow_receipts() == 2
    assert queue.reresolve_tokenomics_shadow_receipts() == 0
    with queue._connect() as conn:
        conn.execute("UPDATE tasks SET result_posted_at=1 WHERE task_id='parent'")
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    row = queue.get_tokenomics_shadow_receipt("child")
    assert json.loads(row["shadow_recommendation_json"])["cited_task_id"] == "parent"


def test_changed_economics_and_failed_row_retried_with_same_policy(policy, tmp_db, monkeypatch):
    queue = TaskQueue(tmp_db)
    queue.enqueue(TaskRequest("t", "test", "run", branch="agent/t"))
    queue.record_attribution("t")
    with queue._connect() as conn:
        conn.execute("UPDATE tokenomics_shadow_receipts SET evidence_updated_at=2")
    _emit(policy)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "_refresh_shadow_in_txn", Mock(side_effect=RuntimeError))
        assert queue.reresolve_tokenomics_shadow_receipts() == 0
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    assert queue.reresolve_tokenomics_shadow_receipts() == 0
    with queue._connect() as conn:
        conn.execute("UPDATE task_attribution SET output_tokens=42 WHERE task_id='t'")
    assert queue.reresolve_tokenomics_shadow_receipts() == 1
    row = queue.get_tokenomics_shadow_receipt("t")
    assert json.loads(row["economics_json"])["output_tokens"] == 42
