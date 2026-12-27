"""Read-only adapter for an external tokenomics policy contract (#342).

This package deliberately does not implement economics policy.  It validates
an external JSON contract enough to preserve its recommendation as a receipt,
then leaves the crew's baseline cascade untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Policy:
    stamp: tuple[int, ...]
    mtime: float
    sha: str
    contract: dict
    decisions: dict[str, dict]


# Only the newest revision per resolved path. Also bound the number of paths
# in case a long-running process switches between projects.
_MAX_POLICIES = 4
_policies: OrderedDict[str, _Policy] = OrderedDict()
_policy_lock = threading.Lock()


@lru_cache(maxsize=_MAX_POLICIES)
def _resolved_path(path: str, device: int, inode: int) -> str:
    # Avoid walking every path component on a hit. A retargeted symlink
    # changes the identity observed by stat() on the configured path.
    return os.path.realpath(path)


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    # Also invalidate on replacement or permission changes (e.g. chmod).
    return info.st_mtime_ns, info.st_size, info.st_dev, info.st_ino, info.st_ctime_ns


def _read_policy(path: str) -> _Policy:
    with _policy_lock:
        info = os.stat(path)
        key = _resolved_path(os.path.abspath(path), info.st_dev, info.st_ino)
        cached = _policies.get(key)
        if cached is not None and cached.stamp == _stamp(info):
            _policies.move_to_end(key)
            return cached

        with open(path, "rb") as handle:
            info = os.fstat(handle.fileno())
            raw = handle.read()
        sha = hashlib.sha256(raw).hexdigest()
        try:
            contract = json.loads(raw)
        except (ValueError, TypeError):
            # Even an invalid JSON document has a citation SHA.
            contract = None
        if not isinstance(contract, dict):
            contract = {}
        index = {}
        decisions = contract.get("decisions")
        if isinstance(decisions, list):
            for item in decisions:
                if isinstance(item, dict) and isinstance(item.get("task_id"), str):
                    # Preserve the old linear search's first match.
                    index.setdefault(item["task_id"], item)
        policy = _Policy(_stamp(info), info.st_mtime, sha, contract, index)
        _policies[key] = policy
        _policies.move_to_end(key)
        if len(_policies) > _MAX_POLICIES:
            _policies.popitem(last=False)
        return policy


def quality_evidence(recommendation: Any) -> tuple[str, str | None]:
    """Normalize quota-core's optional evidence state without guessing a boolean."""
    if not isinstance(recommendation, dict) or "quality_evidence_state" not in recommendation:
        return "legacy_absent", None
    state = recommendation["quality_evidence_state"]
    if state not in ("preserving", "not_preserving", "unknown"):
        state = "unknown"
    reason = {"unknown": "quality_evidence_unknown",
              "not_preserving": "quality_evidence_not_preserving"}.get(state)
    return state, reason


def _quality_gated(recommendation: dict) -> dict:
    state, veto = quality_evidence(recommendation)
    effective = recommendation
    if veto and "recommended_max_review_fix_rounds" in recommendation:
        effective = {**recommendation, "recommended_max_review_fix_rounds": None}
    return {"recommendation": effective, "raw_recommendation": recommendation,
            "quality_evidence_state": state, "quality_veto_reason": veto}


def shadow_recommendation(task) -> dict[str, Any]:
    return shadow_recommendation_for_task_id(task.task_id)


def shadow_recommendation_for_task_id(task_id: str) -> dict[str, Any]:
    """Return a counterfactual recommendation, never an execution command.

    Missing/unreadable contracts are represented explicitly as ``baseline``;
    availability can affect observability, never admission or STOP behavior.
    """
    path = (os.getenv("AGENT_CREW_TOKENOMICS_POLICY_PATH") or "").strip()
    baseline = {"decision_source": "baseline", "policy_version": None,
                "recommendation": None, "reason": "policy_unavailable",
                "contract_sha": None}
    if not path:
        return baseline
    contract_sha = None
    try:
        policy = _read_policy(path)
        contract_sha = policy.sha
        contract = policy.contract
        # quota-core #80 / PR #81 v1.0 is a shadow report containing one
        # decision per task. Agent Crew consumes it as opaque evidence; it
        # never evaluates or applies the policy itself.
        if contract.get("contract_version") == "1.0" and contract.get("mode") == "shadow":
            decisions = contract.get("decisions")
            if not isinstance(decisions, list):
                return {**baseline, "contract_sha": contract_sha}
            recommendation = copy.deepcopy(policy.decisions.get(task_id))
            if not isinstance(recommendation, dict):
                return {**baseline, "reason": "task_decision_unavailable",
                        "contract_sha": contract_sha}
            return {"decision_source": "quota_core_contract",
                    "policy_version": contract["contract_version"],
                    "produced_at": copy.deepcopy(contract.get("produced_at")),
                    "contract_mtime": policy.mtime,
                    **_quality_gated(recommendation),
                    "reason": "shadow_only", "contract_sha": contract_sha}
        if "contract_version" in contract:
            logger.warning("unsupported tokenomics policy contract version %r at %s",
                           contract.get("contract_version"), path)
            return {**baseline, "reason": "contract_version_unsupported",
                    "contract_sha": contract_sha}
        if not isinstance(contract.get("recommendation"), dict):
            return {**baseline, "contract_sha": contract_sha}
        return {"decision_source": "quota_core_contract",
                "policy_version": copy.deepcopy(contract.get("version")),
                **_quality_gated(copy.deepcopy(contract["recommendation"])),
                "reason": "shadow_only", "contract_sha": contract_sha}
    except (OSError, ValueError, TypeError):
        return {**baseline, "contract_sha": contract_sha}
