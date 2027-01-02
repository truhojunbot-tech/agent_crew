"""#1288 (#1254 follow-up): single gemini-family bucket fallback (Quota 144224z).

agy meters all Gemini models as one quota and does not report Neon by id or
display name. When ``pools.agy_buckets`` has no exact model match and exactly
one ``family == "gemini"`` bucket, the Gemini window-share check uses that
bucket. Zero or 2+ gemini-family buckets with no exact match, duplicate exact
matches, empty pins, ``DEFAULT_GEMINI_MODEL``, and claude-only signals stay
fail-closed.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from agent_crew import pool_signal
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

pytestmark = pytest.mark.gemini_policy

NEON_PIN = "Gemini 4 Neon (High)"
CLAUDE_MODEL_IDS = [
    "claude-opus-5-5-high",
    "claude-opus-5-5-low",
    "claude-opus-5-5-medium",
    "claude-sonnet-5-5-high",
    "claude-sonnet-5-5-low",
    "claude-sonnet-5-5-medium",
]
CLAUDE_DISPLAY_NAMES = [
    "Claude Opus 5.5 (High)",
    "Claude Opus 5.5 (Low)",
    "Claude Opus 5.5 (Medium)",
    "Claude Sonnet 5.5 (High)",
    "Claude Sonnet 5.5 (Low)",
    "Claude Sonnet 5.5 (Medium)",
]
# 14:30Z / 14:38:59Z pace_signal.json shape: no Neon id or display name.
REAL_GEMINI_MODEL_IDS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash-thinking",
    "gemini-3-flash",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash-tiered",
    "gemini-4-hydrogen-sonar",
    "gemini-nano-banana-3",
]
REAL_GEMINI_DISPLAY_NAMES = [
    "Gemini 3.5 Flash Lite",
    "Gemini 3 Flash",
    "Gemini 3.1 Flash Image",
    "Gemini 3.1 Flash Lite",
    "gemini-3.8-flash-tiered",
    "gemini-4-hydrogen-sonar",
    "Nano Banana 3",
]


def _make_signal(
    *,
    gemini_fraction: float = 0.80,
    claude_fraction: float = 1.0,
    buckets: list[dict] | None = None,
    account_state: str = "AVAILABLE",
    account_fraction: float | None = None,
    generated_age_sec: int = 0,
    fetched_age_sec: int = 0,
    gemini_reset_delta_sec: int = 2700,
    claude_reset_delta_sec: int = 18000,
) -> dict:
    now = datetime.now(timezone.utc)
    generated = (now - timedelta(seconds=generated_age_sec)).isoformat()
    fetched = (now - timedelta(seconds=fetched_age_sec)).isoformat()
    gemini_reset = (now + timedelta(seconds=gemini_reset_delta_sec)).isoformat()
    claude_reset = (now + timedelta(seconds=claude_reset_delta_sec)).isoformat()

    claude_bucket = {
        "family": "claude",
        "model_ids": list(CLAUDE_MODEL_IDS),
        "display_name": CLAUDE_DISPLAY_NAMES[0],
        "display_names": list(CLAUDE_DISPLAY_NAMES),
        "remaining_fraction": claude_fraction,
        "reset_at": claude_reset,
        "fetched_at": fetched,
        "state": "AVAILABLE",
        "reason": "agy_api_quota",
    }
    gemini_bucket = {
        "family": "gemini",
        "model_ids": list(REAL_GEMINI_MODEL_IDS),
        "display_name": REAL_GEMINI_DISPLAY_NAMES[0],
        "display_names": list(REAL_GEMINI_DISPLAY_NAMES),
        "remaining_fraction": gemini_fraction,
        "reset_at": gemini_reset,
        "fetched_at": fetched,
        "state": "AVAILABLE",
        "reason": "agy_api_quota",
    }
    effective_buckets = [claude_bucket, gemini_bucket] if buckets is None else buckets
    eff_fraction = gemini_fraction if account_fraction is None else account_fraction
    effective = {
        "state": account_state,
        "remaining_fraction": eff_fraction if account_state == "AVAILABLE" else None,
        "reset_at": gemini_reset if account_state == "AVAILABLE" else None,
        "reason": "agy_api_quota" if account_state == "AVAILABLE" else "agy_api_quota_conflict_429_no_reset",
        "source": "gemini_monitor/quota_cache.json:agy_api_quota",
    }
    return {
        "generated_at": generated,
        "balance": {
            "action": "none",
            "reason": "",
            "numbers": {
                "admissions_rule": "open",
                "admissions_rule_reason": "test",
            },
        },
        "pools": {
            "gemini": effective,
            "agy_buckets": {
                "state": "OK",
                "reason": "agy_api_quota",
                "fetched_at": fetched,
                "buckets": effective_buckets,
            },
        },
    }


def _write(tmp_path, payload: dict) -> str:
    path = tmp_path / "pace_signal.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    "fraction, expected_rule",
    [
        (0.80, pool_signal.OPEN),
        (0.60, pool_signal.OPEN),
        (0.59, pool_signal.HOLD),
        (0.28876513, pool_signal.HOLD),
    ],
)
def test_neon_pin_resolves_to_single_gemini_bucket_and_enforces_fraction(
    tmp_path, monkeypatch, fraction, expected_rule,
):
    """14:30Z shape (claude=1.0 + single gemini bucket without Neon): Neon pin uses gemini fraction."""
    path = _write(tmp_path, _make_signal(gemini_fraction=fraction, claude_fraction=1.0))
    (tmp_path / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    sig = pool_signal.read_pool_signal(state_dir=str(tmp_path), pool=pool_signal.GEMINI_POOL)
    assert sig["rule"] == expected_rule
    assert sig["model"] == NEON_PIN
    assert f"remaining_fraction={fraction}" in sig["reason"]
    assert pool_signal.UNKNOWN_REASON not in sig["reason"]
    if expected_rule == pool_signal.OPEN:
        assert "code" not in sig
    else:
        assert sig["code"] == pool_signal.GEMINI_HOLD


def test_neon_pin_uses_single_gemini_bucket_reset_not_claude_reset(tmp_path, monkeypatch):
    """Elapsed reset_at on the single gemini bucket still fails closed even when claude bucket is fresh."""
    payload = _make_signal(
        gemini_fraction=0.80,
        claude_fraction=1.0,
        gemini_reset_delta_sec=-10,
        claude_reset_delta_sec=18000,
    )
    # Keep account effective reset in the future so the bucket reset check itself is what trips.
    payload["pools"]["gemini"]["reset_at"] = (
        datetime.now(timezone.utc) + timedelta(hours=2)
    ).isoformat()
    path = _write(tmp_path, payload)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]
    assert "unavailable or elapsed" in sig["reason"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generated_age_sec": 3700},
        {"fetched_age_sec": 1900},
        {"account_state": "EXHAUSTED"},
        {"account_state": "UNKNOWN"},
    ],
)
def test_single_bucket_preserves_stale_and_account_state_checks(tmp_path, monkeypatch, kwargs):
    path = _write(tmp_path, _make_signal(gemini_fraction=0.80, **kwargs))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]


def test_neon_pin_does_not_park_task_with_single_bucket_open_signal(tmp_path, monkeypatch):
    """Failure case: a Neon pin must not park at enqueue with an open single-bucket signal."""
    path = _write(tmp_path, _make_signal(gemini_fraction=0.80, claude_fraction=1.0))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    base = tmp_path / "alpha_engine"
    base.mkdir()
    (base / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    (base / "state.json").write_text(json.dumps({"project": "alpha_engine"}), encoding="utf-8")
    queue = TaskQueue(str(base / "tasks.db"))

    queue.enqueue(
        TaskRequest(
            task_id="impl-neon-open",
            task_type="implement",
            description="neon single bucket open",
            branch="agent/1288",
            project="alpha_engine",
            context={"risk_tier": 1, "agent_override": "gemini"},
        )
    )
    assert queue.get_task_status("impl-neon-open") == "pending"

    # Below reserve (14:38:59Z live fraction 0.28876513, claude=1.0) parks on share, not UNKNOWN.
    _write(tmp_path, _make_signal(gemini_fraction=0.28876513, claude_fraction=1.0))
    queue.enqueue(
        TaskRequest(
            task_id="impl-neon-below-reserve",
            task_type="implement",
            description="neon single bucket hold",
            branch="agent/1288",
            project="alpha_engine",
            context={"risk_tier": 1, "agent_override": "gemini"},
        )
    )
    assert queue.get_task_status("impl-neon-below-reserve") == "waiting_pool"
    event = queue.get_exec_state("impl-neon-below-reserve")["events"][-1]
    assert event["code"] == pool_signal.GEMINI_HOLD
    assert "remaining_fraction=0.28876513" in event["reason"]
    assert pool_signal.UNKNOWN_REASON not in event["reason"]


def test_two_gemini_buckets_with_no_match_returns_pool_signal_unknown(tmp_path, monkeypatch):
    """Failure case: fallback must never apply when 2+ gemini-family buckets exist."""
    base = _make_signal(gemini_fraction=0.85, claude_fraction=1.0)
    claude_bucket, gem1 = base["pools"]["agy_buckets"]["buckets"]
    gem2 = {
        **gem1,
        "model_ids": ["gemini-4-argon-high"],
        "display_name": "Gemini 4 Argon (High)",
        "display_names": ["Gemini 4 Argon (High)"],
        "remaining_fraction": 0.90,
    }
    base["pools"]["agy_buckets"]["buckets"] = [claude_bucket, gem1, gem2]
    path = _write(tmp_path, base)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]
    assert f"expected one Gemini bucket for {NEON_PIN}" in sig["reason"]


@pytest.mark.parametrize("only_claude", [True, False])
def test_zero_gemini_buckets_returns_pool_signal_unknown_and_never_uses_claude(
    tmp_path, monkeypatch, only_claude,
):
    """Failure case: zero gemini buckets stays UNKNOWN; claude bucket is never used for Gemini."""
    base = _make_signal(gemini_fraction=1.0, claude_fraction=1.0)
    claude_bucket = base["pools"]["agy_buckets"]["buckets"][0]
    # Even if effective reset/fraction matches the claude bucket, claude must never satisfy Gemini.
    base["pools"]["gemini"]["reset_at"] = claude_bucket["reset_at"]
    base["pools"]["gemini"]["remaining_fraction"] = claude_bucket["remaining_fraction"]
    base["pools"]["agy_buckets"]["buckets"] = [claude_bucket] if only_claude else []
    path = _write(tmp_path, base)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", NEON_PIN)

    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]
    assert f"expected one Gemini bucket for {NEON_PIN}" in sig["reason"]


@pytest.mark.parametrize(
    "pin, hydro_frac, argon_frac, expected_rule",
    [
        ("gemini-4-hydrogen-sonar", 0.85, 0.30, pool_signal.OPEN),
        ("gemini-4-hydrogen-sonar", 0.30, 0.85, pool_signal.HOLD),
        ("gemini-4-argon-high", 0.85, 0.30, pool_signal.HOLD),
        ("gemini-4-argon-high", 0.30, 0.85, pool_signal.OPEN),
    ],
)
def test_exact_id_match_wins_when_multiple_gemini_buckets_exist(
    tmp_path, monkeypatch, pin, hydro_frac, argon_frac, expected_rule,
):
    base = _make_signal(gemini_fraction=hydro_frac, claude_fraction=1.0)
    claude_bucket, hydro_bucket = base["pools"]["agy_buckets"]["buckets"]
    argon_bucket = {
        **hydro_bucket,
        "model_ids": ["gemini-4-argon-high"],
        "display_name": "Gemini 4 Argon (High)",
        "display_names": ["Gemini 4 Argon (High)"],
        "remaining_fraction": argon_frac,
    }
    base["pools"]["agy_buckets"]["buckets"] = [claude_bucket, hydro_bucket, argon_bucket]
    path = _write(tmp_path, base)
    (tmp_path / "limits.json").write_text(json.dumps({"gemini_reserve_fraction": 0.6}))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)

    sig = pool_signal.read_pool_signal(
        state_dir=str(tmp_path), pool=pool_signal.GEMINI_POOL, gemini_model=pin)
    assert sig["rule"] == expected_rule
    assert sig["model"] == pin
    assert pool_signal.UNKNOWN_REASON not in sig["reason"]


def test_duplicate_exact_matches_keep_ambiguous_error(tmp_path, monkeypatch):
    base = _make_signal(gemini_fraction=0.80, claude_fraction=1.0)
    claude_bucket, gem1 = base["pools"]["agy_buckets"]["buckets"]
    gem2 = {**gem1, "remaining_fraction": 0.90}
    base["pools"]["agy_buckets"]["buckets"] = [claude_bucket, gem1, gem2]
    path = _write(tmp_path, base)
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)

    sig = pool_signal.read_pool_signal(
        pool=pool_signal.GEMINI_POOL,
        gemini_model="gemini-4-hydrogen-sonar",
    )
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]
    assert "expected one Gemini bucket for gemini-4-hydrogen-sonar" in sig["reason"]


@pytest.mark.parametrize("bad_pin", [pool_signal.DEFAULT_GEMINI_MODEL, "", "   ", None])
def test_default_gemini_model_and_empty_pin_still_refused(tmp_path, monkeypatch, bad_pin):
    path = _write(tmp_path, _make_signal(gemini_fraction=0.90, claude_fraction=1.0))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, path)
    monkeypatch.delenv("AGENT_CREW_GEMINI_MODEL", raising=False)

    sig = pool_signal.read_pool_signal(pool=pool_signal.GEMINI_POOL, gemini_model=bad_pin)
    assert sig["rule"] == pool_signal.UNKNOWN
    assert sig["code"] == pool_signal.GEMINI_HOLD
    assert pool_signal.UNKNOWN_REASON in sig["reason"]
