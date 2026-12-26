"""Typed local and provider failure evidence used by retry and escalation decisions.

For provider failures, only provider-owned JSON events are interpreted. Codex
supplies quota and capacity as terminal error messages in those events; echoed
prompts, pane captures, and diagnostic log lines never classify a failure.
"""

from __future__ import annotations

import datetime
import json
import math
import re
import sqlite3
import time
from enum import Enum
from typing import Optional

from agent_crew.role_mapping import is_agy_runner


class FailureKind(str, Enum):
    PROVIDER_LIMIT = "provider_limit"
    CAPACITY = "capacity"
    TRANSIENT = "transient"
    CONFIG_ERROR = "config_error"
    TIMEOUT = "timeout"
    AGENT_FAILED = "agent_failed"
    TEST_FAILURE = "test_failure"


def exception_failure_kind(exc: Exception) -> FailureKind:
    """Local configuration failures are transient only for SQLite contention."""
    if isinstance(exc, sqlite3.OperationalError):
        # SQLite extended result codes retain the primary code in the low byte.
        # Numeric values also support Python 3.10, which lacks these constants.
        code = getattr(exc, "sqlite_errorcode", None)
        if isinstance(code, int) and (code & 0xff) in {5, 6}:  # BUSY, LOCKED
            return FailureKind.TRANSIENT
        message = str(exc).strip().lower()
        if (message in {"database is locked", "database table is locked",
                        "database schema is locked", "sqlite_busy", "sqlite_locked"}
                or message.startswith(("database table is locked:",
                                       "database schema is locked:"))):
            return FailureKind.TRANSIENT
    return FailureKind.CONFIG_ERROR


def failure_kind(error_info: Optional[dict]) -> Optional[str]:
    """Return a validated class, or unknown for absent/malformed evidence."""
    kind = error_info.get("kind") if isinstance(error_info, dict) else None
    return kind if kind in {member.value for member in FailureKind} else None


_CODEX_QUOTA = re.compile(r"^\s*(?:error:\s*)?you['’]ve hit your usage limit\b", re.I)
_CODEX_CAPACITY = re.compile(r"^\s*(?:error:\s*)?selected model is at capacity\b", re.I)
_GEMINI_INVALID_MODEL = re.compile(r"^\s*invalid model selection\b", re.I)
_AGY_QUOTA = re.compile(r"^\s*individual quota reached\b", re.I)

CONTENT_POLICY_REFUSAL_CODES = frozenset({
    "cyber_policy",
    "content_policy",
    "content_policy_violation",
    "policy_violation",
    "content_filter",
    "content_filtering",
    "prohibited_content",
    "safety",
    "safety_policy",
})

NO_WORK_CONFIG_ERROR_CODES = frozenset({
    "invalid_model",
    "invalid_argument",
    "authentication_required",
    "authentication_error",
    "auth_error",
    "unauthenticated",
    "unauthorized",
    "invalid_api_key",
    "config_error",
})

# Generic terminal/wrapper codes that must not shadow a specific structured
# provider code (e.g. cyber_policy) on the same record or in the same attempt.
_GENERIC_WRAPPER_CODES = frozenset({
    "",
    "unknown",
    "unknown_error",
    "unexpected_error",
    "error",
    "failed",
    "failure",
    "result",
    "turn_failed",
    "turn.failed",
    "internal_error",
    "internal",
    "server_error",
    "api_error",
    "provider_error",
    "agent_failed",
    "http_500",
    "http_502",
    "http_503",
    "http_504",
})

_QUOTA_LIMIT_ALIASES = frozenset({
    "resource_exhausted",
    "quota_exhausted",
    "insufficient_quota",
    "rate_limit_exhausted",
    "codex_quota_exhausted",
    "usage_limit_exhausted",
    "usage_limit_exceeded",
    "ineligible_tier",
})

_CAPACITY_ALIASES = frozenset({
    "codex_capacity",
    "model_capacity_exhausted",
})

_RATE_OR_QUOTA_COMPANION_CODES = (
    _QUOTA_LIMIT_ALIASES | _CAPACITY_ALIASES | frozenset({"rate_limited", "throttled"})
)

_AUTH_ALIASES = frozenset({
    "authentication_required",
    "authentication_error",
    "auth_error",
    "unauthenticated",
    "unauthorized",
    "invalid_api_key",
})

_BAD_REQUEST_CONFIG_CODES = frozenset({
    "invalid_model",
    "invalid_argument",
    "config_error",
})

_TIMEOUT_ALIASES = frozenset({
    "timeout",
    "deadline_exceeded",
})

_CODEX_INFO_CODE_KEYS = (
    "code",
    "type",
    "reason",
    "status",
    "status_code",
    "error_code",
    "http_status",
    "http_status_code",
    "api_error_status",
)

_CODEX_INFO_METADATA_KEYS = frozenset({
    "message",
    "details",
    "retry_after",
    "retry_delay",
    "retryDelay",
    "retry_at",
    "reset_at",
    "request_id",
    "trace_id",
    "retryable",
})


def _is_specific_provider_code(code: Optional[str]) -> bool:
    return isinstance(code, str) and code.strip().lower() not in _GENERIC_WRAPPER_CODES


def _normalize_structured_code(value) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return f"http_{value}"
    if isinstance(value, str):
        s = value.strip().lower()
        if not s:
            return None
        if s.isdigit():
            return f"http_{s}"
        return s
    return None


def _extract_codex_error_info_codes(value) -> list:
    """Collect all structured machine codes from Codex's ``codex_error_info`` field."""
    found: list = []
    if isinstance(value, str):
        if value.strip():
            found.append(value.strip())
        return found
    if isinstance(value, int) and not isinstance(value, bool):
        found.append(value)
        return found
    if isinstance(value, dict):
        matched_known = False
        for key in _CODEX_INFO_CODE_KEYS:
            if key in value:
                matched_known = True
                inner = value.get(key)
                if isinstance(inner, dict):
                    found.extend(_extract_codex_error_info_codes(inner))
                elif isinstance(inner, str) and inner.strip():
                    found.append(inner.strip())
                elif isinstance(inner, int) and not isinstance(inner, bool):
                    found.append(inner)
        if isinstance(value.get("error"), dict):
            matched_known = True
            found.extend(_extract_codex_error_info_codes(value["error"]))
        # Tagged-union variant keys (e.g. {"cyber_policy": {}} or {"cyber_policy": {"type": "timeout"}}).
        for key, inner in value.items():
            if not isinstance(key, str) or not key.strip():
                continue
            if key in _CODEX_INFO_CODE_KEYS or key == "error" or key in _CODEX_INFO_METADATA_KEYS:
                continue
            if isinstance(inner, dict):
                found.append(key.strip())
                found.extend(_extract_codex_error_info_codes(inner))
            elif not matched_known and len(value) == 1:
                found.append(key.strip())
    return found


def _canonical_cause_key(code: str, *, kind: Optional[str] = None, structured_quota: bool = False) -> str:
    """Map equivalent structured code aliases to one canonical cause key."""
    norm = code.strip().lower()
    if norm in CONTENT_POLICY_REFUSAL_CODES:
        return "policy_refusal"
    if norm in _TIMEOUT_ALIASES:
        return "timeout"
    if norm in _CAPACITY_ALIASES:
        return "capacity"
    if norm in _AUTH_ALIASES:
        return "auth_error"
    if norm in _QUOTA_LIMIT_ALIASES and (
        structured_quota
        or kind == FailureKind.PROVIDER_LIMIT.value
        or norm != "resource_exhausted"
    ):
        return "provider_limit"
    return f"code:{norm}"


def _collapse_equivalent_specific_codes(
    specific_codes: list[str], *, structured_quota: bool = False
) -> tuple[list[str], list[str]]:
    """Collapse HTTP companion statuses and equivalent aliases before conflict detection.

    Returns ``(deduped_codes, distinct_cause_keys)``. A genuine disagreement
    between two authoritative causes produces ``len(distinct_cause_keys) > 1``.
    """
    codes: list[str] = []
    for code in specific_codes:
        if code not in codes:
            codes.append(code)
    if structured_quota and "resource_exhausted" not in codes:
        codes.insert(0, "resource_exhausted")

    code_set = set(codes)
    if "http_429" in code_set and (code_set & _RATE_OR_QUOTA_COMPANION_CODES):
        codes = [c for c in codes if c != "http_429"]
        code_set.discard("http_429")
    if (code_set & {"http_401", "http_403"}) and (code_set & _AUTH_ALIASES):
        codes = [c for c in codes if c not in {"http_401", "http_403"}]
        code_set -= {"http_401", "http_403"}
    if "http_400" in code_set and (code_set & _BAD_REQUEST_CONFIG_CODES):
        codes = [c for c in codes if c != "http_400"]
        code_set.discard("http_400")
    if (code_set & {"http_408", "http_504"}) and (code_set & _TIMEOUT_ALIASES):
        codes = [c for c in codes if c not in {"http_408", "http_504"}]
        code_set -= {"http_408", "http_504"}

    causes: list[str] = []
    for code in codes:
        cause = _canonical_cause_key(code, structured_quota=structured_quota)
        if cause not in causes:
            causes.append(cause)
    return codes, causes


def _extract_codex_error_info_code(value) -> Optional[str]:
    """Extract a single unambiguous machine code from Codex's ``codex_error_info`` field."""
    raw_codes = _extract_codex_error_info_codes(value)
    specific: list[str] = []
    generic: list[str] = []
    for raw in raw_codes:
        norm = _normalize_structured_code(raw)
        if not norm:
            continue
        if _is_specific_provider_code(norm):
            if norm not in specific:
                specific.append(norm)
        elif norm != "unknown" and norm not in generic:
            generic.append(norm)
    if specific:
        collapsed, causes = _collapse_equivalent_specific_codes(specific)
        if len(causes) > 1:
            return None
        return collapsed[0]
    return generic[0] if generic else None


def content_policy_refusal_code(error_info: Optional[dict]) -> Optional[str]:
    """Return the normalized content-policy refusal code if ``error_info`` proves one."""
    if not isinstance(error_info, dict):
        return None
    if error_info.get("provider_code_conflict"):
        return None
    kind = error_info.get("kind")
    reason = error_info.get("reason")
    if isinstance(kind, str) and kind.strip().lower() not in {"agent_failed", "provider_error"}:
        return None
    if isinstance(reason, str) and reason.strip().lower() not in {"provider_error", "agent_failed"}:
        return None
    raw_candidates: list = []
    if error_info.get("provider_code") is not None:
        raw_candidates.append(error_info.get("provider_code"))
    if error_info.get("codex_error_info") is not None:
        raw_candidates.extend(_extract_codex_error_info_codes(error_info.get("codex_error_info")))
    specific: list[str] = []
    for raw in raw_candidates:
        norm = _normalize_structured_code(raw)
        if norm and _is_specific_provider_code(norm) and norm not in specific:
            specific.append(norm)
    if not specific:
        return None
    collapsed, causes = _collapse_equivalent_specific_codes(specific)
    if len(causes) != 1 or causes[0] != "policy_refusal":
        return None
    return collapsed[0]


def provider_no_work_failure_code(error_info: Optional[dict]) -> Optional[tuple[str, str]]:
    """Classify a typed provider failure eligible for no-work slot release (#1446/#1324).

    Returns ``(category, code)`` for content-policy refusal, provider config/auth
    error, or provider limit (excluding exhausted transient retries), else ``None``.
    Timeouts, conflicting causes, and unknown provider codes always fail closed.
    """
    if not isinstance(error_info, dict):
        return None
    if error_info.get("provider_code_conflict"):
        return None
    policy_code = content_policy_refusal_code(error_info)
    if policy_code is not None:
        return ("policy_refusal", policy_code)
    kind = str(error_info.get("kind") or "").strip().lower()
    reason = str(error_info.get("reason") or "").strip().lower()
    provider_code = str(error_info.get("provider_code") or "").strip().lower()
    if kind == "timeout" or "timeout" in reason:
        return None
    if (kind == "config_error" or reason == "config_error") and reason != "prompt_too_large_for_argv":
        if provider_code in NO_WORK_CONFIG_ERROR_CODES:
            return ("config_error", provider_code)
        return None
    if (kind == "provider_limit" or reason in {"provider_limit", "quota_exceeded"}) and reason != "transient_max_retries":
        return ("provider_limit", provider_code or reason or "provider_limit")
    return None
_AGY_RESET = re.compile(
    r"\bresets in\s+(?=\d)(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m)?(?:(?P<s>\d+)s)?", re.I)
_CODEX_RESET = re.compile(
    r"try again at\s+(?:(?P<month>[A-Za-z]{3,9})\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?,\s+(?P<year>\d{4})\s+)?"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>AM|PM)\b", re.I)


def _codex_reset_after(message: str, failed_at: float) -> Optional[float]:
    """Seconds until the reset stated in Codex's own error event."""
    match = _CODEX_RESET.search(message)
    if not match:
        return None
    hour, minute = int(match["hour"]), int(match["minute"])
    if not 1 <= hour <= 12 or not 0 <= minute <= 59:
        return None
    hour = hour % 12 + (12 if match["ampm"].lower() == "pm" else 0)
    if match["month"]:
        try:
            month = datetime.datetime.strptime(match["month"][:3].title(), "%b").month
            reset = datetime.datetime(int(match["year"]), month, int(match["day"]),
                                      hour, minute, tzinfo=datetime.timezone.utc)
        except ValueError:
            return None
    else:
        day = datetime.datetime.fromtimestamp(failed_at, datetime.timezone.utc)
        reset = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if reset.timestamp() <= failed_at:
            reset += datetime.timedelta(days=1)
    return reset.timestamp() - failed_at if reset.timestamp() > failed_at else None


def _agy_reset_after(message: str) -> Optional[float]:
    """Seconds from the "Resets in NhNmNs" duration in AGY's own error event."""
    match = _AGY_RESET.search(message)
    if not match or not any(match.group(k) for k in ("h", "m", "s")):
        return None
    return float(int(match["h"] or 0) * 3600 + int(match["m"] or 0) * 60 + int(match["s"] or 0))


def _agy_structured_quota(record: dict) -> bool:
    """Require both the HTTP code and the provider's quota status."""
    error = record.get("error")
    fields = [record, error] if isinstance(error, dict) else [record]
    return (
        any(str(item.get(key, "")).upper() == "RESOURCE_EXHAUSTED"
            for item in fields for key in ("status", "code"))
        and any(item.get(key) in (429, "429")
                for item in fields
                for key in ("code", "error_code", "http_status", "api_error_status", "status_code"))
    )


def _agy_structured_retry_after(record: dict, failed_at: float) -> Optional[float]:
    """Read delay/reset fields and Google RetryInfo, never the error message."""
    error = record.get("error")
    fields = [record, error] if isinstance(error, dict) else [record]
    for item in list(fields):
        details = item.get("details")
        if isinstance(details, list):
            fields.extend(detail for detail in details if isinstance(detail, dict)
                          and detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo")
    for item in fields:
        for key in ("retry_after", "retry_delay", "retryDelay", "retry_at", "reset_at"):
            value = item.get(key)
            if value is None or isinstance(value, bool):
                continue
            try:
                if key in {"retry_at", "reset_at"}:
                    if isinstance(value, str):
                        value = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
                        if value.tzinfo is None:
                            continue
                        value = value.timestamp()
                    delay = max(0, float(value) - failed_at) if math.isfinite(float(value)) else None
                else:
                    if isinstance(value, str) and value.endswith("s"):
                        value = value[:-1]
                    delay = float(value)
                if delay is not None and math.isfinite(delay) and delay >= 0:
                    return delay
            except (TypeError, ValueError, OverflowError):
                continue
    return None


def classify_provider_record(agent: str, record: dict, *,
                             failed_at: Optional[float] = None) -> Optional[dict]:
    """Classify a provider event from fields with defined machine meanings."""
    if not isinstance(record, dict):
        return None
    # AGY stream-json wraps its former terminal JSON record in a result event.
    if is_agy_runner(agent) and "event" in record:
        # Progress fields describe a step, not the outcome of the invocation.
        if record.get("event") != "result":
            return None
        record = record.get("result")
        if not isinstance(record, dict):
            return None
    structured_quota = is_agy_runner(agent) and _agy_structured_quota(record)
    if agent == "claude":
        if record.get("type") not in {"result", "error"} or record.get("is_error") is not True:
            return None
    elif agent == "codex":
        if record.get("type") not in {"error", "turn.failed"}:
            return None
    elif is_agy_runner(agent):
        if (not structured_quota and str(record.get("status") or "").upper() != "ERROR"
                and record.get("type") != "error"):
            return None
    else:
        return None

    error = record.get("error")
    error = error if isinstance(error, dict) else {}
    raw_candidates: list = []
    if agent == "codex":
        raw_candidates.extend(_extract_codex_error_info_codes(record.get("codex_error_info")))
        raw_candidates.extend(_extract_codex_error_info_codes(error.get("codex_error_info")))
    raw_candidates.extend([
        record.get("code"),
        error.get("code"),
        error.get("type"),
        record.get("status_code"),
        error.get("status_code"),
        record.get("error_code"),
        error.get("error_code"),
        record.get("reason"),
        error.get("reason"),
    ])
    if is_agy_runner(agent):
        rec_type = record.get("type")
        if isinstance(rec_type, str) and rec_type.strip().lower() not in {"error", "result"}:
            raw_candidates.append(rec_type)
    for src in (record, error):
        for status_key in ("api_error_status", "http_status"):
            if src.get(status_key) in (429, "429"):
                raw_candidates.append("http_429")
    retry_after = record.get("retry_after")
    if not isinstance(retry_after, (int, float)) or isinstance(retry_after, bool) or retry_after < 0:
        retry_after = None

    specific_codes: list[str] = []
    generic_codes: list[str] = []
    for raw in raw_candidates:
        norm = _normalize_structured_code(raw)
        if not norm:
            continue
        if _is_specific_provider_code(norm):
            if norm not in specific_codes:
                specific_codes.append(norm)
        elif norm != "unknown" and norm not in generic_codes:
            generic_codes.append(norm)

    # Codex emits quota/capacity as provider-owned error events with a message,
    # without a machine code. The anchored phrases are read only from those
    # events; echoed commands, pane captures, and diagnostic log lines remain
    # outside the adapter.
    if agent == "codex":
        message = error.get("message") if record.get("type") == "turn.failed" else record.get("message")
        if isinstance(message, str) and _CODEX_QUOTA.match(message):
            if "codex_quota_exhausted" not in specific_codes:
                specific_codes.append("codex_quota_exhausted")
            if retry_after is None:
                retry_after = _codex_reset_after(
                    message, failed_at if failed_at is not None else time.time())
        elif isinstance(message, str) and _CODEX_CAPACITY.match(message):
            if "codex_capacity" not in specific_codes:
                specific_codes.append("codex_capacity")
    elif is_agy_runner(agent) and not structured_quota and not specific_codes and not generic_codes:
        # AGY reports this configuration failure in its terminal JSON error
        # field without a code. Keep the match anchored to that provider event.
        message = record.get("error")
        if (record.get("status") == "ERROR" and record.get("num_turns") == 0
                and isinstance(message, str) and _GEMINI_INVALID_MODEL.match(message)):
            specific_codes.append("invalid_model")
        elif (record.get("status") == "ERROR" and isinstance(message, str)
                and _AGY_QUOTA.match(message)):
            specific_codes.append("quota_exhausted")
            if retry_after is None:
                retry_after = _agy_reset_after(message)

    collapsed_specific, distinct_causes = _collapse_equivalent_specific_codes(
        specific_codes, structured_quota=structured_quota
    )
    if len(distinct_causes) > 1:
        return {
            "kind": FailureKind.AGENT_FAILED.value,
            "provider_code": "conflict",
            "provider_code_conflict": True,
            "conflicting_codes": sorted(collapsed_specific),
            "retry_after": None,
        }

    if structured_quota:
        failed_at = failed_at if failed_at is not None else time.time()
        retry_after = _agy_structured_retry_after(record, failed_at)
        result = {"kind": FailureKind.PROVIDER_LIMIT.value,
                  "provider_code": "resource_exhausted", "retry_after": retry_after}
        if retry_after is not None:
            result["retry_at"] = failed_at + retry_after
        return result

    if len(collapsed_specific) >= 1:
        code = collapsed_specific[0].upper()
    elif generic_codes:
        code = generic_codes[0].upper()
    else:
        code = ""

    if code in {"MODEL_CAPACITY_EXHAUSTED", "CODEX_CAPACITY"}:
        kind = FailureKind.CAPACITY
        retry_after = retry_after if retry_after is not None else 120
    elif code in {"QUOTA_EXHAUSTED", "INSUFFICIENT_QUOTA", "RATE_LIMIT_EXHAUSTED",
                  "CODEX_QUOTA_EXHAUSTED", "INELIGIBLE_TIER",
                  "USAGE_LIMIT_EXHAUSTED", "USAGE_LIMIT_EXCEEDED"}:
        kind = FailureKind.PROVIDER_LIMIT
    elif code in {"HTTP_429", "RESOURCE_EXHAUSTED", "RATE_LIMITED", "THROTTLED",
                  "UNAVAILABLE", "SERVICE_UNAVAILABLE"}:
        kind = FailureKind.TRANSIENT
    elif code in {"TIMEOUT", "DEADLINE_EXCEEDED"}:
        kind = FailureKind.TIMEOUT
    elif code in {"INVALID_MODEL", "INVALID_ARGUMENT", "AUTHENTICATION_REQUIRED",
                  "AUTHENTICATION_ERROR", "AUTH_ERROR", "UNAUTHENTICATED",
                  "UNAUTHORIZED", "INVALID_API_KEY", "CONFIG_ERROR"}:
        kind = FailureKind.CONFIG_ERROR
    else:
        kind = FailureKind.AGENT_FAILED
    return {"kind": kind.value, "provider_code": code.lower() or "unknown",
            "retry_after": retry_after}


def provider_failure_from_log(log_path: str, *, agent: str,
                              since_offset: int = 0,
                              failed_at: Optional[float] = None) -> Optional[dict]:
    """Read this attempt's provider JSON events; ignore all other log text."""
    try:
        with open(log_path, "rb") as stream:
            stream.seek(max(0, since_offset))
            data = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    priority = {FailureKind.AGENT_FAILED.value: 0,
                FailureKind.TRANSIENT.value: 1,
                FailureKind.TIMEOUT.value: 1,
                FailureKind.CAPACITY.value: 2,
                FailureKind.CONFIG_ERROR.value: 2,
                FailureKind.PROVIDER_LIMIT.value: 3}

    specific_events: list[dict] = []
    generic_events: list[dict] = []

    for line in data.splitlines():
        agy_envelope = is_agy_runner(agent) and line.startswith("AGY_ERROR: ")
        if agy_envelope:
            line = line.removeprefix("AGY_ERROR: ")
        try:
            record = json.loads(line)
        except (TypeError, ValueError):
            continue
        if agy_envelope and (not isinstance(record, dict) or not _agy_structured_quota(record)):
            continue
        # #1378: agy runs in stream-json mode, so its only provider-owned
        # outcome lines are the terminal ``event: result`` record and the
        # ``AGY_ERROR:`` envelope. Any other JSON line is echoed tool output.
        if (is_agy_runner(agent) and not agy_envelope
                and not (isinstance(record, dict) and record.get("event") == "result")):
            continue
        classified = classify_provider_record(agent, record, failed_at=failed_at)
        if not classified:
            continue
        if classified.get("provider_code_conflict") or _is_specific_provider_code(classified.get("provider_code")):
            specific_events.append(classified)
        else:
            generic_events.append(classified)

    if specific_events:
        distinct_codes: set[str] = set()
        distinct_causes: set[tuple[str, str]] = set()
        has_conflict = False
        for item in specific_events:
            if item.get("provider_code_conflict"):
                has_conflict = True
                distinct_codes.update(item.get("conflicting_codes") or ())
            else:
                code_norm = str(item["provider_code"]).lower()
                distinct_codes.add(code_norm)
                distinct_causes.add((
                    item["kind"],
                    _canonical_cause_key(code_norm, kind=item["kind"]),
                ))
        if has_conflict or len(distinct_causes) > 1:
            return {
                "kind": FailureKind.AGENT_FAILED.value,
                "provider_code": "conflict",
                "provider_code_conflict": True,
                "conflicting_codes": sorted(distinct_codes),
                "retry_after": None,
            }
        # All specific events agree on the same canonical cause; keep the
        # highest-priority / richest representation regardless of trailing generic wrappers.
        best = specific_events[0]
        for item in specific_events[1:]:
            best_rank = (priority[best["kind"]], 1 if best.get("retry_after") is not None else 0)
            item_rank = (priority[item["kind"]], 1 if item.get("retry_after") is not None else 0)
            if item_rank >= best_rank:
                best = item
        return best

    if generic_events:
        best = generic_events[0]
        for item in generic_events[1:]:
            best_rank = (priority[best["kind"]], 0 if best.get("provider_code") in (None, "", "unknown") else 1)
            item_rank = (priority[item["kind"]], 0 if item.get("provider_code") in (None, "", "unknown") else 1)
            if item_rank >= best_rank:
                best = item
        return best

    return None


def _extract_terminal_num_turns(record: dict) -> tuple[bool, Optional[int]]:
    """Extract strict non-negative integer ``num_turns`` from a terminal record.

    Returns ``(present_and_valid, value)``. Missing, bool, string, negative,
    or disagreeing nested ``error.num_turns`` all fail closed as ``(False, None)``.
    """
    candidates: list[int] = []
    saw_field = False
    if "num_turns" in record:
        saw_field = True
        value = record.get("num_turns")
        if type(value) is not int or value < 0:
            return False, None
        candidates.append(value)
    err = record.get("error")
    if isinstance(err, dict) and "num_turns" in err:
        saw_field = True
        value = err.get("num_turns")
        if type(value) is not int or value < 0:
            return False, None
        candidates.append(value)
    if not saw_field or len(set(candidates)) != 1:
        return False, None
    return True, candidates[0]


def provider_num_turns_from_log(log_path: str, *, agent: str,
                                since_offset: int = 0) -> Optional[int]:
    """Read unanimous ``num_turns`` from this attempt's terminal provider JSON records.

    Fails closed (returns ``None``) when no terminal record is present, when any
    terminal record omits or has a malformed/bool ``num_turns``, when multiple
    terminal records disagree (e.g. 2 then 0), or when Codex records completed
    turn/item activity alongside zero turns.
    """
    try:
        with open(log_path, "rb") as stream:
            stream.seek(max(0, since_offset))
            data = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    observed: list[int] = []
    codex_completed_activity = False
    for line in data.splitlines():
        agy_envelope = is_agy_runner(agent) and line.startswith("AGY_ERROR: ")
        if agy_envelope:
            line = line.removeprefix("AGY_ERROR: ")
        try:
            record = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        if is_agy_runner(agent):
            if agy_envelope:
                if not _agy_structured_quota(record):
                    continue
                ok, value = _extract_terminal_num_turns(record)
                if not ok:
                    return None
                observed.append(value)
                continue
            if record.get("event") != "result":
                continue
            inner = record.get("result")
            if not isinstance(inner, dict):
                return None
            ok, value = _extract_terminal_num_turns(inner)
            if not ok:
                return None
            observed.append(value)
        elif agent == "claude":
            rec_type = record.get("type")
            if rec_type != "result" and not (rec_type == "error" and record.get("is_error") is True):
                continue
            ok, value = _extract_terminal_num_turns(record)
            if not ok:
                return None
            observed.append(value)
        elif agent == "codex":
            rec_type = record.get("type")
            if rec_type in {"turn.completed", "item.completed"}:
                codex_completed_activity = True
            elif rec_type in {"turn.failed", "error", "result"}:
                ok, value = _extract_terminal_num_turns(record)
                if not ok:
                    return None
                observed.append(value)
        else:
            continue
    if not observed:
        return None
    if len(set(observed)) != 1:
        return None
    if codex_completed_activity and observed[0] == 0:
        return None
    return observed[0]
