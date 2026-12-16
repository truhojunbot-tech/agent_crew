"""Quota pool admission signal for Claude implement/fix rounds (#1033).

Quota owns the pace signal file (``DEFAULT_POOL_SIGNAL_PATH``); enforcing it
is the crew runtime's job. Before this, the pipeline auto-spawned review→fix rounds on
``claude_p`` during a non-Athena Claude hold and coordinators could only cancel
after Claude was already spent (8105 ``fix-review-impl-924d-r0-r1``, 11-17).

Semantics (Quota bb 20261118t093416z, mirroring ``pace_alert.admissions_cycle_state``):

- ``balance.action`` ``hold_admissions`` → hold, ``reopen_admissions`` → open;
  the action wins over the rule.
- Otherwise ``balance.numbers.admissions_rule`` ``hold`` | ``open``. A null
  rule means *no change*: the last valid state persisted for this project
  stays in force.
- Anything else is UNKNOWN, and UNKNOWN is not OPEN: a missing, malformed or
  stale (``generated_at`` older than ``FRESHNESS_SECONDS``) file, or a null
  rule with no persisted state (cold start). The gate parks on UNKNOWN.

Every gate decision re-reads the file; nothing is cached, so a stale ``open``
can never authorise a dispatch. Per-pool ``admissions_effective``: see ``POOLS``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from typing import Optional

from agent_crew.role_mapping import provider_family

POOL_SIGNAL_ENV = "AGENT_CREW_POOL_SIGNAL_PATH"
DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"
#: Parked rows wait in this status: not needs_human, not failed.
WAITING_POOL_STATUS = "waiting_pool"
#: Quota writes the file every 15 min; older than this is UNKNOWN.
FRESHNESS_SECONDS = 60 * 60.0
#: Same-host writer: a ``generated_at`` further ahead than this is malformed.
FUTURE_SKEW_SECONDS = 5 * 60.0
#: Typed reason for a park on an UNKNOWN signal.
UNKNOWN_REASON = "POOL_SIGNAL_UNKNOWN"
#: Last valid state, per project, under the crew state dir.
STATE_FILENAME = "pool_signal_state.json"
HOLD, OPEN, UNKNOWN = "hold", "open", "unknown"
#: Projects the Claude hold does not apply to.
EXEMPT_PROJECTS = frozenset({"athena"})
#: Task types that are Claude implement/fix rounds when bound to Claude.
GATED_TASK_TYPES = frozenset({"implement", "fix"})
#: Provider pools Quota publishes in ``balance.numbers.admissions_effective``
#: (agent_crew#1033 c7034905225). When present it is the per-pool verdict and
#: wins over ``balance.action`` / ``admissions_rule``: exactly ``open`` or
#: ``hold`` is valid, anything else (unknown string, null, wrong type, missing
#: pool key, a non-object map) is HOLD, never open. Without it the legacy
#: single rule applies to the Claude pool only; on a fresh, valid legacy file
#: the Codex pool dispatches as before. A missing, malformed, stale or
#: future-dated file is UNKNOWN for every pool, Codex included.
CLAUDE_POOL, CODEX_POOL = "claude", "codex"
POOLS = (CLAUDE_POOL, CODEX_POOL)
#: Typed reason for a park on a present but invalid ``admissions_effective``.
INVALID_EFFECTIVE_REASON = "POOL_EFFECTIVE_INVALID"
#: #1037: per-project, per-reviewer-provider cap on open (pending or
#: in_progress) reviews. Unset = no cap (behaviour before #1037). An
#: auto-enqueued review over the cap parks as ``waiting_pool`` under this
#: reason code and resumes FIFO, exactly once, when a review of the same
#: provider reaches a terminal state.
REVIEW_OPEN_CAP_ENV = "AGENT_CREW_REVIEW_OPEN_CAP"
REVIEW_OPEN_CAP_REASON = "REVIEW_OPEN_CAP"
REVIEW_OPEN_CAP_RULE = "review_open_cap"

logger = logging.getLogger(__name__)

_state_lock = threading.Lock()


def review_open_cap() -> Optional[int]:
    """``AGENT_CREW_REVIEW_OPEN_CAP`` read at call time (#1037), parsed like
    ``claude_cloud.cloud_max_concurrency``: unset or empty is no cap, and a
    malformed or non-positive value logs and falls back to the default (no
    cap) rather than taking the dispatcher down."""
    raw = (os.getenv(REVIEW_OPEN_CAP_ENV) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("pool_signal: invalid %s=%r, using default (no cap)",
                       REVIEW_OPEN_CAP_ENV, raw)
        return None
    if value <= 0:
        logger.warning("pool_signal: %s=%d must be positive, using default (no cap)",
                       REVIEW_OPEN_CAP_ENV, value)
        return None
    return value


def pool_signal_path() -> str:
    return os.path.expanduser(os.getenv(POOL_SIGNAL_ENV) or DEFAULT_POOL_SIGNAL_PATH)


def _unknown(detail: str, path: str) -> dict:
    return {"rule": UNKNOWN, "reason": f"{UNKNOWN_REASON}: {detail}"[:300],
            "path": path, "generated_at": None}


def _parse_ts(value: object) -> Optional[float]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def _norm(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


def _ungated(pool: str, detail: str, path: str, generated_at: object) -> dict:
    """The Codex pool without per-pool data: not gated, as before #1033's
    consumer round. Not persisted as a last valid state."""
    return {"rule": OPEN, "reason": f"{pool} pool not gated: {detail}"[:300], "path": path,
            "generated_at": generated_at, "pool": pool, "ungated": True}


def _read_effective(numbers: dict, pool: str, path: str, generated_at: object) -> dict:
    """``admissions_effective[pool]``: exactly open or hold, else HOLD."""
    effective = numbers["admissions_effective"]

    def per_pool(key: str) -> str:
        value = numbers.get(key)
        return str(value.get(pool) or "") if isinstance(value, dict) else ""

    if not isinstance(effective, dict):
        detail = f"admissions_effective={effective!r} is not an object"
    elif pool not in effective:
        detail = f"admissions_effective has no {pool!r} key"
    elif effective[pool] not in (HOLD, OPEN):
        detail = f"admissions_effective[{pool!r}]={effective[pool]!r} is not open|hold"
    else:
        rule = effective[pool]
        source = per_pool("admissions_effective_source")
        reason = (f"admissions_effective[{pool}]={rule}"
                  + (f" source={source}" if source else "")
                  + f": {per_pool('admissions_effective_reason')}")
        return {"rule": rule, "reason": reason[:300], "path": path,
                "generated_at": generated_at, "pool": pool}
    return {"rule": HOLD, "reason": f"{INVALID_EFFECTIVE_REASON}: {detail}; parked as hold"[:300],
            "path": path, "generated_at": generated_at, "pool": pool, "invalid": True}


def _read_file(path: str, now: float, pool: str = CLAUDE_POOL) -> dict:
    """One read of the file for ``pool``. ``rule`` is hold | open | unknown,
    or ``None`` for a fresh, valid legacy file whose rule is null (no change)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        balance = data["balance"]
        numbers = balance["numbers"]
        generated_raw = data["generated_at"]
        if not isinstance(numbers, dict):
            raise TypeError("balance.numbers is not an object")
    except FileNotFoundError:
        return _unknown("signal file missing", path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _unknown(f"malformed: {type(exc).__name__}: {exc}", path)
    generated = _parse_ts(generated_raw)
    if generated is None:
        return _unknown(f"malformed: generated_at={generated_raw!r}", path)
    age = now - generated
    if age > FRESHNESS_SECONDS:
        return _unknown(f"stale: generated_at {generated_raw} is {int(age // 60)} min old", path)
    if age < -FUTURE_SKEW_SECONDS:
        return _unknown(f"malformed: generated_at {generated_raw} is in the future", path)
    if "admissions_effective" in numbers:
        return _read_effective(numbers, pool, path, generated_raw)
    if pool != CLAUDE_POOL:
        return _ungated(pool, "no admissions_effective in the signal", path, generated_raw)
    action = _norm(balance.get("action"))
    rule = _norm(numbers.get("admissions_rule"))
    reason = numbers.get("admissions_rule_reason") or ""
    if action == "hold_admissions":
        rule, reason = HOLD, balance.get("reason") or reason
    elif action == "reopen_admissions":
        rule, reason = OPEN, balance.get("reason") or reason
    elif rule is not None and rule not in (HOLD, OPEN):
        return _unknown(f"malformed: admissions_rule={rule!r}", path)
    return {"rule": rule, "reason": str(reason)[:300], "path": path,
            "generated_at": generated_raw}


def _state_file(state_dir: Optional[str]) -> Optional[str]:
    return os.path.join(state_dir, STATE_FILENAME) if state_dir else None


def _record(data: object) -> Optional[dict]:
    return data if isinstance(data, dict) and data.get("rule") in (HOLD, OPEN) else None


def _load_pools(state_dir: Optional[str]) -> dict:
    """``{pool: record}``. The pre-per-pool single-rule shape applies to
    every pool."""
    path = _state_file(state_dir)
    if path is None:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("pools"), dict):
        return {p: r for p in POOLS if (r := _record(data["pools"].get(p))) is not None}
    legacy = _record(data)
    return {p: legacy for p in POOLS} if legacy is not None else {}


def load_last_valid(state_dir: Optional[str], pool: str = CLAUDE_POOL) -> Optional[dict]:
    return _load_pools(state_dir).get(pool)


def _save_last_valid(state_dir: Optional[str], signal: dict,
                     pool: str = CLAUDE_POOL) -> None:
    path = _state_file(state_dir)
    if path is None or state_dir is None:
        return
    record = {"rule": signal["rule"], "reason": signal["reason"],
              "generated_at": signal["generated_at"]}
    pools = _load_pools(state_dir)
    if pools.get(pool) == record:
        return
    pools[pool] = record
    os.makedirs(state_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=state_dir, prefix=".pool_signal_state.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"pools": pools}, fh)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_pool_signal(*, state_dir: Optional[str] = None,
                     now: Optional[float] = None, pool: str = CLAUDE_POOL) -> dict:
    """Return ``{"rule": "hold"|"open"|"unknown", "reason", "path", "generated_at"}``
    for ``pool``.

    Re-reads the file on every call. A fresh hold/open is persisted as the
    pool's last valid state in ``state_dir``; a fresh null legacy rule falls
    back to it.
    """
    path = pool_signal_path()
    now = time.time() if now is None else now
    # UNKNOWN stays UNKNOWN for every pool: only a fresh, valid legacy file
    # without ``admissions_effective`` leaves Codex ungated (review-impl-1033d-r0).
    signal = _read_file(path, now, pool)
    with _state_lock:
        if signal["rule"] in (HOLD, OPEN):
            if not (signal.get("invalid") or signal.get("ungated")):
                _save_last_valid(state_dir, signal, pool)
            return signal
        if signal["rule"] is None:
            last = load_last_valid(state_dir, pool)
            if last is None:
                return _unknown("admissions_rule null with no last valid state (cold start)",
                                path)
            return {"rule": last["rule"],
                    "reason": f"admissions_rule null: last valid {last['rule']} "
                              f"({last.get('reason') or ''})"[:300],
                    "path": path, "generated_at": signal["generated_at"]}
    return signal


def is_exempt_project(*projects: object) -> bool:
    return any(isinstance(p, str) and p.strip().lower() in EXEMPT_PROJECTS
               for p in projects)


def is_claude_round(task_type: object, agent: object) -> bool:
    """A Claude implement/fix round: ``claude`` (claude_p) or ``claude_cloud``.
    Reviews, script tests, ChatGPT and Codex are never gated."""
    return task_type in GATED_TASK_TYPES and provider_family(agent) == "claude"


def round_pool(task_type: object, agent: object) -> Optional[str]:
    """The provider pool an implement/fix round spends: ``claude`` for
    claude_p / claude_cloud, ``codex`` for Codex, else ``None`` (not gated:
    reviews, script tests, ChatGPT, gemini)."""
    if task_type not in GATED_TASK_TYPES:
        return None
    family = provider_family(agent)
    return family if family in POOLS else None


# ── #1047: Quota per-task pool grants ─────────────────────────────────────
#
# Under a hold Quota can let one named task (and optionally its auto fix
# rounds) run anyway. Quota owns and atomically writes the grants file; the
# crew only reads it. Fail closed: anything but a valid, matching, unexpired,
# under-cap entry leaves the hold in force.

POOL_GRANTS_ENV = "AGENT_CREW_POOL_GRANTS_PATH"
DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"
POOL_GRANTS_SCHEMA = 1
#: One exec event per gated dispatch a grant lets through: audit trail and cap counter.
GRANT_USED_EVENT = "pool_grant_used"


def pool_grants_path() -> str:
    return os.path.expanduser(os.getenv(POOL_GRANTS_ENV) or DEFAULT_POOL_GRANTS_PATH)


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_grant(entry: object) -> Optional[dict]:
    if not isinstance(entry, dict):
        return None
    for key in ("grant_id", "authority_ref", "project", "task_id"):
        if not _nonempty_str(entry.get(key)):
            return None
    if entry.get("pool") not in POOLS:
        return None
    expires = entry.get("expires_at")
    if (isinstance(expires, bool) or not isinstance(expires, (int, float))
            or not math.isfinite(expires)):
        return None
    cap = entry.get("max_dispatches")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        return None
    if not isinstance(entry.get("include_lineage"), bool):
        return None
    return {"grant_id": entry["grant_id"].strip(),
            "authority_ref": entry["authority_ref"].strip(),
            "project": entry["project"].strip().lower(), "task_id": entry["task_id"].strip(),
            "pool": entry["pool"], "expires_at": float(expires), "max_dispatches": cap,
            "include_lineage": entry["include_lineage"]}


def load_pool_grants(path: Optional[str] = None) -> list:
    """Valid grant entries only. A missing, unreadable, corrupt or
    unknown-schema file is no grants; a malformed entry is skipped."""
    path = pool_grants_path() if path is None else path
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    if (not isinstance(data, dict) or isinstance(data.get("schema"), bool)
            or data.get("schema") != POOL_GRANTS_SCHEMA
            or not isinstance(data.get("grants"), list)):
        return []
    return [g for g in map(_valid_grant, data["grants"]) if g is not None]


def grant_may_apply(signal: dict) -> bool:
    """A grant is an exception to a verified explicit HOLD only (review-impl-1047-r0).
    UNKNOWN (missing, stale, malformed, future-dated file) and the HOLD
    synthesized from an invalid ``admissions_effective`` are not Quota
    verdicts, so no grant lifts them."""
    return signal.get("rule") == HOLD and not signal.get("invalid")


def match_pool_grant(grants: list, *, project: object, pool: str, task_id: str,
                     lineage_root: Optional[str], uses, now: Optional[float] = None
                     ) -> Optional[dict]:
    """The first grant that lets this round through, else ``None``.

    ``project`` must be the trusted server identity, never ``task.project``.
    ``uses(grant_id)`` returns the ``pool_grant_used`` count so far.
    """
    if not _nonempty_str(project):
        return None
    project = str(project).strip().lower()
    now = time.time() if now is None else now
    for grant in grants:
        if grant["project"] != project or grant["pool"] != pool:
            continue
        if not (grant["task_id"] == task_id
                or (grant["include_lineage"] and lineage_root
                    and grant["task_id"] == lineage_root)):
            continue
        if grant["expires_at"] <= now:
            continue
        if uses(grant["grant_id"]) >= grant["max_dispatches"]:
            continue
        return grant
    return None


# ── #1268: Fail-closed Gemini pool gate for advisory review/test passes ─────
#
# Reads ``pools.gemini.remaining_fraction`` and ``generated_at`` from
# ``pool_signal_path()`` (default ``~/alfred/quota/pace_signal.json``) on every
# enqueue decision. Any missing, corrupt, non-numeric, stale (> 15 min), or
# low (< 0.15) reading fails closed (skip — do not queue).

GEMINI_ADDED_PASSES_ENV = "AGENT_CREW_GEMINI_ADDED_PASSES"
GEMINI_ADDED_PASSES_STATE_KEY = "gemini_added_passes"
GEMINI_4_TEST_MODEL_ENV = "AGENT_CREW_GEMINI_4_TEST_MODEL"
GEMINI_4_TEST_MODEL_STATE_KEY = "gemini_4_test_model"
GEMINI_POOL_MIN_REMAINING_FRACTION = 0.15
GEMINI_SIGNAL_FRESHNESS_SECONDS = 15 * 60.0
GEMINI_SKIP_POOL_LOW = "pool_low"
GEMINI_SKIP_SIGNAL_MISSING = "signal_missing"
GEMINI_SKIP_SIGNAL_STALE = "signal_stale"

_TRUTHY_FLAG_VALUES = frozenset({"1", "true", "yes", "on"})
_GEMINI_4_MODEL_RE = re.compile(r"^gemini[\s_-]*4(?:$|[^0-9])", re.IGNORECASE)


def resolve_state_path(*, state_path: Optional[str] = None,
                       db_path: Optional[str] = None) -> Optional[str]:
    """Resolve the per-project ``state.json`` path from explicit path, DB path, or env."""
    if state_path and str(state_path).strip():
        return os.path.expanduser(str(state_path).strip())
    if db_path and str(db_path).strip() and str(db_path).strip() != ":memory:":
        abs_db = os.path.abspath(os.path.expanduser(str(db_path).strip()))
        parent = abs_db if os.path.isdir(abs_db) else os.path.dirname(abs_db)
        return os.path.join(parent, "state.json")
    env_state = (os.getenv("AGENT_CREW_STATE") or "").strip()
    if env_state:
        return os.path.expanduser(env_state)
    return None


def _parse_strict_bool_flag(value: object) -> bool:
    """Fail-closed boolean flag parser: only explicit truthy values enable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_FLAG_VALUES
    return False


def _read_state_json(path: Optional[str]) -> tuple[Optional[dict], bool]:
    """Read ``state.json`` live from disk.

    Returns ``(dict_or_none, unreadable)``. A missing file returns ``(None, False)``;
    a present but corrupt/unreadable file returns ``(None, True)`` so callers fail closed.
    """
    if not path:
        return None, False
    if not os.path.exists(path):
        return None, False
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("pool_signal: unreadable state file %s: %s", path, exc)
        return None, True
    if not isinstance(data, dict):
        logger.warning("pool_signal: non-object state file %s", path)
        return None, True
    return data, False


def gemini_added_passes_enabled(*, state_path: Optional[str] = None,
                                db_path: Optional[str] = None) -> bool:
    """Live feature gate for #1268 added Gemini review/test passes.

    Default OFF until served canary approval (fail closed on unset, empty,
    invalid, or unreadable config).

    Live configuration source: ``state.json`` key ``gemini_added_passes`` is
    re-read from disk on every call and takes precedence over the process
    environment, so both rollout and rollback take effect in one running server
    without a restart. When ``state.json`` does not set that key, falls back to
    ``AGENT_CREW_GEMINI_ADDED_PASSES`` (strict truthy values ``1/true/yes/on``).
    """
    resolved = resolve_state_path(state_path=state_path, db_path=db_path)
    state, unreadable = _read_state_json(resolved)
    if unreadable:
        return False
    if state is not None and GEMINI_ADDED_PASSES_STATE_KEY in state:
        return _parse_strict_bool_flag(state[GEMINI_ADDED_PASSES_STATE_KEY])
    return _parse_strict_bool_flag(os.getenv(GEMINI_ADDED_PASSES_ENV))


def is_eligible_gemini_4_model(model: object) -> bool:
    """True iff ``model`` names an eligible Gemini 4 model (never Gemini 3.x)."""
    if not isinstance(model, str):
        return False
    text = model.strip()
    return bool(text and _GEMINI_4_MODEL_RE.match(text))


def resolve_gemini_4_test_model(*, state_path: Optional[str] = None,
                                db_path: Optional[str] = None) -> Optional[str]:
    """Resolve an eligible Gemini 4 model for the added Gemini 4 test pass (#1268).

    Precedence:
    1. Live ``state.json`` key ``gemini_4_test_model`` (fail closed if present & ineligible).
    2. ``AGENT_CREW_GEMINI_4_TEST_MODEL`` (fail closed if set & ineligible).
    3. ``AGENT_CREW_GEMINI_MODEL`` if it names an eligible Gemini 4 model.
    4. Otherwise ``None`` (never falls back to the Gemini 3.8 Flash default).
    """
    resolved = resolve_state_path(state_path=state_path, db_path=db_path)
    state, unreadable = _read_state_json(resolved)
    if unreadable:
        return None
    if state is not None and GEMINI_4_TEST_MODEL_STATE_KEY in state:
        candidate = state[GEMINI_4_TEST_MODEL_STATE_KEY]
        return candidate.strip() if is_eligible_gemini_4_model(candidate) else None
    env_dedicated = (os.getenv(GEMINI_4_TEST_MODEL_ENV) or "").strip()
    if env_dedicated:
        return env_dedicated if is_eligible_gemini_4_model(env_dedicated) else None
    env_general = (os.getenv("AGENT_CREW_GEMINI_MODEL") or "").strip()
    if env_general and is_eligible_gemini_4_model(env_general):
        return env_general
    return None


def _extract_gemini_remaining_fraction(data: object) -> Optional[float]:
    """Return finite float ``pools.gemini.remaining_fraction``, else ``None``."""
    if not isinstance(data, dict):
        return None
    pools = data.get("pools")
    if not isinstance(pools, dict):
        return None
    gemini = pools.get("gemini")
    if not isinstance(gemini, dict):
        return None
    value = gemini.get("remaining_fraction")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return val


def read_gemini_pool_gate(*, path: Optional[str] = None,
                          now: Optional[float] = None) -> dict:
    """Fail-closed gate for added Gemini review/test passes (#1268).

    Returns ``{"allowed": bool, "reason": Optional[str], "value": Optional[float],
    "age_s": Optional[float], "path": str, "generated_at": Optional[str]}``.
    """
    signal_path = pool_signal_path() if path is None else os.path.expanduser(path)
    now = time.time() if now is None else float(now)

    def _deny(reason: str, *, value: Optional[float] = None,
              age_s: Optional[float] = None, generated_at: Optional[str] = None) -> dict:
        return {
            "allowed": False,
            "reason": reason,
            "value": value,
            "age_s": age_s,
            "path": signal_path,
            "generated_at": generated_at,
        }

    try:
        with open(signal_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return _deny(GEMINI_SKIP_SIGNAL_MISSING)
    if not isinstance(data, dict):
        return _deny(GEMINI_SKIP_SIGNAL_MISSING)

    value = _extract_gemini_remaining_fraction(data)
    generated_raw = data.get("generated_at")
    generated = _parse_ts(generated_raw)
    if generated is None:
        return _deny(GEMINI_SKIP_SIGNAL_MISSING, value=value)

    age_s = now - generated
    if age_s > GEMINI_SIGNAL_FRESHNESS_SECONDS or age_s < -FUTURE_SKEW_SECONDS:
        return _deny(GEMINI_SKIP_SIGNAL_STALE, value=value,
                     age_s=round(age_s, 1), generated_at=str(generated_raw))

    if value is None:
        return _deny(GEMINI_SKIP_SIGNAL_MISSING, value=None,
                     age_s=round(age_s, 1), generated_at=str(generated_raw))

    if value < GEMINI_POOL_MIN_REMAINING_FRACTION:
        return _deny(GEMINI_SKIP_POOL_LOW, value=value,
                     age_s=round(age_s, 1), generated_at=str(generated_raw))

    return {
        "allowed": True,
        "reason": None,
        "value": value,
        "age_s": round(age_s, 1),
        "path": signal_path,
        "generated_at": str(generated_raw),
    }


def log_gemini_added_pass_skip(decision: dict, *, pass_kind: str = "",
                               task_id: str = "") -> str:
    """Emit the structured skip log required by #1268 Invariant 2."""
    reason = str(decision.get("reason") or GEMINI_SKIP_SIGNAL_MISSING)
    value = decision.get("value")
    age_s = decision.get("age_s")
    val_str = "none" if value is None else f"{float(value):.4g}"
    age_str = "none" if age_s is None else f"{float(age_s):.1f}"
    parts = [f"gemini_added_pass_skipped reason={reason} value={val_str} age_s={age_str}"]
    if pass_kind:
        parts.append(f"pass_kind={pass_kind}")
    if task_id:
        parts.append(f"task={task_id}")
    msg = " ".join(parts)
    logger.info(msg)
    return msg
