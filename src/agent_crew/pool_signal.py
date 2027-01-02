"""Quota pool admission signal for implement/fix rounds (#1033).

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

from agent_crew import limits
from agent_crew.lineage_human_gate import model_escalation_refusal, task_failure_rca
from agent_crew.role_mapping import is_agy_claude, is_gemini_family, provider_family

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
# #1171, #1584: Gemini window gate; reserve comes from project limits.json.
# Separate from admissions_effective, persisted verdicts and pool grants.
GEMINI_POOL = "gemini"
GEMINI_FETCH_MAX_AGE = 30 * 60
DEFAULT_GEMINI_MODEL = "Gemini 3.8 Flash (Medium)"
GEMINI_MODEL_UNSET = object()
# Match quota-ops pace_alert.agy_signal's routable model IDs.
_GEMINI_4_ID = re.compile(r"^gemini-4-(argon|carbon|neon|hydrogen)(?:-|$)", re.I)
GEMINI_HOLD = "gemini_window_share_hold"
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
                "generated_at": generated_at, "pool": pool, "effective": True}
    return {"rule": HOLD, "reason": f"{INVALID_EFFECTIVE_REASON}: {detail}; parked as hold"[:300],
            "path": path, "generated_at": generated_at, "pool": pool, "invalid": True}


def gemini_model_pin() -> str:
    """The same pin for catalogue selection and agy --model."""
    return os.getenv("AGENT_CREW_GEMINI_MODEL", "").strip()


def resolve_gemini_task_model(
    context: object = None,
    *,
    agent: object = GEMINI_POOL,
) -> Optional[str]:
    """Resolve the authorized Gemini model target for a task (#1171 × #1216).

    Precedence matches dispatch in ``server.py``:
      1. Authorized ``context.model_escalation`` for the Gemini family (#1216)
      2. Crew-wide pin ``AGENT_CREW_GEMINI_MODEL``
      3. Headless default ``DEFAULT_GEMINI_MODEL``

    Returns ``None`` (fail closed) on malformed context, non-Gemini agent,
    or invalid/unauthorized/ambiguous ``model_escalation``.
    """
    if not is_gemini_family(agent):
        return None
    if context is not None:
        if not isinstance(context, dict):
            return None
        if "model_escalation" in context:
            if model_escalation_refusal(context, task_failure_rca(context)) is not None:
                return None
            escalation = context["model_escalation"]
            gemini_models = {
                model.strip()
                for key, model in escalation.items()
                if is_gemini_family(key) and isinstance(model, str) and model.strip()
            }
            if len(gemini_models) > 1:
                return None
            if len(gemini_models) == 1:
                return next(iter(gemini_models))
    return gemini_model_pin() or DEFAULT_GEMINI_MODEL


def _matches_gemini_model(bucket: dict, model: str) -> bool:
    if bucket["family"] != GEMINI_POOL:
        return False
    ids = bucket["model_ids"]
    names = bucket["display_names"]
    if not all(isinstance(items, list) and items and all(isinstance(i, str) and i for i in items)
               for items in (ids, names)):
        raise TypeError("invalid Gemini model list")
    if model in ids:
        return bool(_GEMINI_4_ID.match(model))
    if model not in names:
        return False
    # Quota appends names in ID order but de-duplicates them. After a
    # collapse only a uniformly routable bucket proves the display pin.
    if len(names) == len(ids):
        return bool(_GEMINI_4_ID.match(ids[names.index(model)]))
    return len(names) < len(ids) and all(_GEMINI_4_ID.match(i) for i in ids)


def _gemini_window(data: dict, now: float, path: str,
                   model: Optional[str] = None, state_dir: Optional[str] = None) -> dict:
    generated = _parse_ts(data["generated_at"])
    if generated is None or not -FUTURE_SKEW_SECONDS <= now - generated <= FRESHNESS_SECONDS:
        return _unknown("stale or invalid Gemini signal timestamp", path)
    pools = data["pools"]
    # Quota resolves account Retry-After and resetless 429 conflicts. Only
    # its subsequent AVAILABLE verdict can clear them. Its fraction may
    # describe another model, so never use it for the share threshold.
    effective = pools[GEMINI_POOL]
    if effective["state"] != "AVAILABLE":
        return _unknown(f"Gemini account {effective['state']} reset_at={effective.get('reset_at')}", path)
    account_reset = _parse_ts(effective["reset_at"])
    account_fraction = effective["remaining_fraction"]
    if (account_reset is None or account_reset <= now
            or type(account_fraction) not in (int, float) or not 0 < account_fraction <= 1):
        return _unknown("invalid effective Gemini observation", path)
    group = pools["agy_buckets"]
    if group["state"] != "OK" or not isinstance(group["buckets"], list):
        return _unknown("agy_buckets unavailable", path)
    # Fail closed on absent/ambiguous targets and on the unpinned headless
    # default (3.8 Flash), which is outside Quota's Gemini 4 scope.
    if not isinstance(model, str) or not model.strip():
        return _unknown("no routable Gemini 4 model target", path)
    model = model.strip()
    if model == DEFAULT_GEMINI_MODEL:
        return _unknown("no routable Gemini 4 pin", path)
    matches = [b for b in group["buckets"] if _matches_gemini_model(b, model)]
    if not matches:
        # Quota 144224z: agy meters all Gemini as one quota, and Neon is not
        # reported by name. Fall back only when exactly one gemini-family
        # bucket exists; zero or 2+ buckets stay fail-closed.
        gemini_buckets = [b for b in group["buckets"] if b["family"] == GEMINI_POOL]
        if len(gemini_buckets) == 1:
            matches = gemini_buckets
    if len(matches) != 1:
        return _unknown(f"expected one Gemini bucket for {model}", path)
    bucket = matches[0]
    fetched = _parse_ts(bucket["fetched_at"])
    if (fetched is None or fetched != _parse_ts(group["fetched_at"])
            or not -FUTURE_SKEW_SECONDS <= now - fetched <= GEMINI_FETCH_MAX_AGE
            or fetched > generated + FUTURE_SKEW_SECONDS):
        return _unknown("stale or inconsistent Gemini observation", path)
    reset = _parse_ts(bucket["reset_at"])
    if bucket["state"] != "AVAILABLE" or reset is None or reset <= max(now, fetched):
        return _unknown("Gemini window unavailable or elapsed", path)
    fraction = bucket["remaining_fraction"]
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        return _unknown("invalid Gemini remaining_fraction", path)
    # The producer's effective AVAILABLE observation comes from a routable
    # catalogue row, possibly a different window from the dispatch pin.
    if not any(row["family"] == GEMINI_POOL and row["state"] == "AVAILABLE"
               and row["remaining_fraction"] == account_fraction
               and _parse_ts(row["reset_at"]) == account_reset
               and _parse_ts(row["fetched_at"]) == fetched
               and any(_GEMINI_4_ID.match(i) for i in row["model_ids"])
               for row in group["buckets"]):
        return _unknown("effective Gemini observation outside catalogue", path)
    reserve = limits.get_limit(state_dir, "gemini_reserve_fraction")
    return {"rule": OPEN if fraction > 0 and fraction >= reserve else HOLD,
            "reason": f"Gemini ({model}) remaining_fraction={fraction}, reserve={reserve}",
            "path": path, "generated_at": data.get("generated_at"), "model": model}


def _read_file(path: str, now: float, pool: str = CLAUDE_POOL, *,
               gemini_model: object = GEMINI_MODEL_UNSET, state_dir: Optional[str] = None) -> dict:
    """One read of the file for ``pool``. ``rule`` is hold | open | unknown,
    or ``None`` for a fresh, valid legacy file whose rule is null (no change)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if pool == GEMINI_POOL:
            target = (resolve_gemini_task_model()
                      if gemini_model is GEMINI_MODEL_UNSET else gemini_model)
            return _gemini_window(data, now, path, target, state_dir)
        balance = data["balance"]
        numbers = balance["numbers"]
        generated_raw = data["generated_at"]
        if not isinstance(numbers, dict):
            raise TypeError("balance.numbers is not an object")
    except FileNotFoundError:
        return _unknown("signal file missing", path)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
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
                     now: Optional[float] = None, pool: str = CLAUDE_POOL,
                     gemini_model: object = GEMINI_MODEL_UNSET) -> dict:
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
    signal = _read_file(path, now, pool, gemini_model=gemini_model, state_dir=state_dir)
    if pool == GEMINI_POOL:
        signal["pool"] = pool
        if signal["rule"] != OPEN:
            signal["code"] = GEMINI_HOLD
            signal["reason"] = f"{GEMINI_HOLD}: {signal['reason']}"[:300]
        return signal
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
    Reviews, script tests, ChatGPT, Codex and ``agy-claude`` (Antigravity
    account, not the Claude 7d pool) are never gated here."""
    if is_agy_claude(agent):
        return False
    return task_type in GATED_TASK_TYPES and provider_family(agent) == "claude"


def round_pool(task_type: object, agent: object) -> Optional[str]:
    """The gated provider family for this implement/fix round, if any.
    ``agy-claude`` (Antigravity account, #1249) spends no gated pool."""
    if task_type not in GATED_TASK_TYPES or is_agy_claude(agent):
        return None
    family = provider_family(agent)
    return family if family in (*POOLS, GEMINI_POOL) else None


# ── #1047: Quota per-task pool grants ─────────────────────────────────────
#
# Under a hold Quota can let one named task (and optionally its auto fix
# rounds), or every row of the listed ``issues`` (#1506), run anyway. Quota
# owns and atomically writes the grants file; the crew only reads it. Fail
# closed: anything but a valid, matching, unexpired, under-cap entry leaves
# the hold in force.

POOL_GRANTS_ENV = "AGENT_CREW_POOL_GRANTS_PATH"
DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"
POOL_GRANTS_SCHEMA = 1
#: One exec event per gated dispatch a grant lets through: audit trail and cap counter.
GRANT_USED_EVENT = "pool_grant_used"


def pool_grants_path() -> str:
    return os.path.expanduser(os.getenv(POOL_GRANTS_ENV) or DEFAULT_POOL_GRANTS_PATH)


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


_ISSUE_REF_RE = re.compile(r"[^\s/#]+/[^\s/#]+#[1-9][0-9]*")


def issue_ref(repo: object, number: Optional[int]) -> Optional[str]:
    """``owner/repo#N`` (lower case) as grants list it, else ``None`` (#1506)."""
    if not _nonempty_str(repo) or number is None:
        return None
    ref = f"{str(repo).strip()}#{number}".lower()
    return ref if _ISSUE_REF_RE.fullmatch(ref) else None


def _valid_grant(entry: object) -> Optional[dict]:
    if not isinstance(entry, dict):
        return None
    issues = entry.get("issues", [])
    if not isinstance(issues, list) or not all(
            isinstance(ref, str) and _ISSUE_REF_RE.fullmatch(ref.strip()) for ref in issues):
        return None
    # An issue grant (#1506) may omit the row fields; present ones must be valid.
    issue_only = bool(issues) and "task_id" not in entry
    for key in ("grant_id", "authority_ref", "project", *(() if issue_only else ("task_id",))):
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
    include_lineage = entry.get("include_lineage", False if issue_only else None)
    if not isinstance(include_lineage, bool):
        return None
    return {"grant_id": entry["grant_id"].strip(),
            "authority_ref": entry["authority_ref"].strip(),
            "project": entry["project"].strip().lower(),
            "task_id": None if issue_only else entry["task_id"].strip(),
            "issues": [ref.strip().lower() for ref in issues],
            "pool": entry["pool"], "expires_at": float(expires), "max_dispatches": cap,
            "include_lineage": include_lineage}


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
    return (signal.get("pool") != GEMINI_POOL and signal.get("rule") == HOLD
            and not signal.get("invalid"))


def match_pool_grant(grants: list, *, project: object, pool: str, task_id: str,
                     lineage_root: Optional[str], uses, now: Optional[float] = None,
                     issue_ref: Optional[str] = None) -> Optional[dict]:
    """The first grant that lets this round through, else ``None``.

    ``project`` must be the trusted server identity, never ``task.project``.
    ``uses(grant_id)`` returns the ``pool_grant_used`` count so far.
    ``issue_ref`` names the row's own repo and issue; a grant listing it in
    ``issues`` covers every lineage of that issue (#1506).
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
                    and grant["task_id"] == lineage_root)
                or (issue_ref and issue_ref in grant["issues"])):
            continue
        if grant["expires_at"] <= now:
            continue
        if uses(grant["grant_id"]) >= grant["max_dispatches"]:
            continue
        return grant
    return None
