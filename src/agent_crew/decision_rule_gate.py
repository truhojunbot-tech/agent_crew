"""Generic Root A rule gate: deployed source is authority, memory is its index.

Adapters inject a pinned SeedSource and their producer's CanonicalValue function.
No policy repository is imported. This is an as-of check, not an authority lock:
KNOWN_RESIDUAL_AUTHORITY_RACE remains between recheck and a caller's action.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import uuid
from typing import Mapping, Protocol

from .memory_runtime import (
    EffectiveHeadAmbiguous, MemoryScope, SQLiteMemoryStorage,
    _canonical_scope_json, _scope_from_json,
)

SEED_PREFIXES = ("adr_rule:", "owner_principle:")
META_RULE_IDS = frozenset({
    "adr_rule:cite-gate-change", "adr_rule:cite-fleet-config",
    "adr_rule:cite-authority-change",
})
RULE_ID = re.compile(r"(?:adr_rule|owner_principle|standing):[a-z0-9:_-]+")
_LIFECYCLE = re.compile(
    r"\b(?:context|session|compact|autocompactwindow|renew|fresh|resume|reset|"
    r"env(?:ironment)?[- ](?:only\s+)?swap|"
    r"(?:prompt|kv|provider|claude|codex)[- ]cache|"
    r"cache[- ](?:read|write|hit|locality|warm|cold|ttl|creation)|"
    r"환경\s*교체|새\s*컨텍스트|세션|압축|재개)\b", re.I)
_GATE = re.compile(r"\b(?:gate|enforcement|block|allow|veto|hold|guard|게이트|차단)\b", re.I)
_CONFIG = re.compile(
    r"\b(?:config(?:uration)?|settings|cron(?:tab)?|"
    r"(?:fleet|crew|coordinator|dispatcher)[- ](?:wide|config|env|build)|"
    r"feature[- ]flag|전체\s*크루\s*설정|설정)\b", re.I)


@dataclass(frozen=True)
class SeedDefinition:
    """The complete producer value at a deployed Git commit, never a DB row."""
    value: Mapping
    source_ref: str
    deployed_sha: str


class SeedSource(Protocol):
    def __call__(self, key: str) -> SeedDefinition | None:
        """Return the exact deployed definition, or None for an undefined key."""
        ...


class CanonicalValue(Protocol):
    def __call__(self, value: Mapping) -> bytes:
        """Return the producer's canonical bytes for the COMPLETE value."""
        ...


def canonical_json(value: Mapping) -> bytes:
    """Optional shared producer canonicalizer; adapters may inject their own."""
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class RuleResolution:
    allowed: bool
    reason: str
    rule: dict | None = None
    receipt: dict | None = None
    competitors: tuple[dict, ...] = ()
    protective: bool = False

    def __bool__(self):
        return self.allowed


def _governs(value, layer):
    if "governs" in value:
        return value["governs"]
    subject = str(value.get("subject") or value.get("text") or "")
    inferred = ("lifecycle" if _LIFECYCLE.search(subject) else
                "gate" if _GATE.search(subject) else
                "fleet_config" if _CONFIG.search(subject) else "")
    if inferred:
        return [inferred]
    if layer == "decision" and value.get("verb") in {"HOLD", "STOP", "RETIRE"}:
        return ["fleet_config"]
    return []


def _protective(value):
    return (value.get("verb") in {"HOLD", "STOP", "RETIRE"}
            or str(value.get("effect", "")).lower() in {"block", "deny", "hold", "stop"})


@dataclass
class RuleGate:
    storage: SQLiteMemoryStorage
    seed_source: SeedSource
    canonical_value: CanonicalValue
    budget_seconds: float = 0.3

    def resolve_ranked_rule(self, rule_id: str, action_class: str, *,
                            scope: MemoryScope, deadline: float | None = None) -> RuleResolution:
        """Resolve an exact scoped rule with a COMPLETE competing-head probe.

        Seed families always bind procedural/fleet-only, regardless of ranking.
        No limited head/middle response can prove competitor absence.
        """
        deadline = deadline if deadline is not None else time.monotonic() + self.budget_seconds
        protective = False

        def check_time():
            if time.monotonic() >= deadline:
                raise TimeoutError("authority deadline")

        def deny(reason, *, competitors=()):
            return RuleResolution(False, reason, competitors=tuple(competitors),
                                  protective=protective)

        if not isinstance(rule_id, str) or not RULE_ID.fullmatch(rule_id) or rule_id in META_RULE_IDS:
            return deny("RULE_EXCLUDED")
        if action_class not in {"lifecycle", "gate", "fleet_config", "authority"}:
            return deny("ACTION_CLASS_MISMATCH")
        try:
            check_time()
            seed = self.seed_source(rule_id) if rule_id.startswith(SEED_PREFIXES) else None
            check_time()
            if rule_id.startswith(SEED_PREFIXES):
                if seed is None:
                    return deny("UNDEFINED_SEED")
                if not seed.source_ref or not re.fullmatch(r"[0-9a-f]{40,64}", seed.deployed_sha):
                    return deny("AUTHORITY_UNPROVEN")
                seed_bytes = self.canonical_value(seed.value)
                if not isinstance(seed_bytes, bytes):
                    raise TypeError("canonical_value must return bytes")
                protective = _protective(seed.value)
            path = Path(self.storage.path).resolve()
            stat = path.stat()
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                                         timeout=max(0, deadline - time.monotonic()))) as db:
                db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
                db.execute("BEGIN")
                # One read snapshot, no LIMIT, all layers and all exact-key scopes.
                rows = self.storage._family_rows(db, rule_id)
                check_time()
                from .memory_hybrid import _scope_sql
                clause, params = _scope_sql(scope)
                rows = [r for r in rows if db.execute(
                    "SELECT 1 FROM adr001_memory m WHERE m.rowid=? AND " + clause,
                    [r[0], *params]).fetchone()]
                protective |= any(_protective(json.loads(r[2])) for r in rows)
                if seed is not None:
                    canonical_scope = _canonical_scope_json(MemoryScope(fleet="fleet"))
                    competitors = [{"layer": r[8], "scope": json.loads(r[4])}
                                   for r in rows if r[8] != "procedural" or r[4] != canonical_scope]
                    if competitors:
                        return deny("INDEX_MISMATCH", competitors=competitors)
                    heads = [r for r in rows if r[8] == "procedural" and r[4] == canonical_scope]
                    if len(heads) != 1:
                        return deny("INDEX_MISMATCH")
                    head = heads[0]
                    if self.canonical_value(json.loads(head[2])) != seed_bytes:
                        return deny("INDEX_MISMATCH")
                    value = json.loads(canonical_json(seed.value))
                else:
                    rows = [r for r in rows if r[8] in {"procedural", "decision"}]
                    if len(rows) != 1:
                        return deny("AUTHORITY_UNPROVEN")
                    head = rows[0]
                    if not head[7] or uuid.UUID(head[7]).version != 4:
                        return deny("AUTHORITY_UNPROVEN")
                    value = json.loads(head[2])
                # E1 and E2 share the store's CAS/lifecycle resolver.
                resolved = self.storage._resolve_effective_head(
                    db, head[8], rule_id, _scope_from_json(head[4]), head[3])
                check_time()
                governs = _governs(value, head[8])
                if value.get("stage", "active_procedure") != "active_procedure":
                    return deny("RULE_INACTIVE")
                if not isinstance(governs, (list, tuple)) or action_class not in governs:
                    return deny("ACTION_CLASS_MISMATCH")
                receipt = {
                    "db_identity": [stat.st_dev, stat.st_ino, db.execute("PRAGMA user_version").fetchone()[0]],
                    "layer": head[8], "canonical_scope_json": head[4],
                    "logical_key": rule_id, "incarnation": resolved.incarnation, "revision": resolved.version,
                    "value_sha256": hashlib.sha256(self.canonical_value(value)).hexdigest(),
                    "source_ref": seed.source_ref if seed else None,
                    "deployed_sha": seed.deployed_sha if seed else None,
                }
                check_time()
                # A protective rule supplies evidence of a block, never permission.
                return RuleResolution(not protective, "PROTECTIVE_BLOCK" if protective else "OK",
                                      {"key": rule_id, **value, "governs": governs}, receipt,
                                      protective=protective)
        except EffectiveHeadAmbiguous:
            return deny("EFFECTIVE_HEAD_AMBIGUOUS")
        except TimeoutError:
            return deny("AUTHORITY_TIMEOUT")
        except sqlite3.Error:
            return deny("AUTHORITY_TIMEOUT" if time.monotonic() >= deadline else "AUTHORITY_QUERY_ERROR")
        except Exception:  # Injected source/canonicalizer errors also remove permission.
            return deny("AUTHORITY_UNPROVEN")

    def recheck(self, receipt: dict, action_class: str, *, scope: MemoryScope) -> RuleResolution:
        """E2 immediately before the caller's effect; no cross-store lock."""
        required = {"db_identity", "layer", "canonical_scope_json", "logical_key",
                    "incarnation", "revision", "value_sha256", "source_ref", "deployed_sha"}
        if not isinstance(receipt, dict) or set(receipt) != required:
            return RuleResolution(False, "AUTHORITY_UNPROVEN")
        result = self.resolve_ranked_rule(receipt["logical_key"], action_class, scope=scope)
        if not result.allowed:
            return result
        if result.receipt != receipt:
            return RuleResolution(False, "AUTHORITY_CHANGED", protective=result.protective)
        return result


def resolve_ranked_rule(gate: RuleGate, rule_id: str, action_class: str, *,
                        scope: MemoryScope) -> RuleResolution:
    return gate.resolve_ranked_rule(rule_id, action_class, scope=scope)


def lifecycle_selection_missing(gate: RuleGate, row: dict) -> list[str]:
    """Generic selection seam; evidence and the governing rule must both pass."""
    missing, numbers = [], {}
    for name in ("c", "b", "r", "H", "weighted_before", "weighted_after", "saving", "cost"):
        try:
            if isinstance(row.get(name), bool):
                raise ValueError("boolean")
            number = float(row[name])
            if not math.isfinite(number):
                raise ValueError("nonfinite")
            numbers[name] = number
        except (KeyError, TypeError, ValueError):
            missing.append(name)
    if numbers.get("saving", math.inf) <= numbers.get("cost", -math.inf):
        missing.append("saving_le_cost")
    result = gate.resolve_ranked_rule(row.get("rule_id", ""), "lifecycle",
                                     scope=MemoryScope(project=row.get("project", ""), fleet="fleet"))
    if not result.allowed:
        missing.append("governing_rule")
    return missing


def fleet_config_allowed(gate: RuleGate, rule_id: str, *, project: str) -> bool:
    return gate.resolve_ranked_rule(rule_id, "fleet_config",
                                   scope=MemoryScope(project=project, fleet="fleet")).allowed
