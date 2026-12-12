"""ADR-001 durable, backend-neutral memory layer (disabled by default)."""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import math
import os
import sqlite3
import time
import re
import uuid
from contextlib import closing
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Protocol

from . import procedural_memory as _procedural_memory
from .procedural_memory import ACTIVE as _PROCEDURE_ACTIVE

logger = logging.getLogger(__name__)

LAYERS = frozenset({"authoritative", "checkpoint", "procedural", "episodic",
                    "decision", "failure_pattern"})
SHADOW_RETENTION_ROWS_PER_PROJECT = 900
SHADOW_PRUNE_BATCH_ROWS = 50
SHADOW_RETRIEVAL_MAX_ROWS = 50
SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS = 0.25
SHADOW_MEMORY_CAPTURE_TIMEOUT_SECONDS = 0.05
_REVISION_KEY_SUFFIX = re.compile(r"@v[0-9]+-[0-9a-f]{32}$")


def _logical_revision_key(key: str) -> str:
    """Expose the stable memory identity instead of its physical revision key."""
    return _REVISION_KEY_SUFFIX.sub("", key)


def shadow_sqlite_timeout_seconds(*, capture: bool = False) -> float:
    """Use the configured wait for retrieval; bound synchronous capture waits."""
    try:
        configured = float(os.getenv("AGENT_CREW_SHADOW_MEMORY_TIMEOUT_SECONDS",
                                     str(SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS)))
    except ValueError:
        configured = SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS
    if not math.isfinite(configured) or configured <= 0:
        configured = SHADOW_MEMORY_DEFAULT_TIMEOUT_SECONDS
    return min(SHADOW_MEMORY_CAPTURE_TIMEOUT_SECONDS, configured) if capture else configured


@dataclass(frozen=True)
class MemoryScope:
    fleet: str = ""; project: str = ""; worktree: str = ""; issue: str = ""
    task_id: str = ""; context_generation: Optional[int] = None; provider_session: str = ""


_SCOPE_FIELDS = tuple(MemoryScope.__dataclass_fields__)


@dataclass(frozen=True)
class MemoryRecord:
    layer: str; key: str; value: dict; scope: MemoryScope; version: int = 1


#: #716 lifecycle rows on the procedural layer. See
#: docs/procedural_lifecycle_contract.md and procedural_lifecycle.py.
PROCEDURE_CANDIDATE_KIND = "procedure_candidate"

#: #716 typed reasons a lifecycle row's adoption receipt is not accepted.
#: ``RECEIPT_MISSING``: an active row written before receipts existed; it is
#: never served and never given a guessed adoption time. ``RECEIPT_INVALID``:
#: the receipt is malformed or disagrees with the row's own procedure,
#: disposition or promotion history. ``RECEIPT_NOT_EFFECTIVE``: the adoption
#: time is still ahead of the reader's clock.
RECEIPT_MISSING = "RECEIPT_MISSING"
RECEIPT_INVALID = "RECEIPT_INVALID"
RECEIPT_NOT_EFFECTIVE = "RECEIPT_NOT_EFFECTIVE"
#: #716 typed write refusals. ``RECEIPT_IMMUTABLE``: the write would change a
#: row whose current head carries a receipt (the receipt, or the content it
#: binds), outside the lifecycle. ``RECEIPT_LIFECYCLE_ONLY``: the write would
#: add a receipt where the current head had none, outside the lifecycle.
RECEIPT_IMMUTABLE = "RECEIPT_IMMUTABLE"
RECEIPT_LIFECYCLE_ONLY = "RECEIPT_LIFECYCLE_ONLY"
#: #1170 typed CAS/recheck refusal: the target is missing, superseded,
#: invalidated, or its effective head version differs from expected. Surfaced
#: as ``False`` to ``compare_and_set`` callers.
EFFECTIVE_HEAD_MISMATCH = "EFFECTIVE_HEAD_MISMATCH"
RECEIPT_CONTRACT = "agent_crew.adoption_receipt/v1"

#: Fields a receipt carries, exactly. ``adopted_at`` is the lifecycle's clock,
#: sampled under the write lock in the transaction that commits the adoption:
#: provenance of when the lifecycle adopted, never a point-in-time visibility
#: cutoff (it precedes the commit by the commit's duration).
_RECEIPT_FIELDS = frozenset({
    "contract", "proposal_id", "procedure_id", "approver", "approver_role",
    "proposer", "adopted_at", "version", "procedure_version", "procedure_sha256"})

#: Procedure fields that record lifecycle and history, not the adopted rule.
#: Every other stored procedure field is hashed into ``procedure_sha256``.
_UNHASHED_PROCEDURE_FIELDS = frozenset({"state", "history"})

#: The approver role each candidate origin requires (procedural_lifecycle's
#: ``_REQUIRED_ROLE``; a test pins the two together).
_RECEIPT_ROLE_BY_ORIGIN = {"project_procedure": "project_coordinator",
                           "owner_principle": "owner"}


class ProcedureHeldOut(ValueError):
    """A lifecycle row whose adoption receipt is not accepted, with a typed reason."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _receipt_time(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and 0 < value < _PROCEDURE_MAX_EXPIRES)


def _stored_receipt(value):
    """The ``lifecycle.adoption_receipt`` of a stored value, or None."""
    lifecycle = value.get("lifecycle") if isinstance(value, dict) else None
    return lifecycle.get("adoption_receipt") if isinstance(lifecycle, dict) else None


def procedure_sha256(procedure) -> str:
    """sha256 of the adopted content of a stored procedure dict (#716).

    Canonical JSON (sorted keys, no whitespace) of every procedure field except
    the lifecycle ones (``state``, ``history``): ``procedure_id``, ``version``,
    ``rule``, ``required_action``, ``scope``, ``evidence``, ``enforcement`` and
    the rest of what is served. Deprecation changes only the excluded fields,
    so a deprecated row keeps its adoption's hash. Not a secret: it identifies
    content, it does not authenticate who wrote it.
    """
    if not isinstance(procedure, dict):
        raise TypeError("procedure must be an object")
    payload = {k: v for k, v in procedure.items() if k not in _UNHASHED_PROCEDURE_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validated_adoption_receipt(value: dict, now: Optional[float] = None) -> dict:
    """The row's adoption receipt, checked against the row itself, or raise (#716).

    The one read contract for receipts, used by serving and by lookups alike.
    The receipt must have exactly its fields and contract, and agree with the
    row's candidate id, origin's approver role, proposer, procedure (id,
    version, approver, effective time, content hash ``procedure_sha256``) and
    both promotion history entries;
    an active row's disposition must be that promotion. ``adopted_at`` is not
    ahead of ``now``: a receipt dated in the reader's future is malformed or
    clock-skewed, not a cutoff. A deprecated row keeps the receipt of
    its own adoption, which validates here as history. Raises `ProcedureHeldOut`.
    """
    lifecycle = value.get("lifecycle") if isinstance(value, dict) else None
    if not isinstance(lifecycle, dict):
        raise ProcedureHeldOut(RECEIPT_INVALID, "row has no lifecycle")
    receipt = lifecycle.get("adoption_receipt")
    if receipt is None:
        raise ProcedureHeldOut(RECEIPT_MISSING, "no adoption receipt")
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_FIELDS:
        raise ProcedureHeldOut(RECEIPT_INVALID, "receipt fields")
    try:
        procedure = _procedural_memory.procedure_from_stored(lifecycle.get("procedure"))
    except Exception as exc:  # noqa: BLE001 - stored data must never break a reader
        raise ProcedureHeldOut(RECEIPT_INVALID, f"procedure: {exc}") from None
    adopted, approver, role = (receipt["adopted_at"], receipt["approver"],
                               receipt["approver_role"])
    promotions = [h for h in lifecycle.get("history") or []
                  if isinstance(h, dict) and h.get("action") == "promote"]
    disposition = lifecycle.get("disposition")
    mismatched = [name for name, ok in (
        ("contract", receipt["contract"] == RECEIPT_CONTRACT),
        ("proposal_id", isinstance(receipt["proposal_id"], str) and receipt["proposal_id"]
         and receipt["proposal_id"] == lifecycle.get("candidate_id")),
        ("procedure_id", receipt["procedure_id"] == procedure.procedure_id),
        ("approver", isinstance(approver, str) and approver
         and approver == procedure.approved_by),
        ("approver_role", isinstance(role, str)
         and role == _RECEIPT_ROLE_BY_ORIGIN.get(lifecycle.get("origin"))),
        ("proposer", isinstance(receipt["proposer"], str)
         and receipt["proposer"] == str(lifecycle.get("proposed_by") or "")),
        ("adopted_at", _receipt_time(adopted) and adopted == procedure.effective_at),
        ("version", not isinstance(receipt["version"], bool)
         and isinstance(receipt["version"], int) and receipt["version"] >= 2),
        ("procedure_version", not isinstance(receipt["procedure_version"], bool)
         and receipt["procedure_version"] == procedure.version),
        ("procedure_sha256", isinstance(receipt["procedure_sha256"], str)
         and receipt["procedure_sha256"] == procedure_sha256(lifecycle.get("procedure"))),
        ("history", [(h.get("to"), h.get("at"), h.get("by"), h.get("role"))
                     for h in promotions]
         == [(_procedural_memory.VALIDATED, adopted, approver, role),
            (_PROCEDURE_ACTIVE, adopted, approver, role)]),
        ("disposition", lifecycle.get("status") != _PROCEDURE_ACTIVE
         or (isinstance(disposition, dict) and disposition.get("action") == "promote"
             and disposition.get("by") == approver and disposition.get("role") == role
             and disposition.get("at") == adopted)),
    ) if not ok]
    if mismatched:
        raise ProcedureHeldOut(RECEIPT_INVALID, "receipt disagrees with the row: "
                               + ", ".join(mismatched))
    if not adopted <= (now or time.time()):
        raise ProcedureHeldOut(RECEIPT_NOT_EFFECTIVE, "adoption time is ahead of the reader")
    return receipt


def servable_procedure(value: dict, now: Optional[float] = None):
    """The validated active `Procedure` held by a lifecycle row, or raise (#716).

    The single authority on whether a stored procedure may be served: the
    lifecycle status and procedure state are active, the procedure passes
    :func:`procedural_memory.procedure_from_stored` (every field, nested scope,
    types), its expiry is still ahead, its adoption receipt passes
    :func:`validated_adoption_receipt` (else `ProcedureHeldOut`; a pre-#716 row
    is ``RECEIPT_MISSING`` and never backfilled with a guessed time) and its
    adoption time is not ahead of ``now``. ``procedural_lifecycle`` builds its
    public view from this, and every Python read path filters with it.
    """
    if not isinstance(value, dict):
        raise TypeError("row value must be an object")
    lifecycle = value.get("lifecycle")
    if not isinstance(lifecycle, dict) or lifecycle.get("status") != _PROCEDURE_ACTIVE:
        raise ValueError("lifecycle status is not active")
    procedure = _procedural_memory.procedure_from_stored(lifecycle.get("procedure"))
    if procedure.state != _PROCEDURE_ACTIVE:
        raise ValueError(f"procedure state {procedure.state!r} is not active")
    t = now or time.time()
    if not t < procedure.expires_at < _PROCEDURE_MAX_EXPIRES:
        raise ValueError("procedure expiry is not ahead")
    validated_adoption_receipt(value, t)
    return procedure


def procedure_hold_reason(value: dict) -> str:
    """Why validated serving holds this row out: ``""`` if served, else a reason code.

    A ``RECEIPT_*`` code for an otherwise valid active row whose adoption
    receipt is missing, invalid or not yet effective (#716); ``UNSERVABLE`` for
    anything else. Never raises.
    """
    try:
        servable_procedure(value)
    except ProcedureHeldOut as exc:
        return exc.reason
    except Exception:  # noqa: BLE001 - stored data must never break a reader
        return "UNSERVABLE"
    return ""


#: (key, value digest) of rows already reported unservable, so one bad row
#: does not log on every read. Bounded: cleared when it grows past the cap.
_UNSERVABLE_LOGGED: set = set()
_UNSERVABLE_LOG_CAP = 4096


def _log_unservable_once(key: str, value: dict, exc: Exception) -> None:
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, default=repr)
                            .encode()).hexdigest()
    marker = (key, digest)
    if marker in _UNSERVABLE_LOGGED:
        return
    if len(_UNSERVABLE_LOGGED) >= _UNSERVABLE_LOG_CAP:
        _UNSERVABLE_LOGGED.clear()
    _UNSERVABLE_LOGGED.add(marker)
    logger.warning("procedural row %s claims active but is not servable: %s: %s",
                   key or "<unknown>", type(exc).__name__, exc)


def procedural_row_servable(layer: str, value: dict,
                            now: Optional[float] = None, *, key: str = "") -> bool:
    """Whether an active reader may serve this row (#716). Never raises.

    A procedural row that carries the lifecycle contract is served only if
    :func:`servable_procedure` accepts it. Anything else -- pending, held,
    rejected, superseded or malformed in any field -- fails closed. A row that
    claims to be active but fails validation is logged once.
    Procedural rows written before the contract (no ``lifecycle`` and no
    candidate kind, e.g. ``owner_principle:*``) keep their existing behaviour.
    :func:`procedural_servable_sql` is only a coarse prefilter; this decides.
    """
    if layer != "procedural" or not isinstance(value, dict):
        return True
    lifecycle = value.get("lifecycle")
    if value.get("kind") != PROCEDURE_CANDIDATE_KIND and lifecycle is None:
        return True
    try:
        servable_procedure(value, now)
    except Exception as exc:  # noqa: BLE001 - stored data must never break a reader
        if isinstance(lifecycle, dict) and lifecycle.get("status") == _PROCEDURE_ACTIVE:
            _log_unservable_once(key, value, exc)
        return False
    return True


#: Upper bound on a servable expiry. It keeps non-finite values (``Infinity``
#: parsed by either JSON reader) out of both the Python and SQL paths alike.
_PROCEDURE_MAX_EXPIRES = 1e308


def procedural_servable_sql(alias: str = "") -> str:
    """Coarse SQL prefilter for :func:`procedural_row_servable` (#716).

    It never admits a row the Python check rejects on the fields it covers, but
    it does not check nested scope shape or every field type: SQL readers must
    still filter their rows with :func:`procedural_row_servable`, which is the
    authority.
    """
    a = f"{alias}." if alias else ""
    v = f"{a}value"
    return (f"NOT ({a}layer='procedural' AND ("
            f"COALESCE(json_extract({v},'$.kind'),'')='{PROCEDURE_CANDIDATE_KIND}' "
            f"OR COALESCE(json_type({v},'$.lifecycle'),'null')<>'null') AND NOT ("
            f"json_type({v},'$.lifecycle') IS 'object' "
            f"AND json_extract({v},'$.lifecycle.status') IS '{_PROCEDURE_ACTIVE}' "
            f"AND json_type({v},'$.lifecycle.procedure') IS 'object' "
            f"AND json_type({v},'$.lifecycle.adoption_receipt') IS 'object' "
            f"AND json_extract({v},'$.lifecycle.procedure.state') IS '{_PROCEDURE_ACTIVE}' "
            f"AND json_type({v},'$.lifecycle.procedure.procedure_id') IS 'text' "
            f"AND json_extract({v},'$.lifecycle.procedure.procedure_id') <> '' "
            f"AND json_type({v},'$.lifecycle.procedure.version') IS 'integer' "
            f"AND json_type({v},'$.lifecycle.procedure.title') IS 'text' "
            f"AND json_type({v},'$.lifecycle.procedure.rule') IS 'text' "
            f"AND json_type({v},'$.lifecycle.procedure.expires_at') IN ('integer','real') "
            f"AND json_extract({v},'$.lifecycle.procedure.expires_at') "
            f"> (julianday('now') - 2440587.5) * 86400.0 "
            f"AND json_extract({v},'$.lifecycle.procedure.expires_at') "
            f"< {_PROCEDURE_MAX_EXPIRES!r}))")


def _scope_from_json(scope: str) -> MemoryScope:
    fields = json.loads(scope)
    # ADR-001 previously encoded the unset generation as 0.  It was never a
    # concrete generation, so normalize it before matching or ranking records.
    if fields.get("context_generation") == 0:
        fields["context_generation"] = None
    return MemoryScope(**fields)


def _canonical_scope_json(scope: MemoryScope) -> str:
    # MemoryScope is flat, so a shallow read equals asdict() without its
    # per-field deep copy (this runs once per row on retrieve paths).
    fields = {name: getattr(scope, name) for name in _SCOPE_FIELDS}
    # Generation 0 represented "unset" before ADR-001 made the field
    # optional.  Canonicalize it on write so it cannot create a second key.
    if fields["context_generation"] == 0:
        fields["context_generation"] = None
    return json.dumps(fields, sort_keys=True)


def _scope_specificity(scope: MemoryScope) -> int:
    return sum(value not in ("", None) for value in asdict(scope).values())


_DEFAULT_FTS_SQL = "CREATE VIRTUAL TABLE adr001_fts USING fts5(layer,key,body)"
_ASCII_FTS_TERM = re.compile(r"[A-Za-z0-9_]+")
_FTS_OPERATORS = frozenset({"and", "or", "not", "near"})
_FTS_SYNTAX = re.compile(r'["*^:()]')


def _layer_first_fts_safe(fts_sql: Optional[str], layer: str, query: str,
                          terms: list[str]) -> bool:
    """Whether zeroing the layer column provably keeps the legacy bm25 order.

    Only plain ASCII terms on the default unicode61 table qualify: their
    tokens are the underscore-split, ASCII-lowercased term. Both queries keep
    only rows of the requested layer, so the zeroed layer column matters only
    for a term naming one of that layer's tokens; other layers' names hit
    rows the filter drops either way. FTS syntax in the query also falls
    back. unicode61 is deliberately not modelled (#1111).
    """
    if fts_sql != _DEFAULT_FTS_SQL or _FTS_SYNTAX.search(query):
        return False
    layer_tokens = set(layer.lower().split("_"))
    for term in terms:
        if not _ASCII_FTS_TERM.fullmatch(term):
            return False
        tokens = set(term.lower().split("_"))
        if tokens & layer_tokens or tokens & _FTS_OPERATORS:
            return False
    return True


def _retrieval_rank(record: MemoryRecord, terms: set[str]) -> tuple[int, int, str]:
    """Shared relevance and scope order for both storage retrieval paths."""
    text = (record.key + ' ' + json.dumps(record.value)).lower().replace('-', ' ')
    relevance = len(terms.intersection(text.split()))
    return (-relevance, -_scope_specificity(record.scope), record.key)


def _scope_applies(record_scope: MemoryScope, query_scope: MemoryScope,
                   *, strict: bool = True) -> bool:
    """Return whether a stored scope applies to a query under ADR-001 order."""
    if not strict:
        # Shadow comparisons can use evidence from a prior task when the
        # request omits a dimension. Fleet-only records are shared ancestors;
        # project records still keep their exact fleet boundary.
        fleet_ancestor = not record_scope.project and bool(record_scope.fleet)
        if not fleet_ancestor and (record_scope.project != query_scope.project
                                   or record_scope.fleet != query_scope.fleet):
            return False
        for name in ("worktree", "issue", "task_id", "context_generation",
                     "provider_session"):
            wanted = getattr(query_scope, name)
            actual = getattr(record_scope, name)
            unset = ("", None, 0) if name == "context_generation" else ("", None)
            if wanted not in unset and actual not in (*unset, wanted):
                return False
        return True
    record_fields = [(name, getattr(record_scope, name)) for name in _SCOPE_FIELDS]
    query_fields = {name: getattr(query_scope, name) for name in _SCOPE_FIELDS}
    # Generation zero was the legacy representation of unset.  Preserve that
    # meaning even for callers that still construct a scope with zero.
    if query_fields["context_generation"] == 0:
        query_fields["context_generation"] = None

    def is_unset(value: object) -> bool:
        return value in ("", None)

    deepest_set = max(
        (index for index, (_, value) in enumerate(record_fields) if not is_unset(value)),
        default=-1,
    )
    fleet_ancestor = not record_scope.project and bool(record_scope.fleet)
    for index, (name, record_value) in enumerate(record_fields):
        query_value = query_fields[name]
        if name == "fleet" and fleet_ancestor:
            continue
        if not is_unset(record_value):
            if record_value != query_value:
                return False
        elif index == 0 and deepest_set > 0 and not is_unset(query_value):
            # A project record with no fleet must not cross into a named
            # fleet. Other omitted intermediate dimensions are ancestors.
            return False
    return True


class MemoryStorage(Protocol):
    def put(self, record: MemoryRecord) -> None: ...
    def retrieve(self, scope: MemoryScope, query: str = "", exact_key: str = "", *,
                 layers: Optional[set[str]] = None) -> list[MemoryRecord]: ...
    def has_active_task_decision(self, project: str, task_id: str) -> bool: ...


def _retrieve_layers(storage: MemoryStorage, scope: MemoryScope, layers: set[str], *,
                     query: str = "", exact_key: str = "") -> list[MemoryRecord]:
    """``retrieve`` bound to ``layers`` where the backend supports it (#1163).

    SQLiteMemoryStorage turns ``layers`` into an indexable ``layer IN (...)``.
    Other MemoryStorage adapters may predate the keyword (Alfred's owner-channel
    batch takes only scope, query and exact_key), so they get the legacy call;
    every caller still filters ``record.layer`` itself.
    """
    if isinstance(storage, SQLiteMemoryStorage):
        return storage.retrieve(scope, query=query, exact_key=exact_key, layers=layers)
    return storage.retrieve(scope, query=query, exact_key=exact_key)


MEMORY_WRITERS_ENV = "AGENT_CREW_MEMORY_WRITERS"
DEFAULT_MEMORY_WRITERS_PATH = "~/.agent_crew/memory/writers.json"


class MemoryWriteRefused(ValueError):
    """A registry-bound write was refused before any DB access.

    ``reason`` is one of UNKNOWN_WRITER, REGISTRY_UNAVAILABLE, SCOPE_MISMATCH,
    KEY_OUTSIDE_PREFIX, LAYER_NOT_ALLOWED or WRITER_MISMATCH; the storage adds
    the #716 adoption receipt rules RECEIPT_IMMUTABLE and RECEIPT_LIFECYCLE_ONLY
    (generic writes), RECEIPT_INVALID (the lifecycle's own entry), and the #1170
    effective-head guard EFFECTIVE_HEAD_MISMATCH.
    """
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class EffectiveHeadMismatch(MemoryWriteRefused):
    """A CAS/recheck target is missing, superseded, invalidated or stale (#1170)."""

    def __init__(self, detail: str = ""):
        super().__init__(EFFECTIVE_HEAD_MISMATCH, detail)




@dataclass(frozen=True)
class EffectiveHead:
    """Resolver identity; legacy four-field unpacking remains supported."""
    rowid: int
    physical_key: str
    value: dict
    version: int
    incarnation: Optional[str]
    canonical_scope_json: str

    def __iter__(self):
        return iter((self.rowid, self.physical_key, self.value, self.version))


class EffectiveHeadAmbiguous(MemoryWriteRefused):
    """More than one effective member of a logical family; never pick one."""

    def __init__(self, detail: str = ""):
        super().__init__("EFFECTIVE_HEAD_AMBIGUOUS", detail)


def _family_sql(key: str, *, indexed: bool = False) -> tuple[str, tuple[str, ...]]:
    """Index seek or PK accelerator; both require exact logical membership."""
    if indexed:
        return "adr001_logical_key(key)=?", (key,)
    # The enclosing range is what lets the (layer,key,scope) PK seek on key:
    # SQLite cannot use the bare OR, so each probe scanned the whole layer and
    # a retrieve of N rows cost N full scans. Membership stays exact.
    return ("key>=? AND key<? AND (key=? OR (key>=? AND key<?))",
            (key, key + "@v\uffff", key, key + "@v", key + "@v\uffff"))



def build_family_index(db: sqlite3.Connection) -> None:
    """Explicit provisioning operation; never called by a reader or on startup.

    Operators must arrange the separately authorized index-build window.
    """
    db.create_function("adr001_logical_key", 1, _logical_revision_key, deterministic=True)
    db.execute("CREATE INDEX IF NOT EXISTS idx_adr001_family_v1 "
               "ON adr001_memory(layer,adr001_logical_key(key),scope)")


def _family_identity(layer: str, key: str, scope: MemoryScope) -> tuple:
    # Derived evidence follows a project across dispatch scopes.
    return (layer, key, scope.project if layer in {
        "decision", "episodic", "failure_pattern"} else _canonical_scope_json(scope))


def _assert_unambiguous(records) -> None:
    seen = set()
    for record in records:
        family = _family_identity(record.layer, record.key, record.scope)
        if family in seen:
            raise EffectiveHeadAmbiguous(str(family))
        seen.add(family)


def _value_retired(value) -> bool:
    """Whether a stored JSON value carries a legacy retirement flag."""
    if not isinstance(value, dict):
        return False
    return (value.get("invalidated_at") not in (None, False, "")
            or value.get("superseded_at") not in (None, False, "")
            or bool(value.get("superseded")))


def _load_writer_entry(writer_id: str) -> tuple[str, tuple[str, ...], frozenset[str]]:
    """Read the writer registry fresh and return ``writer_id``'s entry.

    A missing file, malformed JSON or any badly shaped entry refuses with
    REGISTRY_UNAVAILABLE; it is never read as allow-all. So does a registry in
    which two entries claim the same project with overlapping key prefixes
    (equal, or one a prefix of the other): a project's key space has exactly
    one owner entry, and an ambiguous registry refuses every writer.
    """
    path = Path(os.path.expanduser(
        os.getenv(MEMORY_WRITERS_ENV) or DEFAULT_MEMORY_WRITERS_PATH))
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise MemoryWriteRefused("REGISTRY_UNAVAILABLE", f"{path}: {exc}") from exc
    if not isinstance(registry, dict):
        raise MemoryWriteRefused("REGISTRY_UNAVAILABLE", "registry is not an object")
    entries = {}
    for wid, entry in registry.items():
        if not (isinstance(entry, dict)
                and isinstance(entry.get("project"), str) and entry["project"]
                and isinstance(entry.get("key_prefixes"), list)
                and all(isinstance(p, str) and p for p in entry["key_prefixes"])
                and isinstance(entry.get("layers"), list)
                and all(isinstance(layer, str) for layer in entry["layers"])):
            raise MemoryWriteRefused("REGISTRY_UNAVAILABLE", f"bad entry {wid!r}")
        entries[wid] = (entry["project"], tuple(entry["key_prefixes"]),
                        frozenset(entry["layers"]))
    owners = sorted(entries.items())
    for i, (wid_a, (project_a, prefixes_a, _)) in enumerate(owners):
        for wid_b, (project_b, prefixes_b, _) in owners[i + 1:]:
            if project_a != project_b:
                continue
            for a in prefixes_a:
                for b in prefixes_b:
                    if a.startswith(b) or b.startswith(a):
                        raise MemoryWriteRefused(
                            "REGISTRY_UNAVAILABLE",
                            f"writers {wid_a!r} and {wid_b!r} overlap on project "
                            f"{project_a!r} prefixes {a!r}/{b!r}")
    if writer_id not in entries:
        raise MemoryWriteRefused("UNKNOWN_WRITER", repr(writer_id))
    return entries[writer_id]


def _receipt_bytes(value) -> Optional[str]:
    receipt = _stored_receipt(value)
    return None if receipt is None else json.dumps(receipt, sort_keys=True)


def _refuse_receipt_change(head_value, record: MemoryRecord) -> None:
    """The generic write rule for adoption receipts (#716): generic writes never adopt.

    Every generic write path (``put``, the version+1 ``_append_revision``,
    ``put_many``/``put_if_absent``, ``put_many_shadow`` and ``compare_and_set``
    in list and callable form) runs this against the current head before it
    makes a new one. A head that carries a receipt is owned by the lifecycle:
    any change to it — its receipt, the content the receipt binds, or anything
    else — is ``RECEIPT_IMMUTABLE``. A receipt where the head had none (or no
    head) is ``RECEIPT_LIFECYCLE_ONLY``, however self-consistent it looks. The
    only receipt writer is `_lifecycle_compare_and_set`.
    """
    old, new = _receipt_bytes(head_value), _receipt_bytes(record.value)
    if old is not None:
        if new != old:
            raise MemoryWriteRefused(RECEIPT_IMMUTABLE, repr(record.key))
        if record.value != head_value:
            raise MemoryWriteRefused(RECEIPT_IMMUTABLE, f"{record.key!r}: a receipted row "
                                     "changes only through the procedural lifecycle")
    elif new is not None:
        raise MemoryWriteRefused(RECEIPT_LIFECYCLE_ONLY, repr(record.key))


#: Lifecycle fields a deprecation (supersession) may change on a receipted row.
_DEPRECATION_LIFECYCLE_FIELDS = frozenset({
    "status", "superseded_by", "procedure", "disposition", "history"})


def _lifecycle_write_rule(prior_value, record: MemoryRecord) -> None:
    """The lifecycle entry's write rule, checked against the stored prior row (#716).

    Adoption: the prior row is a candidate with no receipt, and the new row is
    active with a receipt that names this write's version and passes
    `validated_adoption_receipt` (so its ``procedure_sha256`` matches the
    procedure it adopts). Deprecation of a receipted row: byte-identical
    receipt, active -> deprecated, procedure changed only in its lifecycle
    fields (hash unchanged), other lifecycle fields untouched, history only
    appended. A write that neither carries nor had a receipt is a plain
    transition.
    """
    prior_life = prior_value.get("lifecycle") if isinstance(prior_value, dict) else None
    new_life = record.value.get("lifecycle") if isinstance(record.value, dict) else None
    old, new = _receipt_bytes(prior_value), _receipt_bytes(record.value)
    if old is None and new is None:
        return
    if not (isinstance(prior_life, dict) and isinstance(new_life, dict)):
        raise MemoryWriteRefused(RECEIPT_INVALID, f"{record.key!r}: not a lifecycle row")
    try:
        validated_adoption_receipt(record.value, now=_PROCEDURE_MAX_EXPIRES)
    except ProcedureHeldOut as exc:
        raise MemoryWriteRefused(RECEIPT_INVALID, f"{record.key!r}: {exc}") from None
    if old is None:
        if (prior_life.get("status") != _procedural_memory.CANDIDATE
                or new_life.get("status") != _PROCEDURE_ACTIVE
                or _stored_receipt(record.value)["version"] != record.version):
            raise MemoryWriteRefused(RECEIPT_INVALID,
                                     f"{record.key!r}: adoption needs a stored candidate")
        return
    prior_history = prior_life.get("history") or []
    new_history = new_life.get("history") or []
    if not (new == old
            and prior_life.get("status") == _PROCEDURE_ACTIVE
            and new_life.get("status") == _procedural_memory.DEPRECATED
            and (new_life.get("procedure") or {}).get("state") == _procedural_memory.DEPRECATED
            and procedure_sha256(new_life.get("procedure"))
            == procedure_sha256(prior_life.get("procedure"))
            and {k: v for k, v in record.value.items() if k not in ("lifecycle", "prov")}
            == {k: v for k, v in prior_value.items() if k not in ("lifecycle", "prov")}
            and {k: v for k, v in new_life.items() if k not in _DEPRECATION_LIFECYCLE_FIELDS}
            == {k: v for k, v in prior_life.items() if k not in _DEPRECATION_LIFECYCLE_FIELDS}
            and isinstance(new_history, list) and new_history[:len(prior_history)]
            == prior_history and len(new_history) > len(prior_history)):
        raise MemoryWriteRefused(RECEIPT_IMMUTABLE, f"{record.key!r}: a receipted row may "
                                 "only be deprecated, keeping its receipt and content")


def _lifecycle_compare_and_set(writer: "MemoryWriter", build) -> bool:
    """The one writer of adoption receipts: procedural_lifecycle's transitions (#716).

    ⛔Not a method of `MemoryWriter` and not a flag of any public write API:
      only `procedural_lifecycle` calls it. ``build(read)`` runs once, under
      the write lock, inside the transaction that commits its writes; ``read(
      record, expected_version)`` returns the stored prior value (or None).
      ``build`` checks the prior rows (candidate state, approver qualification)
      and samples the lifecycle clock there; it returns the writes, or None to
      give up (returns False). Every record passes the writer's registry check
      and `_lifecycle_write_rule` against its stored prior row.
    """
    if not isinstance(writer, MemoryWriter):
        raise TypeError("the lifecycle entry needs a registry-bound MemoryWriter")

    def checked(read):
        built = build(read)
        for record, _expected in built or ():
            writer._check(record)
        return built
    return writer.storage._compare_and_set(checked, _lifecycle_write_rule)


class MemoryWriter:
    """Registry-bound handle for :meth:`SQLiteMemoryStorage.put_if_absent`/``put_many``.

    This is mistake-proofing, not authentication (decision A: Alfred
    20261205t110631z, athena#878 design v3.1 c7436924774). Every bot runs as
    the same OS user, so no in-process check can tell callers apart: any
    process may ask for any writer id, or open the DB file directly. The handle
    only ensures that a store-first writer cannot pick its own project, key
    space or layers, and that a writer's records stay inside the one registry
    entry that owns them. OS-level isolation is out of scope.
    A refused call writes nothing and never rewrites ``scope`` or ``value``.
    """
    def __init__(self, storage: "SQLiteMemoryStorage", writer_id: str, project: str,
                 key_prefixes: tuple[str, ...], layers: frozenset[str]):
        self._storage = storage
        self.writer_id = writer_id
        self.project = project
        self.key_prefixes = key_prefixes
        self.layers = layers

    def _check(self, record: MemoryRecord) -> None:
        if record.scope.project != self.project:
            raise MemoryWriteRefused("SCOPE_MISMATCH", repr(record.scope.project))
        if not record.key.startswith(self.key_prefixes):
            raise MemoryWriteRefused("KEY_OUTSIDE_PREFIX", repr(record.key))
        if record.layer not in self.layers or record.layer not in LAYERS:
            raise MemoryWriteRefused("LAYER_NOT_ALLOWED", repr(record.layer))
        # A record must name its writer: a missing ``prov`` or ``prov.writer``
        # is refused like a foreign one (#1154 G1).
        prov = record.value.get("prov") if isinstance(record.value, dict) else None
        writer = prov.get("writer") if isinstance(prov, dict) else None
        if not self._owns_writer(writer):
            raise MemoryWriteRefused("WRITER_MISMATCH", repr(writer))

    def _owns_writer(self, writer) -> bool:
        # A dotted sub-id (``athena.backfill``) names a component of ``athena``;
        # a lookalike (``athenax``, ``athena-backfill``) does not (#1154 G1).
        return isinstance(writer, str) and (
            writer == self.writer_id or writer.startswith(self.writer_id + "."))

    @property
    def storage(self) -> "SQLiteMemoryStorage":
        """The bound storage, for reads. Writes go through this handle."""
        return self._storage

    def put(self, record: MemoryRecord) -> None:
        self._check(record)
        self._storage.put(record)

    def put_if_absent(self, record: MemoryRecord) -> str:
        self._check(record)
        return self._storage.put_if_absent(record)

    def put_many(self, records: list[MemoryRecord]) -> dict:
        # Check every record first: one bad record refuses the whole batch.
        for record in records:
            self._check(record)
        return self._storage.put_many(records)

    def compare_and_set(self, writes) -> bool:
        # Check every record first: one bad record refuses the whole transition.
        # A callable (built under the write lock) is checked once it is built.
        def checked(built):
            for record, _expected in built:
                self._check(record)
            return built
        if callable(writes):
            return self._storage.compare_and_set(lambda: checked(writes()))
        return self._storage.compare_and_set(checked(writes))


# #1227 authority read view: one canonical ordered payload of the scoped
# authoritative set per project, in this DB, invalidated by built-in SQLite
# triggers. Binding and ceilings: docs/design/1227-authority-view-binding.md.
AUTHORITY_VIEW_FORMAT = "agent_crew.authority_view/v1"
AUTHORITY_VIEW_RUNTIME = "agent_crew.memory_runtime"
AUTHORITY_VIEW_RESOLVER_VERSION = 1
AUTHORITY_VIEW_MAX_ROWS = 5000
AUTHORITY_VIEW_MAX_BYTES = 8_000_000
AUTHORITY_VIEW_MAX_SOURCE_ROWS = 50_000
AUTHORITY_VIEW_MAX_PROJECTS = 32
AUTHORITY_VIEW_MAX_WORK_SECONDS = 5.0
AUTHORITY_VIEW_LOCK_WAIT_SECONDS = 0.25
AUTHORITY_VIEW_PUBLISH_SECONDS = 0.5
_AUTHORITY_VIEW_PROGRESS_OPS = 1000

_AUTHORITY_GENERATION_BUMP = ("UPDATE adr001_authority_control "
                              "SET generation=generation+1 WHERE id=1;")
_AUTHORITY_VIEW_TRIGGERS = (
    ("adr001_authority_gen_ai",
     "CREATE TRIGGER IF NOT EXISTS adr001_authority_gen_ai AFTER INSERT ON adr001_memory "
     f"WHEN NEW.layer='authoritative' BEGIN {_AUTHORITY_GENERATION_BUMP} END"),
    ("adr001_authority_gen_au",
     "CREATE TRIGGER IF NOT EXISTS adr001_authority_gen_au AFTER UPDATE ON adr001_memory "
     "WHEN OLD.layer='authoritative' OR NEW.layer='authoritative' "
     f"BEGIN {_AUTHORITY_GENERATION_BUMP} END"),
    ("adr001_authority_gen_ad",
     "CREATE TRIGGER IF NOT EXISTS adr001_authority_gen_ad AFTER DELETE ON adr001_memory "
     f"WHEN OLD.layer='authoritative' BEGIN {_AUTHORITY_GENERATION_BUMP} END"),
    ("adr001_authority_control_bd",
     "CREATE TRIGGER IF NOT EXISTS adr001_authority_control_bd BEFORE DELETE ON "
     "adr001_authority_control BEGIN "
     "SELECT RAISE(ABORT,'authority generation is permanent'); END"),
    ("adr001_authority_control_bu",
     "CREATE TRIGGER IF NOT EXISTS adr001_authority_control_bu BEFORE UPDATE ON "
     "adr001_authority_control WHEN NEW.generation < OLD.generation "
     "OR NEW.epoch IS NOT OLD.epoch OR NEW.id IS NOT OLD.id BEGIN "
     "SELECT RAISE(ABORT,'authority generation cannot rewind'); END"),
)
_AUTHORITY_VIEW_TRIGGER_SQL = [  # as sqlite_master stores them
    sql.replace("CREATE TRIGGER IF NOT EXISTS ", "CREATE TRIGGER ", 1)
    for _name, sql in _AUTHORITY_VIEW_TRIGGERS]
_AUTHORITY_VIEW_BINDING_FIELDS = ("consumer_path", "consumer_sha256", "consumer_commit",
                                  "runtime_src", "runtime_commit")


class AuthorityViewCorrupt(ValueError):
    """A selected, current and compatible view failed its integrity check.

    The reader fails closed with this instead of decoding unverified bytes.
    """


class _AuthorityViewDiscard(Exception):
    """One refresh attempt is abandoned whole; ``reason`` says why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _authority_view_triggers_intact(db: sqlite3.Connection) -> bool:
    """Whether all five invalidation/guard triggers exist with this exact SQL."""
    names = [name for name, _sql in _AUTHORITY_VIEW_TRIGGERS]
    stored = dict(db.execute(
        "SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name IN ("
        + ",".join("?" for _ in names) + ")", names).fetchall())
    return [stored.get(name) for name in names] == _AUTHORITY_VIEW_TRIGGER_SQL


def _install_authority_view(db: sqlite3.Connection) -> None:
    """Additive schema plus DB-enforced invalidation; idempotent.

    Every authoritative insert, update (any column, either side of a scope or
    layer move) and delete advances one shared generation inside the writer's
    own transaction, so old and bypass writers need no new API. Fast
    selection and refresh start disabled (``enabled=0``) and unbound.

    Detection precedes repair, in one write transaction: if an existing
    control row finds any trigger missing or altered, source writes may have
    committed without advancing the generation. The repair then mints a new
    epoch, advances the generation, disables and unbinds, so no publication
    or in-flight rebuild from before the repair can ever be selected (#1228).
    """
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE IF NOT EXISTS adr001_authority_control ("
               "id INTEGER PRIMARY KEY CHECK (id=1), epoch TEXT NOT NULL, "
               "generation INTEGER NOT NULL, enabled INTEGER NOT NULL DEFAULT 0, "
               "binding TEXT NULL)")
    created = db.execute(
        "INSERT OR IGNORE INTO adr001_authority_control(id,epoch,generation,enabled) "
        "VALUES (1,?,0,0)", (uuid.uuid4().hex,)).rowcount == 1
    db.execute("CREATE TABLE IF NOT EXISTS adr001_authority_view ("
               "project TEXT PRIMARY KEY, epoch TEXT NOT NULL, generation INTEGER NOT NULL, "
               "manifest TEXT NOT NULL, payload BLOB NOT NULL)")
    if not _authority_view_triggers_intact(db):
        for name, _sql in _AUTHORITY_VIEW_TRIGGERS:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")
        if not created:
            logger.warning("authority view invalidation coverage was broken; "
                           "rotating epoch and disabling the view")
            db.execute("UPDATE adr001_authority_control SET epoch=?, "
                       "generation=generation+1, enabled=0, binding=NULL WHERE id=1",
                       (uuid.uuid4().hex,))
    for _name, sql in _AUTHORITY_VIEW_TRIGGERS:
        db.execute(sql)


def _authority_view_schema(db: sqlite3.Connection) -> Optional[str]:
    """Schema/revision capability of this snapshot, or None if invalidation
    is unverified.

    Covers the source table's declared SQL and full column definitions,
    the applied migrations, and the exact invalidation triggers.
    """
    if not _authority_view_triggers_intact(db):
        return None
    table = db.execute("SELECT sql FROM sqlite_master WHERE type='table' "
                       "AND name='adr001_memory'").fetchone()
    columns = sorted(list(row) for row in db.execute("PRAGMA table_info(adr001_memory)"))
    migrations = []
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                  "AND name='adr001_migrations'").fetchone():
        migrations = sorted(row[0] for row in db.execute("SELECT name FROM adr001_migrations"))
    return hashlib.sha256(json.dumps(
        [table[0] if table else None, columns, migrations, _AUTHORITY_VIEW_TRIGGER_SQL],
        default=str).encode()).hexdigest()


def _authority_view_query(project: str) -> dict:
    return {"layers": ["authoritative"], "scope": _canonical_scope_json(MemoryScope(project=project)),
            "query": "", "exact_key": ""}


def _authority_value_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _authority_view_encode(records: list[MemoryRecord]) -> bytes:
    return json.dumps([[r.layer, r.key, r.value, asdict(r.scope), r.version] for r in records],
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _authority_view_decode(payload: bytes) -> list[MemoryRecord]:
    return [MemoryRecord(layer, key, value, MemoryScope(**scope), version)
            for layer, key, value, scope, version in json.loads(payload.decode())]


def _authority_view_complete(db: sqlite3.Connection, project: str,
                             records: list[MemoryRecord]) -> None:
    """Producer completeness check, in the producer's snapshot.

    A count/digest manifest proves bytes, not completeness. So rescan every
    authoritative row independently of the canonical query and require the
    effective rows that apply to ``project`` to equal ``records`` exactly,
    in canonical order. An omitted correction fails here.
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
    optional = [name if name in columns else "NULL" for name in ("superseded_by", "invalidated_at")]
    scope = MemoryScope(project=project)
    expected: dict[tuple, int] = {}
    scanned = 0
    for key, value, scope_json, version, superseded_by, invalidated_at in db.execute(
            "SELECT key,value,scope,version," + ",".join(optional)
            + " FROM adr001_memory WHERE layer='authoritative'"):
        scanned += 1
        if scanned > AUTHORITY_VIEW_MAX_SOURCE_ROWS:
            raise _AuthorityViewDiscard("source_rows")
        if superseded_by is not None or invalidated_at is not None:
            continue
        stored = json.loads(value)
        record_scope = _scope_from_json(scope_json)
        if _value_retired(stored) or not _scope_applies(record_scope, scope):
            continue
        identity = (_logical_revision_key(key), _canonical_scope_json(record_scope),
                    version, _authority_value_digest(stored))
        expected[identity] = expected.get(identity, 0) + 1
    produced: dict[tuple, int] = {}
    for record in records:
        identity = (record.key, _canonical_scope_json(record.scope), record.version,
                    _authority_value_digest(record.value))
        produced[identity] = produced.get(identity, 0) + 1
    if produced != expected or any(record.layer != "authoritative" for record in records):
        raise _AuthorityViewDiscard("incomplete")
    if sorted(records, key=lambda record: _retrieval_rank(record, set())) != records:
        raise _AuthorityViewDiscard("order")


def _deadline_handler(deadline: float):
    return lambda: 1 if time.monotonic() > deadline else 0


def _code_names(code) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if inspect.iscode(const):
            names |= _code_names(const)
    return names


def _canonical_repr(value) -> str:
    """repr that is stable across processes: set order follows PYTHONHASHSEED."""
    if isinstance(value, frozenset):
        return "frozenset(" + repr(sorted(_canonical_repr(item) for item in value)) + ")"
    if isinstance(value, tuple):
        return "(" + ",".join(_canonical_repr(item) for item in value) + ",)"
    return repr(value)


def _source_closure(roots) -> str:
    """sha256 over the source of ``roots`` and everything they reach.

    Walks every global name a function's code (nested lambdas included)
    references: agent_crew functions and classes contribute their source,
    immutable constants their repr, and names of SQLiteMemoryStorage methods the
    method's source. A change anywhere in that closure changes the digest.
    Empty if any source is unreadable.
    """
    parts: dict[str, str] = {}
    stack = list(roots)
    try:
        while stack:
            obj = inspect.unwrap(getattr(obj := stack.pop(), "__func__", obj))
            label = f"{obj.__module__}.{obj.__qualname__}"
            if label in parts:
                continue
            if obj is SQLiteMemoryStorage:
                parts[label] = "class"  # its methods are reached by name below
                continue
            parts[label] = inspect.getsource(obj)
            if inspect.isclass(obj):
                continue
            scope = obj.__globals__
            for name in sorted(_code_names(obj.__code__)):
                if name in scope:
                    value = scope[name]
                    if inspect.isfunction(value) or inspect.isclass(value):
                        if getattr(value, "__module__", "").startswith("agent_crew"):
                            stack.append(value)
                    elif isinstance(value, functools._lru_cache_wrapper):
                        stack.append(value)
                    elif isinstance(value, (str, int, float, bool, tuple, frozenset,
                                            type(None), re.Pattern)):
                        # Immutable constants only: a mutable global (a log
                        # dedup set) is runtime state, not build identity.
                        parts[f"{obj.__module__}:{name}"] = _canonical_repr(value)
                method = SQLiteMemoryStorage.__dict__.get(name)
                if method is not None and inspect.isfunction(
                        getattr(method, "__func__", method)):
                    stack.append(method)
    except (OSError, TypeError):
        return ""
    return hashlib.sha256(json.dumps(sorted(parts.items())).encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def _authority_view_identity() -> dict:
    """Build identity carried in every manifest; empty if the source is unreadable.

    ``runtime_build`` is the dependency closure of the canonical reader and
    resolver; ``producer_build`` that of the producer, publisher and reader.
    """
    from .memory import same_memory_project
    storage = SQLiteMemoryStorage
    runtime_build = _source_closure((
        effective_owner_statements, storage.retrieve, storage._retrieve_snapshot,
        same_memory_project))
    producer_build = _source_closure((
        _install_authority_view, _authority_view_schema, storage.set_authority_view_enabled,
        storage.refresh_authority_view, storage._authority_view_build,
        storage._authority_view_publish, storage._authority_view_write,
        storage._authority_view_select, storage.authority_view_records))
    if not runtime_build or not producer_build:
        return {}
    return {"format": AUTHORITY_VIEW_FORMAT, "runtime": AUTHORITY_VIEW_RUNTIME,
            "runtime_build": runtime_build, "producer_build": producer_build,
            "resolver_version": AUTHORITY_VIEW_RESOLVER_VERSION}


def _authority_view_bound(binding: Optional[str], schema: str) -> bool:
    """Whether the owner-supplied binding names this runtime, producer and schema."""
    identity = _authority_view_identity()
    try:
        bound = json.loads(binding) if binding else None
    except ValueError:
        return False
    return (bool(identity) and isinstance(bound, dict)
            and bound.get("runtime_build") == identity["runtime_build"]
            and bound.get("producer_build") == identity["producer_build"]
            and bound.get("schema") == schema)


def _authority_view_manifest_identity(project: str, schema: str) -> dict:
    identity = _authority_view_identity()
    if not identity:
        return {}
    return {**identity, "schema": schema, "project": project,
            "query": _authority_view_query(project)}


class SQLiteMemoryStorage:
    """Local-first POC; callers depend only on :class:`MemoryStorage`."""
    def __init__(self, path: str, *, busy_timeout_seconds: float = 5.0):
        self.path = path
        self._busy_timeout_seconds = busy_timeout_seconds
        with closing(sqlite3.connect(path, timeout=busy_timeout_seconds)) as db:
            db.create_function("adr001_logical_key", 1, _logical_revision_key, deterministic=True)
            db.execute("CREATE TABLE IF NOT EXISTS adr001_memory (layer TEXT,key TEXT,value TEXT,scope TEXT,version INTEGER,created REAL, incarnation TEXT NULL, PRIMARY KEY(layer,key,scope))")
            db.execute("CREATE INDEX IF NOT EXISTS idx_adr001_shadow_project_created "
                       "ON adr001_memory(COALESCE(json_extract(scope,'$.project'),''), created DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_adr001_shadow_project_pr "
                       "ON adr001_memory(COALESCE(json_extract(scope,'$.project'),''), "
                       "json_extract(value,'$.pr_number'), created DESC)")
            db.execute("CREATE TABLE IF NOT EXISTS adr001_migrations (name TEXT PRIMARY KEY)")
            self._run_migration_once(db, "generation_zero_v1",
                                     self._migrate_legacy_generation_zero)
            if "incarnation" not in {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}:
                db.execute("ALTER TABLE adr001_memory ADD COLUMN incarnation TEXT NULL")
            self._revision_columns = {"superseded_by", "invalidated_at"} <= {
                row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
            _install_authority_view(db)
            db.commit()

    @classmethod
    def existing(cls, path: str, *, busy_timeout_seconds: float = 5.0) -> "SQLiteMemoryStorage":
        """Use a provisioned shadow DB without running schema migration on POST."""
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        instance = cls.__new__(cls)
        instance.path = path
        instance._busy_timeout_seconds = busy_timeout_seconds
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True,
                                     timeout=busy_timeout_seconds)) as db:
            instance._revision_columns = {"superseded_by", "invalidated_at"} <= {
                row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
        return instance

    def has_active_task_decision(self, project: str, task_id: str) -> bool:
        """Find an exact predecessor key across its historical dispatch scopes.

        Attribution can gain a provider session after the decision is captured;
        its current scope is therefore not a reliable lookup scope.
        """
        key = f"task:{task_id}:decision"
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True,
                                     timeout=shadow_sqlite_timeout_seconds())) as db:
            rows = self._family_rows(db, key, layer="decision", project=project)
            return any(_scope_from_json(r[4]).task_id == task_id
                       and not _scope_from_json(r[4]).fleet for r in rows)

    @staticmethod
    def _run_migration_once(db: sqlite3.Connection, name: str, migrate) -> None:
        """Commit a migration and its shared marker atomically.

        The fast path only reads the tiny metadata table. Recheck under the
        writer lock so concurrent crew starts cannot both run the migration.
        The caller commits; closing an uncommitted connection rolls back.
        """
        query = "SELECT 1 FROM adr001_migrations WHERE name=?"
        if db.execute(query, (name,)).fetchone():
            return
        db.execute("BEGIN IMMEDIATE")
        if db.execute(query, (name,)).fetchone():
            return
        migrate(db)
        db.execute("INSERT INTO adr001_migrations(name) VALUES (?)", (name,))

    @staticmethod
    def _migrate_legacy_generation_zero(db: sqlite3.Connection) -> None:
        rows = db.execute("SELECT layer,key,value,scope,version,created FROM adr001_memory WHERE json_extract(scope, '$.context_generation') = 0").fetchall()
        for layer, key, value, legacy_scope, version, created in rows:
            scope = _canonical_scope_json(_scope_from_json(legacy_scope))
            existing = db.execute(
                "SELECT version FROM adr001_memory WHERE layer=? AND key=? AND scope=?",
                (layer, key, scope),
            ).fetchone()
            if existing is None:
                db.execute(
                    "UPDATE adr001_memory SET scope=? WHERE layer=? AND key=? AND scope=?",
                    (scope, layer, key, legacy_scope),
                )
            else:
                if version > existing[0]:
                    db.execute(
                        "UPDATE adr001_memory SET value=?,version=?,created=? WHERE layer=? AND key=? AND scope=?",
                        (value, version, created, layer, key, scope),
                    )
                db.execute(
                    "DELETE FROM adr001_memory WHERE layer=? AND key=? AND scope=?",
                    (layer, key, legacy_scope),
                )

    @staticmethod
    def _ensure_revision_columns(db: sqlite3.Connection) -> None:
        """Add the hybrid effectiveness columns only when a writer needs them."""
        columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
        if "superseded_by" not in columns:
            db.execute("ALTER TABLE adr001_memory ADD COLUMN superseded_by TEXT NULL")
        if "invalidated_at" not in columns:
            db.execute("ALTER TABLE adr001_memory ADD COLUMN invalidated_at REAL NULL")
        if "incarnation" not in columns:
            db.execute("ALTER TABLE adr001_memory ADD COLUMN incarnation TEXT NULL")

    @staticmethod
    def _family_meta(db) -> tuple[list[str], bool]:
        """Per-connection schema facts for ``_family_rows``; hoist it out of loops."""
        if not db.execute("SELECT 1 FROM pragma_function_list WHERE name='adr001_logical_key'").fetchone():
            db.create_function("adr001_logical_key", 1, _logical_revision_key, deterministic=True)
        columns = {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}
        indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='index' "
                             "AND name='idx_adr001_family_v1'").fetchone() is not None
        optional = [name if name in columns else "NULL" for name in
                    ("superseded_by", "invalidated_at", "incarnation")]
        return optional, indexed

    @staticmethod
    def _family_rows(db, key: str, *, layer: str = "", scope: str = "",
                     project: Optional[str] = None, effective: bool = True,
                     meta: Optional[tuple[list[str], bool]] = None):
        """Complete family probe, with no LIMIT and exact logical membership.

        Returned columns: rowid,key,value,version,scope,superseded_by,
        invalidated_at,incarnation,layer. Legacy schemas remain readable.
        ``meta`` is ``_family_meta(db)`` from the same connection, if the
        caller probes many families.
        """
        optional, indexed = meta if meta is not None else SQLiteMemoryStorage._family_meta(db)
        clause, params = _family_sql(key, indexed=indexed)
        args = list(params)
        if layer:
            clause += " AND layer=?"
            args.append(layer)
        if scope:
            clause += " AND scope=?"
            args.append(scope)
        if project is not None:
            clause += " AND COALESCE(json_extract(scope,'$.project'),'')=?"
            args.append(project)
        rows = []
        for row in db.execute(
                "SELECT rowid,key,value,version,scope," + ",".join(optional)
                + ",layer FROM adr001_memory WHERE " + clause, args):
            if _logical_revision_key(row[1]) != key:
                continue
            if effective and (row[5] is not None or row[6] is not None
                              or _value_retired(json.loads(row[2]))):
                continue
            rows.append(row)
        if effective:
            _assert_unambiguous([MemoryRecord(r[8], key, json.loads(r[2]),
                                              _scope_from_json(r[4]), r[3]) for r in rows])
        return rows

    @staticmethod
    def _revision_head(db: sqlite3.Connection, layer: str, key: str,
                       project: str, scope: str = "", *,
                       revision_columns: bool = True) -> Optional[tuple]:
        if _logical_revision_key(key) != key:
            raise ValueError("writers require a logical key")
        family_scope = "" if layer in {"decision", "episodic", "failure_pattern"} else scope
        rows = SQLiteMemoryStorage._family_rows(
            db, key, layer=layer, scope=family_scope,
            project=None if family_scope else project)
        if rows:
            return rows[0][:6]
        # Retired history is needed for version ordering and revival, never
        # returned as an effective authority head.
        history = SQLiteMemoryStorage._family_rows(
            db, key, layer=layer, scope=family_scope,
            project=None if family_scope else project, effective=False)
        return max(history, key=lambda r: (r[3], r[0]))[:6] if history else None

    @staticmethod
    def _resolve_effective_head(
        db: sqlite3.Connection, layer: str, key: str, scope: MemoryScope,
        expected_version: Optional[int] = None, *,
        columns: Optional[set[str]] = None,
    ) -> EffectiveHead:
        """Resolve one exact effective family; ambiguity is a typed refusal."""
        logical_key = _logical_revision_key(key)
        derived = layer in {"decision", "episodic", "failure_pattern"}
        rows = SQLiteMemoryStorage._family_rows(
            db, logical_key, layer=layer,
            scope="" if derived else _canonical_scope_json(scope),
            project=scope.project if derived else None)
        if not rows:
            raise EffectiveHeadMismatch(f"{layer}:{key}: no effective head")
        row = rows[0]
        if (row[4] != _canonical_scope_json(scope)
                or (key != logical_key and key != row[1])
                or (expected_version is not None and row[3] != expected_version)):
            raise EffectiveHeadMismatch(f"{layer}:{key}: effective head changed")
        return EffectiveHead(row[0], row[1], json.loads(row[2]), row[3], row[7], row[4])

    @staticmethod
    def _append_revision(db: sqlite3.Connection, record: MemoryRecord,
                         scope: str, *, project_wide: bool = False,
                         allow_natural_revival: bool = False) -> None:
        head = SQLiteMemoryStorage._revision_head(
            db, record.layer, record.key, record.scope.project,
            "" if project_wide else scope)
        value = json.dumps(record.value)
        incarnation = None
        if record.layer in {"procedural", "decision"} and not record.key.startswith(
                ("adr_rule:", "owner_principle:")):
            incarnation = str(uuid.uuid4())
            if head and not head[5] and not _value_retired(json.loads(head[2])):
                prior = db.execute("SELECT incarnation,invalidated_at FROM adr001_memory WHERE rowid=?",
                                   (head[0],)).fetchone()
                if prior[1] is None:
                    incarnation = prior[0]
        if head is None:
            _refuse_receipt_change(None, record)
            db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created,incarnation) "
                       "VALUES (?,?,?,?,?,?,?)",
                       (record.layer, record.key, value, scope, record.version, time.time(), incarnation))
            return
        naturally_retired = bool(head[5] and _logical_revision_key(head[5]) != record.key)
        if naturally_retired and not allow_natural_revival:
            # A different natural key superseded this one. A later write to
            # the retired identity must not retire or replace its successor.
            return
        if not naturally_retired and json.loads(head[2]) == record.value and head[4] == scope:
            return
        if not project_wide and record.version <= head[3]:
            return
        _refuse_receipt_change(json.loads(head[2]), record)
        version = max(record.version, head[3] + 1)
        new_key = f"{record.key}@v{version}-{uuid.uuid4().hex}"
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created,incarnation) "
                   "VALUES (?,?,?,?,?,?,?)",
                   (record.layer, new_key, value, scope, version, time.time(), incarnation))
        if project_wide:
            updated = db.execute("UPDATE adr001_memory SET superseded_by=? "
                                 "WHERE rowid=? AND superseded_by IS NULL",
                                 (new_key, head[0])).rowcount
        else:
            updated = db.execute("UPDATE adr001_memory SET superseded_by=? "
                                 "WHERE rowid=? AND superseded_by IS NULL",
                                 (new_key, head[0])).rowcount
        if updated < 1 and not (naturally_retired and allow_natural_revival):
            raise ValueError("memory revision changed concurrently")

    def put(self, record: MemoryRecord) -> None:
        if record.layer not in LAYERS: raise ValueError("unknown memory layer")
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN IMMEDIATE")
            self._ensure_revision_columns(db)
            scope = _canonical_scope_json(record.scope)
            if record.layer == "authoritative" and record.key.startswith("owner:"):
                # Owner source records are immutable even when a caller supplies
                # a higher version. A correction has its own message identity.
                previous = db.execute(
                    "SELECT value FROM adr001_memory WHERE layer=? AND key=? AND scope=?",
                    (record.layer, record.key, scope),
                ).fetchone()
                if previous:
                    if json.loads(previous[0]) != record.value:
                        raise ValueError("owner statement is immutable")
                    return
            self._append_revision(db, record, scope)
            db.commit()
            self._revision_columns = True
        if record.layer == "authoritative":
            self._after_authority_write()

    def writer(self, writer_id: str) -> MemoryWriter:
        """Bind ``writer_id``'s registry entry; the registry is re-read on every call.

        Mistake-proofing, not authentication; see :class:`MemoryWriter`.
        """
        project, key_prefixes, layers = _load_writer_entry(writer_id)
        return MemoryWriter(self, writer_id, project, key_prefixes, layers)

    def put_if_absent(self, record: MemoryRecord) -> str:
        """Insert an immutable identity, reporting retries and conflicts."""
        result = self.put_many([record])
        if result["conflicts"]:
            return "CONFLICT"
        return "INSERTED" if result["inserted"] else "EXISTS"

    def put_many(self, records: list[MemoryRecord]) -> dict:
        """Insert one project's records atomically, without revisions or pruning.

        Conflicts roll back every insertion; ``inserted`` counts committed rows.
        ``exists`` counts matching heads encountered, including earlier batch rows.
        """
        result = {"inserted": 0, "exists": 0, "conflicts": []}
        if not records:
            return result
        project = records[0].scope.project
        if any(record.scope.project != project for record in records):
            raise ValueError("memory batch requires one project")
        if any(record.layer not in LAYERS for record in records):
            raise ValueError("unknown memory layer")
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout_seconds)) as db:
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
            if "incarnation" not in columns:
                db.execute("ALTER TABLE adr001_memory ADD COLUMN incarnation TEXT NULL")
            # Another writer may have enabled revisions since construction.
            revision_columns = {"superseded_by", "invalidated_at"} <= {
                row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
            for record in records:
                scope = _canonical_scope_json(record.scope)
                head = self._revision_head(db, record.layer, record.key, project,
                                           scope, revision_columns=revision_columns)
                value = json.dumps(record.value, sort_keys=True)
                if head is not None:
                    if head[4] == scope and json.dumps(json.loads(head[2]), sort_keys=True) == value:
                        result["exists"] += 1
                    else:
                        _refuse_receipt_change(json.loads(head[2]), record)
                        result["conflicts"].append(record.key)
                    continue
                _refuse_receipt_change(None, record)
                incarnation = (str(uuid.uuid4()) if record.layer in {"procedural", "decision"}
                               and not record.key.startswith(("adr_rule:", "owner_principle:")) else None)
                db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created,incarnation) "
                           "VALUES (?,?,?,?,?,?,?)",
                           (record.layer, record.key, value, scope, record.version, time.time(), incarnation))
                result["inserted"] += 1
            if result["conflicts"]:
                db.rollback()
                result["inserted"] = 0
            else:
                db.commit()
        if result["inserted"] and any(r.layer == "authoritative" for r in records):
            self._after_authority_write()
        return result

    def put_many_shadow(self, records: list[MemoryRecord], *, retire_keys: tuple[str, ...] = (),
                        max_rows_per_project: int = SHADOW_RETENTION_ROWS_PER_PROJECT,
                        allow_natural_revival: bool = False) -> None:
        """Batch derived evidence in one bounded transaction, pruning old captures."""
        if not records:
            return
        project = records[0].scope.project
        if not project or any(r.scope.project != project or r.layer not in {
                "episodic", "decision", "failure_pattern"} for r in records):
            raise ValueError("shadow batch requires one project and derived layers")
        with closing(sqlite3.connect(self.path, timeout=shadow_sqlite_timeout_seconds(capture=True))) as db:
            db.execute("BEGIN IMMEDIATE")
            self._ensure_revision_columns(db)
            for record in records:
                scope = _canonical_scope_json(record.scope)
                self._append_revision(db, record, scope, project_wide=True,
                                      allow_natural_revival=allow_natural_revival)
            for key in retire_keys:
                head = self._revision_head(db, "failure_pattern", key, project)
                if head:
                    db.execute("UPDATE adr001_memory SET invalidated_at=? "
                               "WHERE rowid=? AND invalidated_at IS NULL",
                               (time.time(), head[0]))
            # Count effective evidence separately from history. When an
            # effective head ages out, remove its entire revision family so
            # no retained predecessor points to a deleted head.
            evicted = db.execute("""SELECT layer,key FROM adr001_memory
                WHERE layer IN ('episodic','decision','failure_pattern')
                  AND json_extract(scope, '$.project')=?
                  AND (key GLOB 'task:*' OR key GLOB 'episode:*')
                  AND superseded_by IS NULL AND invalidated_at IS NULL
                ORDER BY created DESC,rowid DESC LIMIT ? OFFSET ?""",
                (project, SHADOW_PRUNE_BATCH_ROWS, max_rows_per_project)).fetchall()
            for layer, key in evicted:
                logical_key = _logical_revision_key(key)
                history = self._family_rows(db, logical_key, layer=layer,
                                            project=project, effective=False)
                db.executemany("DELETE FROM adr001_memory WHERE rowid=?",
                               [(r[0],) for r in history])
            db.execute("""DELETE FROM adr001_memory WHERE rowid IN (
                SELECT rowid FROM adr001_memory
                WHERE layer IN ('episodic','decision','failure_pattern')
                  AND json_extract(scope, '$.project')=?
                  AND (key GLOB 'task:*' OR key GLOB 'episode:*')
                  AND (superseded_by IS NOT NULL OR invalidated_at IS NOT NULL)
                ORDER BY created DESC,rowid DESC LIMIT ? OFFSET ?)""",
                (project, SHADOW_PRUNE_BATCH_ROWS, max_rows_per_project))
            db.commit()
            self._revision_columns = True

    def retrieve_layer_ranked(self, scope: MemoryScope, layer: str, query: str,
                              k: int, byte_budget: int) -> dict:
        """Read episodic or procedural evidence, ranking the entire FTS history.

        Bytes count UTF-8 JSON records (asdict, sorted keys, ensure_ascii=False).
        Non-authoritative results are a ranked prefix within both output bounds.
        Authority is rejected without database access; callers must use
        effective_owner_statements for complete binding owner authority.
        Non-FTS reads use the existing shadow row bound; larger sets are
        UNKNOWN(budget).
        The shadow read timeout bounds SQLite work and Python filtering alike.
        """
        if layer not in {"episodic", "procedural", "authoritative"}:
            return {"status": "UNKNOWN", "reason": "UNSUPPORTED_LAYER",
                    "rows": [], "bytes": 0, "truncated": False}
        if k < 0 or byte_budget < 0:
            raise ValueError("row and byte budgets must be nonnegative")
        if layer == "authoritative":
            return {"status": "UNKNOWN",
                    "reason": "AUTHORITY_VIA_EFFECTIVE_OWNER_STATEMENTS",
                    "rows": [], "bytes": 0, "truncated": False}
        timeout = shadow_sqlite_timeout_seconds()
        deadline = time.monotonic() + timeout

        def check_deadline():
            if time.monotonic() >= deadline:
                raise TimeoutError("deadline")

        def unknown(reason):
            return {"status": "UNKNOWN", "reason": reason, "rows": [],
                    "bytes": 0, "truncated": False}

        try:
            uri = Path(self.path).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db:
                db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                columns = {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}
                clauses, params = ["m.layer=?"], [layer]
                for column in ("invalidated_at", "superseded_by"):
                    if column in columns:
                        clauses.append(f"m.{column} IS NULL")
                # Coarse scope filter before ranking; Python is the final authority.
                clauses.append(
                    "((COALESCE(json_extract(m.scope,'$.project'),'')=? AND "
                    "COALESCE(json_extract(m.scope,'$.fleet'),'')=?) OR "
                    "(COALESCE(json_extract(m.scope,'$.project'),'')='' AND "
                    "COALESCE(json_extract(m.scope,'$.fleet'),'')<>''))")
                params.extend((scope.project, scope.fleet))
                fts = db.execute(
                    "SELECT sql FROM sqlite_master WHERE name='adr001_fts'").fetchone()
                terms = re.findall(r"\w+", query)
                use_match = bool(fts and terms)
                bounded = not fts
                sql = "SELECT m.layer,m.key,m.value,m.scope,m.version FROM adr001_memory m "
                rank = "bm25(adr001_fts)"
                if use_match:
                    sql += "JOIN adr001_fts ON adr001_fts.rowid=m.rowid "
                    clauses.append("adr001_fts MATCH ?")
                    match = " OR ".join('"' + term + '"' for term in terms)
                    # Zeroing the layer column also zeroes query terms that hit
                    # it, so only provably order-identical queries go first.
                    if _layer_first_fts_safe(fts[0], layer, query, terms):
                        # Intersect postings before joining other layers; the
                        # layer predicate must not contribute to relevance.
                        quoted_layer = layer.replace('"', '""')
                        match = f'layer:"{quoted_layer}" AND ({match})'
                        rank = "bm25(adr001_fts, 0.0, 1.0, 1.0)"
                    params.append(match)
                sql += "WHERE " + " AND ".join(clauses)
                sql += (f" ORDER BY {rank},m.key,m.rowid"
                        if use_match else " ORDER BY m.key,m.rowid")
                if bounded:
                    sql += " LIMIT ?"
                    params.append(SHADOW_RETRIEVAL_MAX_ROWS + 1)
                cursor = db.execute(sql, params)

                def records():
                    for index, row in enumerate(cursor):
                        check_deadline()
                        if bounded and index >= SHADOW_RETRIEVAL_MAX_ROWS:
                            raise OverflowError("budget")
                        record = MemoryRecord(row[0], _logical_revision_key(row[1]),
                                              json.loads(row[2]), _scope_from_json(row[3]), row[4])
                        if not isinstance(record.value, dict):
                            raise ValueError("memory value must be an object")
                        if (_scope_applies(record.scope, scope, strict=False)
                                and not record.value.get("invalidated_at")
                                and not record.value.get("superseded_at")
                                and not record.value.get("superseded")
                                and procedural_row_servable(layer, record.value, key=record.key)):
                            self._family_rows(db, record.key, layer=record.layer)
                            yield record

                candidates = records()
                if not fts:
                    candidates = sorted(candidates, key=lambda r: _retrieval_rank(
                        r, set(query.lower().replace("-", " ").split())))
                rows, used, truncated = [], 0, False
                for record in candidates:
                    check_deadline()
                    size = len(json.dumps(asdict(record), ensure_ascii=False,
                                          sort_keys=True).encode("utf-8"))
                    if len(rows) >= k or used + size > byte_budget:
                        truncated = True
                        break
                    rows.append(record)
                    used += size
                check_deadline()
                return {"status": "AVAILABLE", "reason": "", "rows": rows,
                        "bytes": used, "truncated": truncated}
        except OverflowError:
            return unknown("budget")
        except TimeoutError:
            return unknown("deadline")
        except (sqlite3.Error, ValueError, TypeError, OSError) as exc:
            return unknown("deadline" if time.monotonic() >= deadline
                           else f"read_error:{type(exc).__name__}")

    def retrieve(self, scope: MemoryScope, query: str = "", exact_key: str = "", *,
                 include_inactive_procedures: bool = False,
                 layers: Optional[set[str]] = None) -> list[MemoryRecord]:
        """Scoped effective rows.

        ``include_inactive_procedures`` is for the #716 lifecycle API only:
        reviewers read pending rows through it. Every active reader keeps the
        default, which drops procedural rows that are not servable.
        """
        if exact_key and _logical_revision_key(exact_key) != exact_key:
            return []
        with closing(sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return self._retrieve_snapshot(
                db, scope, query, exact_key,
                include_inactive_procedures=include_inactive_procedures, layers=layers)

    def _retrieve_snapshot(self, db: sqlite3.Connection, scope: MemoryScope,
                           query: str = "", exact_key: str = "", *,
                           include_inactive_procedures: bool = False,
                           layers: Optional[set[str]] = None) -> list[MemoryRecord]:
        """The canonical ``retrieve`` on a caller's connection and snapshot.

        The #1227 authority-view producer runs this inside the read-only
        snapshot in which it captured the authority generation.
        """
        fields = asdict(scope)
        clauses, params = [], []
        if layers is not None:
            clauses.append("layer IN (" + ",".join("?" for _ in layers) + ")")
            params.extend(sorted(layers))
        for name, value in fields.items():
            # A stored empty field is an ancestor; a nonempty one must agree.
            path = f"$.{name}"
            if name == "fleet":
                clauses.append("(json_extract(scope, ?) IS NULL OR json_extract(scope, ?) = '' "
                               "OR json_extract(scope, ?) = ? OR "
                               "(COALESCE(json_extract(scope,'$.project'),'')='' AND "
                               "COALESCE(json_extract(scope,'$.fleet'),'')<>''))")
                params.extend((path, path, path, value))
            elif name == "context_generation":
                clauses.append("(json_extract(scope, ?) IS NULL OR json_extract(scope, ?) = '' OR json_extract(scope, ?) = 0 OR json_extract(scope, ?) = ?)")
                params.extend((path, path, path, path, value))
            else:
                clauses.append("(json_extract(scope, ?) IS NULL OR json_extract(scope, ?) = '' OR json_extract(scope, ?) = ?)")
                params.extend((path, path, path, value))
        if exact_key:
            if _logical_revision_key(exact_key) != exact_key:
                return []
            predicate, arguments = _family_sql(exact_key)
            clauses.append(predicate)
            params.extend(arguments)
        columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
        if "invalidated_at" in columns:
            clauses.append("invalidated_at IS NULL")
        if "superseded_by" in columns:
            clauses.append("superseded_by IS NULL")
        rows = db.execute("SELECT layer,key,value,scope,version FROM adr001_memory WHERE " + " AND ".join(clauses), params).fetchall()
        meta = None
        probed = set()
        for layer, key, _value, _scope, _version in rows:
            family = (layer, _logical_revision_key(key))
            if (not exact_key or family[1] == exact_key) and family not in probed:
                probed.add(family)
                meta = meta or self._family_meta(db)
                self._family_rows(db, family[1], layer=layer, meta=meta)
        result = [
            MemoryRecord(r[0], _logical_revision_key(r[1]), json.loads(r[2]),
                         _scope_from_json(r[3]), r[4])
            for r in rows if not exact_key or _logical_revision_key(r[1]) == exact_key
        ]
        _assert_unambiguous([record for record in result
                             if _scope_applies(record.scope, scope)
                             and not _value_retired(record.value)])
        result = [record for record in result
                  if _scope_applies(record.scope, scope)
                  and not record.value.get("invalidated_at")
                  and not record.value.get("superseded_at")
                  and not record.value.get("superseded")
                  and (include_inactive_procedures
                       or procedural_row_servable(record.layer, record.value,
                                                  key=record.key))]
        _assert_unambiguous(result)
        terms = set(query.lower().replace('-', ' ').split())
        return sorted(result, key=lambda record: _retrieval_rank(record, terms))

    def compare_and_set(self, writes) -> bool:
        """Replace each record only if its stored version still equals the expected one.

        All writes commit in one transaction or none do, so a transition that
        touches two rows (supersession) cannot leave half of itself behind. A
        concurrent writer that got there first makes this return False.

        ``writes`` is a list of ``(record, expected_version)`` or a callable
        returning one; a callable is invoked once, under the write lock.

        #716: a generic write; it never adopts. A receipted row is refused
        any change and a new receipt is refused (`_refuse_receipt_change`).
        """
        if callable(writes):
            build = writes
            return self._compare_and_set(lambda _read: build(), _refuse_receipt_change)
        return self._compare_and_set(writes, _refuse_receipt_change)

    def _compare_and_set(self, writes, rule) -> bool:
        """`compare_and_set` with the receipt ``rule`` checked against each prior row.

        Every read and update resolves the effective logical row via
        ``_resolve_effective_head`` inside the same ``BEGIN IMMEDIATE``
        transaction (#1170). Superseded, invalidated, missing or stale targets
        raise ``EffectiveHeadMismatch`` (``EFFECTIVE_HEAD_MISMATCH``), which
        rolls back the transaction and surfaces as ``False`` to callers.

        A callable ``writes`` gets ``read(record, expected_version)`` for the
        effective stored prior values under the lock and may return None to
        give up.
        """
        if not callable(writes) and not writes:
            return True
        written_layers: set[str] = set()
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout_seconds)) as db:
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
            has_superseded = "superseded_by" in columns
            has_invalidated = "invalidated_at" in columns

            def read(record: MemoryRecord, expected: int):
                try:
                    _rowid, _key, value, _version = self._resolve_effective_head(
                        db, record.layer, record.key, record.scope, expected,
                        columns=columns,
                    )
                except EffectiveHeadMismatch:
                    return None
                return value

            try:
                if callable(writes):
                    writes = writes(read)
                    if writes is None:
                        db.rollback()
                        return False
                where = "WHERE rowid=? AND version=?"
                if has_superseded:
                    where += " AND superseded_by IS NULL"
                if has_invalidated:
                    where += " AND invalidated_at IS NULL"
                for record, expected in writes:
                    if record.layer not in LAYERS:
                        raise ValueError("unknown memory layer")
                    head_rowid, _head_key, prior, _head_version = (
                        self._resolve_effective_head(
                            db, record.layer, record.key, record.scope, expected,
                            columns=columns,
                        )
                    )
                    rule(prior, record)
                    changed = db.execute(
                        f"UPDATE adr001_memory SET value=?,version=?,created=? {where}",
                        (json.dumps(record.value), record.version, time.time(),
                         head_rowid, expected),
                    ).rowcount
                    if changed != 1:
                        raise EffectiveHeadMismatch(
                            f"{record.layer}:{record.key}: effective head changed concurrently")
                    written_layers.add(record.layer)
            except EffectiveHeadMismatch:
                db.rollback()
                return False
            except BaseException:
                db.rollback()
                raise
            db.commit()
        if "authoritative" in written_layers:
            self._after_authority_write()
        return True

    # -- #1227 authority read view ------------------------------------------

    def set_authority_view_enabled(self, enabled: bool,
                                   binding: Optional[dict] = None) -> None:
        """Enable, or roll back, fast selection and refresh under the publication lock.

        Enabling requires the owner's ``binding``: the measured consumer
        source path, content sha256 and commit plus the runtime source path
        and commit it runs (_AUTHORITY_VIEW_BINDING_FIELDS). This build's
        runtime/producer identity and the DB's schema capability are recorded
        with it. Until then the view is UNBOUND and never selected. Disabling
        clears the binding. The generation advances either way, so no earlier
        publication can be selected again and an in-flight attempt is
        rejected at publication.
        """
        record = None
        if enabled:
            identity = _authority_view_identity()
            if not identity:
                raise ValueError("authority view build identity unavailable")
            if (not isinstance(binding, dict)
                    or any(not isinstance(binding.get(name), str) or not binding[name]
                           for name in _AUTHORITY_VIEW_BINDING_FIELDS)
                    or not re.fullmatch(r"[0-9a-f]{64}", binding["consumer_sha256"])):
                raise ValueError("authority view binding requires "
                                 + ", ".join(_AUTHORITY_VIEW_BINDING_FIELDS))
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout_seconds)) as db:
            db.execute("BEGIN IMMEDIATE")
            _install_authority_view(db)
            if enabled:
                record = json.dumps({
                    **{name: binding[name] for name in _AUTHORITY_VIEW_BINDING_FIELDS},
                    "runtime_build": identity["runtime_build"],
                    "producer_build": identity["producer_build"],
                    "schema": _authority_view_schema(db), "bound_at": time.time()},
                    sort_keys=True)
            db.execute("UPDATE adr001_authority_control SET enabled=?, binding=?, "
                       "generation=generation+1 WHERE id=1", (1 if enabled else 0, record))
            db.commit()

    def _after_authority_write(self) -> None:
        """One coalesced post-commit refresh of registered views.

        Runs after the source transaction committed; never changes its outcome.
        """
        try:
            uri = Path(self.path).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True,
                                         timeout=AUTHORITY_VIEW_LOCK_WAIT_SECONDS)) as db:
                if db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN "
                              "('adr001_authority_control','adr001_authority_view')"
                              ).fetchone()[0] != 2:
                    return
                if db.execute("SELECT enabled FROM adr001_authority_control WHERE id=1"
                              ).fetchone() != (1,):
                    return
                projects = [row[0] for row in db.execute(
                    "SELECT project FROM adr001_authority_view ORDER BY project LIMIT ?",
                    (AUTHORITY_VIEW_MAX_PROJECTS + 1,))]
            if projects:
                outcome = self.refresh_authority_view(projects)
                if outcome["status"] != "published":
                    logger.info("authority view not refreshed: %s", outcome["reason"])
        except Exception:  # noqa: BLE001 - optional maintenance after a committed write
            logger.warning("authority view refresh failed", exc_info=True)

    def refresh_authority_view(self, projects) -> dict:
        """One bounded attempt to publish ``projects``' views at one generation.

        Explicit maintenance, never part of a serving read. Any refusal or
        ceiling discards the whole attempt with no partial publication and
        no retry; the source is never touched.
        """
        projects = sorted({project for project in projects if project})
        outcome = {"status": "discarded", "reason": "", "projects": projects,
                   "generation": None}
        deadline = time.monotonic() + AUTHORITY_VIEW_MAX_WORK_SECONDS
        try:
            if not projects:
                raise _AuthorityViewDiscard("no_projects")
            if len(projects) > AUTHORITY_VIEW_MAX_PROJECTS:
                raise _AuthorityViewDiscard("projects")
            epoch, generation, schema, built = self._authority_view_build(projects, deadline)
            outcome["generation"] = generation
            entries = []
            for project in projects:
                identity = _authority_view_manifest_identity(project, schema)
                if not identity:
                    raise _AuthorityViewDiscard("build_identity")
                try:
                    payload = _authority_view_encode(built[project])
                except Exception as exc:  # noqa: BLE001 - discard, never partially publish
                    raise _AuthorityViewDiscard(f"serialization: {type(exc).__name__}")
                if len(payload) > AUTHORITY_VIEW_MAX_BYTES:
                    raise _AuthorityViewDiscard("bytes")
                manifest = {**identity, "epoch": epoch, "generation": generation,
                            "rows": len(built[project]), "bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()}
                entries.append((project, json.dumps(manifest, sort_keys=True), payload))
                if time.monotonic() > deadline:
                    raise _AuthorityViewDiscard("work_time")
            self._authority_view_publish(epoch, generation, schema, entries)
        except _AuthorityViewDiscard as discard:
            outcome["reason"] = discard.reason
            return outcome
        outcome.update(status="published", reason="")
        return outcome

    def _authority_view_build(self, projects: list[str], deadline: float):
        """Capture G and run the canonical read, validation and completeness
        check for every project in one read-only snapshot."""
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True,
                                     timeout=AUTHORITY_VIEW_LOCK_WAIT_SECONDS)) as db:
            # A rollback-journal reader would hold writers off for the whole
            # snapshot; only WAL keeps source writes independent of refresh.
            if db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                raise _AuthorityViewDiscard("journal_mode")
            db.set_progress_handler(_deadline_handler(deadline), _AUTHORITY_VIEW_PROGRESS_OPS)
            built = {}
            try:
                db.execute("BEGIN")
                control = db.execute("SELECT epoch,generation,enabled,binding "
                                     "FROM adr001_authority_control WHERE id=1").fetchone()
                if control is None or control[2] != 1:
                    raise _AuthorityViewDiscard("disabled")
                schema = _authority_view_schema(db)
                if schema is None:
                    raise _AuthorityViewDiscard("invalidation_unverified")
                if not _authority_view_bound(control[3], schema):
                    raise _AuthorityViewDiscard("unbound")
                for project in projects:
                    try:
                        records = self._retrieve_snapshot(
                            db, MemoryScope(project=project), layers={"authoritative"})
                        if len(records) > AUTHORITY_VIEW_MAX_ROWS:
                            raise _AuthorityViewDiscard("rows")
                        _owner_subset(records, project)
                    except (MemoryWriteRefused, ValueError) as exc:
                        # The canonical reader returns this same refusal.
                        raise _AuthorityViewDiscard(f"source_refused: {exc}")
                    _authority_view_complete(db, project, records)
                    built[project] = records
                db.commit()
            except sqlite3.OperationalError as exc:
                raise _AuthorityViewDiscard(
                    "work_time" if time.monotonic() > deadline else f"read: {exc}")
            except sqlite3.DatabaseError as exc:
                raise _AuthorityViewDiscard(f"read: {exc}")
        if time.monotonic() > deadline:
            raise _AuthorityViewDiscard("work_time")
        return control[0], control[1], schema, built

    def _authority_view_publish(self, epoch: str, generation: int, schema: str,
                                entries) -> None:
        """Short write transaction: publish all ``entries`` only at generation G.

        Lock wait is bounded by the connection timeout. Inside the
        transaction the remaining publication budget is checked before and
        after every write and before COMMIT; an expired budget rolls back.
        The progress handler only interrupts long SQL. COMMIT itself (WAL
        append and fsync) cannot be given an absolute wall-clock bound by
        SQLite; that limit is declared in the binding note, not hidden.
        """
        try:
            with closing(sqlite3.connect(self.path,
                                         timeout=AUTHORITY_VIEW_LOCK_WAIT_SECONDS)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    raise _AuthorityViewDiscard("lock_wait")
                deadline = time.monotonic() + AUTHORITY_VIEW_PUBLISH_SECONDS
                db.set_progress_handler(_deadline_handler(deadline), _AUTHORITY_VIEW_PROGRESS_OPS)
                try:
                    control = db.execute("SELECT epoch,generation,enabled,binding "
                                         "FROM adr001_authority_control WHERE id=1").fetchone()
                    if control is None or control[2] != 1:
                        raise _AuthorityViewDiscard("disabled")
                    if (control[0], control[1]) != (epoch, generation):
                        raise _AuthorityViewDiscard("generation_changed")
                    if (_authority_view_schema(db) != schema
                            or not _authority_view_bound(control[3], schema)):
                        raise _AuthorityViewDiscard("invalidation_unverified")
                    self._authority_view_write(db, epoch, generation, entries, deadline)
                    if time.monotonic() > deadline:
                        raise _AuthorityViewDiscard("publish_time")
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
        except sqlite3.DatabaseError as exc:
            raise _AuthorityViewDiscard(f"publish: {exc}")

    @staticmethod
    def _authority_view_write(db: sqlite3.Connection, epoch: str, generation: int,
                              entries, deadline: float) -> None:
        for project, manifest, payload in entries:
            if time.monotonic() > deadline:
                raise _AuthorityViewDiscard("publish_time")
            db.execute("INSERT OR REPLACE INTO adr001_authority_view"
                       "(project,epoch,generation,manifest,payload) VALUES (?,?,?,?,?)",
                       (project, epoch, generation, manifest, payload))
            if time.monotonic() > deadline:
                raise _AuthorityViewDiscard("publish_time")

    def authority_view_records(self, project: str) -> Optional[list[MemoryRecord]]:
        """The published canonical authority rows for ``project``, or None.

        None means no usable view; :meth:`_authority_view_select` gives the
        typed reason and the caller uses the canonical reader. A current,
        bound, compatible view whose bytes or manifest fail integrity raises
        :class:`AuthorityViewCorrupt` instead.
        """
        return self._authority_view_select(project)[1]

    def _authority_view_select(self, project: str) -> tuple[str, Optional[list[MemoryRecord]]]:
        """``(state, records)``; state is SELECTED, MISSING, DISABLED,
        UNVERIFIED, UNBOUND, STALE or INCOMPATIBLE."""
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True,
                                     timeout=self._busy_timeout_seconds)) as db:
            db.execute("BEGIN")
            try:
                if db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN "
                              "('adr001_authority_control','adr001_authority_view')"
                              ).fetchone()[0] != 2:
                    return "MISSING", None
                control = db.execute("SELECT epoch,generation,enabled,binding "
                                     "FROM adr001_authority_control WHERE id=1").fetchone()
                if control is None or control[2] != 1:
                    return "DISABLED", None
                schema = _authority_view_schema(db)
                if schema is None:
                    return "UNVERIFIED", None
                if not _authority_view_bound(control[3], schema):
                    return "UNBOUND", None
                row = db.execute("SELECT epoch,generation,manifest,payload "
                                 "FROM adr001_authority_view WHERE project=?",
                                 (project,)).fetchone()
            finally:
                db.rollback()
        if row is None:
            return "MISSING", None
        if (row[0], row[1]) != (control[0], control[1]):
            return "STALE", None
        expected = _authority_view_manifest_identity(project, schema)
        if not expected:
            return "INCOMPATIBLE", None
        try:
            manifest = json.loads(row[2])
        except ValueError:
            raise AuthorityViewCorrupt(f"{project}: unreadable manifest")
        if not isinstance(manifest, dict):
            raise AuthorityViewCorrupt(f"{project}: unreadable manifest")
        if any(manifest.get(name) != value for name, value in expected.items()):
            return "INCOMPATIBLE", None
        payload = bytes(row[3]) if isinstance(row[3], (bytes, memoryview)) else None
        if (payload is None or manifest.get("epoch") != control[0]
                or manifest.get("generation") != control[1]
                or manifest.get("bytes") != len(payload)
                or manifest.get("sha256") != hashlib.sha256(payload).hexdigest()):
            raise AuthorityViewCorrupt(f"{project}: payload does not match its manifest")
        try:
            records = _authority_view_decode(payload)
        except Exception as exc:  # noqa: BLE001 - verified bytes that do not decode
            raise AuthorityViewCorrupt(f"{project}: undecodable payload: {exc}")
        if len(records) != manifest.get("rows"):
            raise AuthorityViewCorrupt(f"{project}: row count does not match its manifest")
        return "SELECTED", records

    def retrieve_shadow(self, scope: MemoryScope, layers: set[str], limit: int,
                        query: str = "", predecessor_task_ids: tuple[str, ...] = (),
                        pr_number: Optional[int] = None,
                        timing: Optional[dict[str, float]] = None,
                        ) -> tuple[list[MemoryRecord], int]:
        """Bound parsing to recent candidates and count project-less drops."""
        if not scope.project or not layers or limit <= 0:
            return [], 0
        clauses, params = [], []
        fleet_ancestor = ("(COALESCE(json_extract(scope,'$.project'),'')='' "
                          "AND COALESCE(json_extract(scope,'$.fleet'),'')<>'')")
        for name, value in asdict(scope).items():
            if name == "project":
                continue
            # Shadow evidence from a prior task can still inform a later task
            # when the request has no value for that dimension. The live pack
            # continues to use the strict scope matcher in retrieve().
            if name != "fleet" and value in ("", None):
                continue
            path = f"$.{name}"
            if name == "fleet":
                clauses.append("(COALESCE(json_extract(scope, ?),'') = ? OR "
                               + fleet_ancestor + ")")
                params.extend((path, value))
            elif name == "context_generation":
                clauses.append("(json_extract(scope, ?) IS NULL OR json_extract(scope, ?) = '' "
                               "OR json_extract(scope, ?) = 0 OR json_extract(scope, ?) = ?)")
                params.extend((path, path, path, path, value))
            else:
                clauses.append("(json_extract(scope, ?) IS NULL OR json_extract(scope, ?) = '' "
                               "OR json_extract(scope, ?) = ?)")
                params.extend((path, path, path, value))
        base = ("layer IN (" + ",".join("?" for _ in layers) + ") AND "
                + " AND ".join(clauses)
                + " AND json_extract(value,'$.invalidated_at') IS NULL"
                + " AND json_extract(value,'$.superseded_at') IS NULL"
                + " AND COALESCE(json_extract(value,'$.superseded'),0)=0"
                + " AND " + procedural_servable_sql())
        args = [*sorted(layers), *params]
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        connect_started = time.perf_counter()
        try:
            db_connection = sqlite3.connect(
                uri, uri=True, timeout=shadow_sqlite_timeout_seconds())
        finally:
            if timing is not None:
                timing["connect_ms"] = (time.perf_counter() - connect_started) * 1000
        query_started = time.perf_counter()
        try:
            with closing(db_connection) as db:
                columns = {row[1] for row in db.execute(
                    "PRAGMA table_info(adr001_memory)").fetchall()}
                # Each optional legacy column retires on its own, as in _family_rows.
                effective = "".join(f" AND {column} IS NULL" for column in
                                    ("superseded_by", "invalidated_at") if column in columns)
                base += effective
                # One Python-visible SQLite row for all four reads avoids a GIL
                # reacquisition for every candidate under CPU contention.
                def packed_rows(sql: str) -> str:
                    return ("SELECT json_group_array(json_array(layer,key,value,scope,version)) "
                            "FROM (" + sql + ")")

                dropped_sql = ("SELECT count(*) FROM adr001_memory WHERE " + base +
                               " AND COALESCE(json_extract(scope,'$.project'),'')=''"
                               " AND COALESCE(json_extract(scope,'$.fleet'),'')=''")
                scoped_sql = packed_rows("SELECT layer,key,value,scope,version FROM adr001_memory WHERE "
                    + base + " AND (COALESCE(json_extract(scope,'$.project'),'')=? OR "
                    + fleet_ancestor + ") "
                    "ORDER BY created DESC LIMIT ?")
                project_failure_sql = fleet_failure_sql = "'[]'"
                if "failure_pattern" in layers:
                    project_failure_sql = packed_rows(
                        "SELECT layer,key,value,scope,version FROM adr001_memory WHERE "
                        + base + " AND layer='failure_pattern' "
                        "AND COALESCE(json_extract(scope,'$.project'),'')=? "
                        "ORDER BY created DESC LIMIT 1")
                    fleet_failure_sql = packed_rows(
                        "SELECT layer,key,value,scope,version FROM adr001_memory WHERE "
                        + base + " AND layer='failure_pattern' AND "
                        + fleet_ancestor + " ORDER BY created DESC LIMIT 1")
                # dict.fromkeys: a repeated predecessor must not read as a second head.
                predecessor_keys = (list(dict.fromkeys(
                    f"task:{task_id}:decision" for task_id in predecessor_task_ids))
                    if "decision" in layers else [])
                # Exact family membership, effective-only; Python below drops
                # range neighbours and value-retired rows, then refuses a
                # second head (#1170). Kept inside the one packed read (#602).
                # The families arrive as one JSON parameter, not one OR term
                # each: a long lineage would otherwise exceed SQLite's
                # expression depth (1000) and variable limits. CROSS JOIN pins
                # the per-family PK range seek of _family_sql.
                families = json.dumps([list(_family_sql(key)[1][2:])
                                       for key in predecessor_keys])
                lineage_sql = packed_rows(
                    "SELECT m.layer,m.key,m.value,m.scope,m.version "
                    "FROM json_each(?) AS p CROSS JOIN adr001_memory AS m "
                    "WHERE m.layer='decision' "
                    "AND m.key>=json_extract(p.value,'$[0]') "
                    "AND m.key<json_extract(p.value,'$[2]') "
                    "AND (m.key=json_extract(p.value,'$[0]') "
                    "OR (m.key>=json_extract(p.value,'$[1]') "
                    "AND m.key<json_extract(p.value,'$[2]'))) "
                    "AND COALESCE(json_extract(m.scope,'$.project'),'')=?"
                    + effective) if predecessor_keys else "'[]'"
                pr_sql = packed_rows(
                    "SELECT layer,key,value,scope,version FROM adr001_memory "
                    "WHERE layer='decision' "
                    "AND COALESCE(json_extract(scope,'$.project'),'')=? "
                    "AND json_extract(value,'$.pr_number')=? "
                    "AND json_extract(value,'$.task_id')<>? "
                    + effective + " ORDER BY created DESC LIMIT ?") if pr_number and "decision" in layers else "'[]'"
                parameters = [*args, *args, scope.project,
                              SHADOW_RETRIEVAL_MAX_ROWS if query.strip()
                              else min(limit, SHADOW_RETRIEVAL_MAX_ROWS)]
                if "failure_pattern" in layers:
                    parameters.extend([*args, scope.project, *args])
                if predecessor_keys:
                    parameters.extend([families, scope.project])
                if pr_number and "decision" in layers:
                    parameters.extend([scope.project, pr_number, scope.task_id,
                                       SHADOW_RETRIEVAL_MAX_ROWS])
                dropped, rows_json, project_failure_json, fleet_failure_json, lineage_json, pr_json = db.execute(
                    "SELECT (" + dropped_sql + "), (" + scoped_sql + "), (" +
                    project_failure_sql + "), (" + fleet_failure_sql + "), (" +
                    lineage_sql + "), (" + pr_sql + ")", parameters,
                ).fetchone()
        finally:
            if timing is not None:
                timing["query_ms"] = (time.perf_counter() - query_started) * 1000
        rows = json.loads(rows_json)
        failure_rows = json.loads(project_failure_json) + json.loads(fleet_failure_json)
        lineage_rows = json.loads(lineage_json)
        pr_rows = json.loads(pr_json)
        records = [MemoryRecord(layer, _logical_revision_key(key), json.loads(value), _scope_from_json(record_scope),
                                version) for layer, key, value, record_scope, version in rows]
        failures = [MemoryRecord(layer, _logical_revision_key(key), json.loads(value), _scope_from_json(record_scope),
                                 version) for layer, key, value, record_scope, version in failure_rows]
        # The SQL clause in `base` is a coarse prefilter; Python decides (#716).
        records = [r for r in records
                   if procedural_row_servable(r.layer, r.value, key=r.key)]
        failures = [r for r in failures
                    if procedural_row_servable(r.layer, r.value, key=r.key)]
        scoped = [r for r in records if _scope_applies(r.scope, scope, strict=False)]
        if query.strip():
            terms = set(query.lower().replace('-', ' ').split())
            scoped.sort(key=lambda record: _retrieval_rank(record, terms))
        lineage = {}
        for layer, key, value, record_scope, version in lineage_rows:
            if _value_retired(json.loads(value)):
                continue
            root = next((candidate for candidate in predecessor_keys
                         if _logical_revision_key(key) == candidate), None)
            if root in lineage:
                raise EffectiveHeadAmbiguous(root)
            if root is not None:
                lineage[root] = MemoryRecord(layer, _logical_revision_key(key), json.loads(value),
                                             _scope_from_json(record_scope), version)
        pinned = [lineage[key] for key in predecessor_keys if key in lineage
                  and lineage[key].scope.fleet in ("", scope.fleet)
                  and not lineage[key].value.get("invalidated_at")
                  and not lineage[key].value.get("superseded_at")
                  and not lineage[key].value.get("superseded")]
        same_pr = [MemoryRecord(layer, _logical_revision_key(key), json.loads(value), _scope_from_json(record_scope),
                                version) for layer, key, value, record_scope, version in pr_rows]
        same_pr = [record for record in same_pr
                   if record.scope.fleet in ("", scope.fleet)
                   and not record.value.get("invalidated_at")
                   and not record.value.get("superseded_at")
                   and not record.value.get("superseded")]
        pinned_keys = {record.key for record in pinned}
        selected = pinned + [record for record in same_pr if record.key not in pinned_keys]
        selected_keys = {record.key for record in selected}
        floor = [record for record in failures if record.key not in selected_keys]
        floor_keys = {record.key for record in floor}
        return (selected + floor + [record for record in scoped
                                    if record.key not in selected_keys | floor_keys])[
            :min(limit, SHADOW_RETRIEVAL_MAX_ROWS)], dropped


def owner_statement_key(project: str, channel: str, chat_id: str,
                        message_id: str) -> str:
    """Exact owner identity: target bot, verified channel, chat and message."""
    parts = (project, channel, chat_id, message_id)
    if any(not isinstance(part, str) or not part or ":" in part for part in parts):
        raise ValueError("incomplete owner statement identity")
    return "owner:" + ":".join(parts)


def capture_owner_statement(storage: MemoryStorage, *, project: str,
                            target_project: str, proof: dict, text: str,
                            source_ref: str, supersedes: Optional[list] = None,
                            observed_at: str = ""
                            ) -> MemoryRecord:
    """Write an independently verified message to the existing authoritative layer.

    The caller must obtain ``proof`` from owner_channel.verify_telegram on the
    exact source text. No inferred bot, sender, correction or authority is accepted.
    """
    if not project or project != target_project or not source_ref:
        raise ValueError("owner source target or provenance missing/mismatched")
    if not isinstance(proof, dict) or proof.get("status") != "VERIFIED":
        raise ValueError("owner message not verified")
    chat, sender, mid = (str(proof.get(k) or "") for k in
                         ("chat_id", "user_id", "message_id"))
    if not chat or chat != sender or not mid or not proof.get("ts"):
        raise ValueError("owner chat/message identity not verified")
    if not isinstance(text, str) or not text or proof.get("text_sha256") != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError("owner text hash mismatch")
    key = owner_statement_key(project, "telegram", chat, mid)
    links = supersedes or []
    if not isinstance(links, list) or any(not isinstance(link, str) for link in links):
        raise ValueError("invalid supersedes links")
    scope = MemoryScope(project=project)
    for link in links:
        prior = [r for r in _retrieve_layers(storage, scope, {"authoritative"},
                                             exact_key=link)
                 if r.layer == "authoritative" and r.scope.project == project
                 and r.value.get("kind") == "owner_statement"]
        if not prior or link == key:
            raise ValueError("superseded owner message is absent or outside target bot")
    record = MemoryRecord("authoritative", key, {
        "kind": "owner_statement", "text": text, "text_sha256": proof["text_sha256"],
        "message_id": mid, "chat_id": chat, "channel": "telegram",
        "timestamp": observed_at or str(proof["ts"]),
        "channel_ts": str(proof["ts"]), "source_ref": source_ref,
        "verification_status": "VERIFIED", "supersedes": links,
    }, scope)
    storage.put(record)
    return record


def effective_owner_statements(storage: MemoryStorage, project: str, *,
                               authority_view: bool = False) -> list[MemoryRecord]:
    """PR #57 correction resolution on records from one scoped memory store.

    ``authority_view=True`` opts into the #1227 published authority view; a
    missing, stale or incompatible view falls back to the canonical reader.
    """
    records = _scoped_owner_records(storage, project, authority_view=authority_view)
    superseded = {link for record in records
                  for link in record.value.get("supersedes", [])}
    return [r for r in records if r.key not in superseded]


def owner_statement_history(storage: MemoryStorage, project: str,
                            exact_key: str) -> list[MemoryRecord]:
    """Read the immutable original and linked corrections for audit only."""
    records = _scoped_owner_records(storage, project)
    originals = [r for r in records if r.key == exact_key]
    if not originals:
        return []
    seen = {exact_key}
    while True:
        added = {r.key for r in records if r.key not in seen
                 and any(link in seen for link in r.value.get("supersedes", []))}
        if not added:
            break
        seen.update(added)
    return originals + [r for r in records if r.key in seen and r.key != exact_key]


def _scoped_owner_records(storage: MemoryStorage, project: str, *,
                          authority_view: bool = False) -> list[MemoryRecord]:
    if not project:
        raise ValueError("owner project is required")
    records = None
    if authority_view and isinstance(storage, SQLiteMemoryStorage):
        records = storage.authority_view_records(project)
    if records is None:
        records = _retrieve_layers(storage, MemoryScope(project=project), {"authoritative"})
    return _owner_subset(records, project)


def _owner_subset(records: list[MemoryRecord], project: str) -> list[MemoryRecord]:
    """The validated owner statements of one project among scoped authority rows."""
    from .memory import same_memory_project
    owners = [r for r in records
              if r.layer == "authoritative" and r.value.get("kind") == "owner_statement"
              and same_memory_project(project, r.scope.project)]
    _validate_owner_records(owners, project)
    return owners


def _validate_owner_records(records: list[MemoryRecord], project: str) -> None:
    """Validate identities and correction links against a complete owner set."""
    for record in records:
        value = record.value
        expected = owner_statement_key(project, "telegram", str(value.get("chat_id") or ""),
                                       str(value.get("message_id") or ""))
        if (record.scope.project != project or record.key != expected
                or value.get("verification_status") != "VERIFIED"
                or value.get("text_sha256") != hashlib.sha256(
                    str(value.get("text") or "").encode()).hexdigest()):
            raise ValueError("invalid authoritative owner record")
    keys = {record.key for record in records}
    for record in records:
        links = record.value.get("supersedes", [])
        if (not isinstance(links, list)
                or any(not isinstance(link, str) or link not in keys for link in links)):
            raise ValueError("invalid owner statement supersedes link")


def memory_enabled() -> bool:
    return os.getenv("AGENT_CREW_ADR001_MEMORY_ENABLED", "").lower() in {"1", "true", "yes", "on"}


def ingest_blackboard_entry(storage: MemoryStorage, frontmatter: dict) -> MemoryRecord:
    """Store one Blackboard frontmatter entry as its original raw episode."""
    required = ("id", "from", "type", "link", "topic", "status", "result_link")
    if not all(key in frontmatter for key in required) or not frontmatter["id"]:
        raise ValueError("incomplete Blackboard frontmatter")
    link = str(frontmatter["link"])
    issue = re.search(r"/(?:issues|pull)/(\d+)\b|#(\d+)\b", link)
    record = MemoryRecord(
        "episodic", str(frontmatter["id"]), dict(frontmatter),
        MemoryScope(project=str(frontmatter["from"]), issue=next(
            (part for part in issue.groups() if part), "") if issue else ""),
    )
    storage.put(record)
    return record


class RuntimeMemoryProvider:
    """Shadow-only adapter from MemoryStorage to memory.MemoryProvider."""

    name = "memory_runtime"
    backend = "sqlite"

    def __init__(self, storage: MemoryStorage, *, fleet: str = ""):
        self.storage = storage
        self.fleet = fleet

    def retrieve(self, request):
        from .memory import MemoryItem, MemoryResult, same_memory_project

        # This adapter is only used by the shadow dispatch seam. Its flag is
        # AGENT_CREW_SHADOW_MEMORY_ENABLED; the live-read flag belongs solely
        # to reconstruct_context and must not suppress a shadow comparison.
        if not request.project:
            return MemoryResult(provider=self.name, backend=self.backend, state="empty")
        scope = MemoryScope(fleet=self.fleet, project=request.project,
                            issue=request.issue, task_id=request.task_id,
                            context_generation=request.context_generation)
        allowed = set(request.memory_types) if request.memory_types else {
            "procedural", "episodic", "decision", "failure_pattern"}
        allowed &= {"procedural", "episodic", "decision", "failure_pattern"}
        timing: dict[str, float] = {}
        if isinstance(self.storage, SQLiteMemoryStorage):
            try:
                scoped, dropped = self.storage.retrieve_shadow(
                    scope, allowed, request.limit, query=request.retrieval_query,
                    predecessor_task_ids=request.predecessor_task_ids,
                    pr_number=request.pr_number, timing=timing)
            except Exception as exc:
                return MemoryResult(provider=self.name, backend=self.backend,
                                    state="error", error_type=type(exc).__name__,
                                    error_message=str(exc), **timing)
        else:
            records = [record for record in _retrieve_layers(self.storage, scope,
                allowed, query=request.retrieval_query)
                if record.layer in allowed]
            scoped = [r for r in records if same_memory_project(request.project, r.scope.project)]
            dropped = len(records) - len(scoped)
        items = tuple(MemoryItem(
            item_id=record.key,
            # MemoryItem.project is the consumer boundary checked by the
            # shadow wrapper. Fleet-only ancestors have no source project.
            project=request.project if record.scope.fleet and not record.scope.project
                    else record.scope.project,
            memory_type=record.layer,
            source_ref=str(record.value.get("link") or record.value.get("source_ref") or record.key),
            excerpt=str(record.value.get("topic") or record.value.get("text") or ""),
            rank=index,
        ) for index, record in enumerate(scoped[:max(0, request.limit)], 1))
        return MemoryResult(provider=self.name, backend=self.backend,
                            state="results" if items else "empty", items=items,
                            dropped_cross_project=dropped, **timing)


def reconstruct_context(storage: MemoryStorage, role: str, task_id: str, scope: MemoryScope) -> dict:
    """Quality-first pack: authoritative refs are always included; no budget trimming."""
    if not memory_enabled(): return {"enabled": False, "records": []}
    live_layers = {"authoritative", "checkpoint", "procedural"}
    records = [r for r in _retrieve_layers(storage, scope, live_layers,
                                           query=f"{role} {task_id}")
               + _retrieve_layers(storage, scope, live_layers, exact_key=task_id)
               if r.layer in live_layers]
    # Truth and checkpoint state are mandatory quality inputs, independent of
    # lexical relevance or any future economics budget.
    mandatory = {"authoritative", "checkpoint"}
    records += [r for r in _retrieve_layers(storage, scope, mandatory) if r.layer in mandatory]
    unique = {}
    for record in records:
        identity = (record.layer, record.key)
        # Records arrive relevance-first.  Scope specificity takes precedence;
        # retaining the existing value on ties preserves relevance rank.
        if identity not in unique or _scope_specificity(record.scope) > _scope_specificity(unique[identity].scope):
            unique[identity] = record
    return {"enabled": True, "role": role, "task_id": task_id,
            "records": [asdict(r) for r in unique.values()]}


def dispatch_memory_block(storage: MemoryStorage, role: str, task_id: str,
                          scope: MemoryScope, *, max_chars: int = 32768) -> tuple[str, dict[str, int]]:
    """Render scoped ADR-001 truth and fleet failures for one live dispatch."""
    counts = {"authoritative": 0, "failure_pattern": 0}
    reconstructed = reconstruct_context(storage, role, task_id, scope)
    if not reconstructed["enabled"]:
        return "", counts
    effective_keys = {record.key for record in effective_owner_statements(
        storage, scope.project)}
    authoritative = [record for record in reconstructed["records"]
                     if record["layer"] == "authoritative"
                     and record["scope"]["project"] == scope.project
                     and (record["value"].get("kind") != "owner_statement"
                          or record["key"] in effective_keys)]
    patterns = [record for record in _retrieve_layers(storage, scope, {"failure_pattern"})
                if record.layer == "failure_pattern" and
                (record.scope.project == scope.project or
                 (not record.scope.project and bool(record.scope.fleet)))]
    fleet = [record for record in patterns if not record.scope.project]
    local = [record for record in patterns if record.scope.project]
    selected = (fleet[:2] + local[:2]) or patterns[:4]
    lines = ["=== ADR-001 MEMORY (scoped, verify current sources) ==="]
    # Reserve room for every authoritative key before assigning excerpt space.
    key_cost = sum(len(record["key"]) + 20 for record in authoritative)
    excerpt_cap = min(160, max(0, (max_chars - key_cost - 1800) // max(1, len(authoritative))))
    for record in authoritative:
        value = record["value"]
        excerpt = str(value.get("text") or value.get("title") or "")[:excerpt_cap]
        line = f"authoritative key={record['key']}: {excerpt}"
        if sum(map(len, lines)) + len(line) > max_chars - 1200:
            line = f"authoritative key={record['key']}"
        if sum(map(len, lines)) + len(line) > max_chars - 1200:
            break
        lines.append(line)
        counts["authoritative"] += 1
    for record in selected:
        value = record.value
        excerpt = str(value.get("title") or value.get("pattern") or
                      value.get("text") or value.get("rule") or "")[:240]
        line = f"failure_pattern key={record.key}: {excerpt}"
        if sum(map(len, lines)) + len(line) > max_chars:
            break
        lines.append(line)
        counts["failure_pattern"] += 1
    lines.append("=== END ADR-001 MEMORY ===")
    return "\n".join(lines), counts


def __getattr__(name: str):
    if name in {"HybridMemoryStorage", "memory_storage_from_env"}:
        from . import memory_hybrid
        return getattr(memory_hybrid, name)
    raise AttributeError(name)
