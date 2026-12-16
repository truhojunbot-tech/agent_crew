"""alfred#405 O01 — the agent_crew side of the one ``work_priority`` resolver.

Design: alfred ``evidence/alfred405/O01-work-priority-resolver-design.md`` at
``cecd051a`` (r6, alfred#676). Stage **S1**: this module ships with
``PRIORITY_RESOLVER_MODE=off``, where nothing here changes admission or claim
order. Only the §7.3 integer inheritance (successors keep the parent int) is
live at S1, and that lives at the successor sites, not here.

⛔The resolver is **not** implemented here. alfred owns it
  (``tools/priority_drift.py``: ``resolve_work``, ``claim_admitted``,
  ``to_queue``, ``collect_resolver_snapshot``). It is loaded from the file path
  in ``AGENT_CREW_PRIORITY_RESOLVER`` the same way ``cli._load_admission_trigger``
  loads alfred's admission trigger: never ``import alfred`` (#1006). What this
  module owns is the crew half of the design:

* §6.2 ``effective_int`` — the one ordering function for K1/K2 selection,
  enforce repair, observe records and H1–H3 resume (stored lineage walks are
  crew rows, so they live where the rows are);
* §6.3 step 1 — the snapshot refresh, outside every transaction;
* §7.2 — the ingress ``PRIORITY_MISMATCH`` check;
* §7.3 — the successor binding inheritance helper;
* the dependency-failure branch (§7.2: "available without loading the
  resolver; an authority-UNKNOWN result, not a second priority parser").

No new store, queue or authority: the binding rides on the existing task
context, the snapshot lives only in this process's memory, and the pass state
is iteration state of one call.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MODE_ENV = "PRIORITY_RESOLVER_MODE"
RESOLVER_PATH_ENV = "AGENT_CREW_PRIORITY_RESOLVER"
MODES = ("off", "observe", "enforce")

#: §4.1 / §7.2 boundary map. This is the ingress contract (``priority ==
#: QUEUE_PRIORITY[level]``), not the resolver: no #44 text is read here.
QUEUE_PRIORITY = {"P0": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5}
TYPED_UNKNOWN = ("UNKNOWN", "MALFORMED", "CONFLICT")
PROTECTIVE_CLASSES = ("protective", "reconcile", "stop_path")

#: §6.3 step 2: a fetch page, never a scan cap.
PAGE_SIZE = 32
#: §6.2 branch (2): lineage walk bound.
ROOT_MAX_HOPS = 16
#: §6.1: the existing label-cache TTL; the resolver's own value wins when loaded.
DEFAULT_TTL_S = 900


class PriorityMismatchError(ValueError):
    """§7.2: a caller int that is not ``QUEUE_PRIORITY[level]`` for its binding."""

    code = "PRIORITY_MISMATCH"


def resolver_mode(environ: Optional[dict] = None) -> str:
    """§8.1 mode. Unset is ``off``; an unrecognised value fails closed to
    ``enforce`` — the same rule as alfred's ``priority_drift.resolver_mode``."""
    raw = str((os.environ if environ is None else environ).get(MODE_ENV) or "off")
    value = raw.strip().lower()
    return value if value in MODES else "enforce"


# ── resolver loading (file path, never an import of alfred) ──────────────

_LOAD_LOCK = threading.Lock()
_LOADED: dict[str, tuple[float, Any]] = {}


def load_resolver(environ: Optional[dict] = None) -> tuple[Any, Optional[str]]:
    """Return ``(module, None)`` or ``(None, "RESOLVER_ABSENT"|"RESOLVER_ERROR")``.

    A missing or broken file never changes the mode (§8.1): the caller gets a
    typed dependency reason and evaluates the dependency-failure branch.
    """
    raw = str((os.environ if environ is None else environ).get(RESOLVER_PATH_ENV) or "").strip()
    if not raw:
        return None, "RESOLVER_ABSENT"
    path = os.path.abspath(os.path.expanduser(raw))
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None, "RESOLVER_ABSENT"
    with _LOAD_LOCK:
        cached = _LOADED.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1], None
        tools_dir = os.path.dirname(path)
        added = tools_dir not in sys.path
        if added:
            sys.path.insert(0, tools_dir)  # the resolver imports its siblings
        try:
            spec = importlib.util.spec_from_file_location("_crew_priority_resolver", path)
            if spec is None or spec.loader is None:
                return None, "RESOLVER_ERROR"
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001 — typed dependency reason, never a crash
            logger.exception("work_priority: resolver at %s failed to load", path)
            return None, "RESOLVER_ERROR"
        finally:
            if added:
                try:
                    sys.path.remove(tools_dir)
                except ValueError:
                    pass
        for name in ("resolve_work", "claim_admitted", "to_queue"):
            if not callable(getattr(module, name, None)):
                return None, "RESOLVER_ERROR"
        _LOADED[path] = (mtime, module)
        return module, None


def resolver_health(environ: Optional[dict] = None) -> dict:
    """``/health`` diagnostics (§7.2). Degradation is reported, never permission."""
    module, reason = load_resolver(environ)
    return {"mode": resolver_mode(environ), "resolver": "loaded" if module else reason}


# ── §6.3 step 1: the in-memory snapshot, refreshed outside transactions ──

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_datetime(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class SnapshotCache:
    """One process-memory snapshot of #44 (no file, no table — §4.1).

    Refreshed when it expires, never inside a transaction. A failed refresh
    keeps the old snapshot; the resolver then reports it STALE, so a failure
    can only add holds, never a go.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: Optional[dict] = None
        self.fetches = 0
        self.fetch_fn: Optional[Callable[[Any], Optional[dict]]] = None
        self.clock: Callable[[], datetime] = _utcnow

    def reset(self, *, fetch: Optional[Callable[[Any], Optional[dict]]] = None,
              clock: Optional[Callable[[], datetime]] = None) -> None:
        with self._lock:
            self._snapshot = None
            self.fetches = 0
            self.fetch_fn = fetch
            self.clock = clock or _utcnow

    def now(self) -> datetime:
        return self.clock()

    def get(self, resolver, now: datetime) -> Optional[dict]:
        ttl = float(getattr(resolver, "RESOLUTION_TTL_S", DEFAULT_TTL_S) or DEFAULT_TTL_S)
        with self._lock:
            snap = self._snapshot
            fetched = _as_datetime((snap or {}).get("fetched_at"))
            if snap is not None and fetched is not None and 0 <= (now - fetched).total_seconds() <= ttl:
                return snap
            default = getattr(resolver, "collect_resolver_snapshot", None)
            if self.fetch_fn is None and not callable(default):
                return snap
            self.fetches += 1
            try:
                fresh = self.fetch_fn(resolver) if self.fetch_fn else default()
            except Exception:  # noqa: BLE001 — refresh failure is STALE/UNAVAILABLE
                logger.exception("work_priority: snapshot refresh failed")
                fresh = None
            if isinstance(fresh, dict):
                self._snapshot = fresh
            return self._snapshot


SNAPSHOTS = SnapshotCache()


# ── one evaluation pass (per dequeue / dispatch / resume call) ────────────

@dataclass
class Evaluation:
    task_id: str
    task_type: str
    created_at: float
    stored: int
    effective: int
    order: str                 # ORDER_CURRENT_LEVEL / ORDER_ROOT_FALLBACK / ORDER_STORED_INT
    order_detail: str = ""     # sub-reason or root task id
    decision: str = "allow"    # allow / hold / refuse
    reason: str = "NO_KEY"
    key: Optional[str] = None
    binding_level: Optional[str] = None
    current_level: Optional[str] = None
    scope_validated: bool = True

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    @property
    def sort_key(self) -> tuple:
        return (self.effective, self.created_at, self.task_id)

    @property
    def repair_event(self) -> Optional[str]:
        """§6.2: the typed event an enforce repair of this row writes."""
        if self.effective == self.stored or not self.scope_validated:
            return None
        if (self.order == "ORDER_CURRENT_LEVEL" and self.binding_level in QUEUE_PRIORITY
                and self.binding_level != self.current_level):
            return "PRIORITY_REBOUND"
        return "PRIORITY_INT_REPAIRED"


@dataclass
class PassContext:
    mode: str
    resolver: Any
    dependency: Optional[str]
    snapshot: Optional[dict]
    now: datetime
    project: str = ""
    resolutions: dict = field(default_factory=dict)
    roots: dict = field(default_factory=dict)
    stats: dict = field(default_factory=lambda: {
        "evaluations": 0, "pages": 0, "root_lookups": 0, "scope_lookups": 0,
        "repairs": 0, "events": 0})


def prepare(*, project: str = "", mode: Optional[str] = None) -> Optional[PassContext]:
    """§6.3 step 1, outside any transaction. ``None`` in ``off``: no pass runs."""
    mode = resolver_mode() if mode is None else mode
    if mode == "off":
        return None
    resolver, dependency = load_resolver()
    snapshot = SNAPSHOTS.get(resolver, SNAPSHOTS.now()) if resolver is not None else None
    # Read after the fetch: alfred stamps ``fetched_at`` once the read returns,
    # so a clock read before it would make a fresh snapshot "negative age".
    now = SNAPSHOTS.now()
    return PassContext(mode=mode, resolver=resolver, dependency=dependency,
                       snapshot=snapshot, now=now, project=project)


def task_key(repo, issue, *, project: str = "") -> tuple[Optional[str], bool]:
    """``(key, malformed)``: ``repo#n`` in #44's key form, from stored columns.

    No issue → no key (today's gates only). An issue that is not a positive
    integer, or with no repo to name it, is malformed — never a no-key task (§6.3).
    """
    if issue is None or issue == "":
        return None, False
    if isinstance(issue, bool):
        return None, True
    try:
        number = int(str(issue).strip().lstrip("#"))
    except (TypeError, ValueError):
        return None, True
    if number <= 0:
        return None, True
    name = str(repo or project or "").strip().rstrip("/").split("/")[-1]
    if not name:
        return None, True
    return f"{name}#{number}", False


def _binding(raw) -> tuple[Optional[dict], bool]:
    """``(binding, malformed)`` from a ``json_extract`` of ``$.work_priority``."""
    if raw is None:
        return None, False
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None, True
    return (raw, False) if isinstance(raw, dict) else (None, True)


def _dependency_resolution(key: str, reason: str) -> dict:
    return {"key": key, "work_priority": "UNKNOWN", "queue_priority": None,
            "disposition": "UNKNOWN", "disposition_conflict": [], "repo_stop": False,
            "authority_state": "UNAVAILABLE", "dependency": reason,
            "source": {"kind": "none"}, "projection_drift": []}


def _snapshot_fresh(pc: PassContext, now: datetime) -> bool:
    fetched = _as_datetime((pc.snapshot or {}).get("fetched_at"))
    ttl = float(getattr(pc.resolver, "RESOLUTION_TTL_S", DEFAULT_TTL_S) or DEFAULT_TTL_S)
    return fetched is not None and 0 <= (now - fetched).total_seconds() <= ttl


def resolve(pc: PassContext, key: str) -> dict:
    """Memoised per key for one call (§6.3 step 2), judged at the actual clock.

    Each gate reads the clock when it evaluates (§6.3 step 1), so a pass that
    crosses the TTL mid-scan sees the pinned snapshot as STALE from then on —
    the memo is keyed by freshness so a fresh result is not reused after
    expiry. The snapshot is never refreshed here (we may be under the lock).
    """
    now = SNAPSHOTS.now() if pc.resolver is not None else pc.now
    memo = (key, pc.resolver is not None and _snapshot_fresh(pc, now))
    if memo in pc.resolutions:
        return pc.resolutions[memo]
    if pc.resolver is None:
        res = _dependency_resolution(key, pc.dependency or "RESOLVER_ABSENT")
    else:
        try:
            res = pc.resolver.resolve_work(pc.snapshot, key, now=now)
            if not isinstance(res, dict):
                raise TypeError("resolve_work returned no resolution")
        except Exception as exc:  # noqa: BLE001
            logger.warning("work_priority: resolve_work(%s) raised %s", key, exc)
            res = _dependency_resolution(key, "RESOLVER_ERROR")
    pc.resolutions[memo] = res
    return res


def _work_class(task_type: str, work_class, scope_validated: bool) -> str:
    if scope_validated and work_class in PROTECTIVE_CLASSES:
        return "protective"
    if task_type in ("review", "test"):
        return "review"
    return "implement"


def decide(pc: PassContext, resolution: dict, task: dict, *, point: str) -> tuple[str, str]:
    """Rule B (§6.4) via the loaded resolver; the dependency branch without it."""
    cls = _work_class(str(task.get("task_type") or ""),
                      (task.get("context") or {}).get("work_class"),
                      task.get("scope_validated") is True)
    if task.get("scope_validated") is False:
        return "hold", "TARGET_BINDING_UNVERIFIED"
    dependency = resolution.get("dependency")
    if pc.resolver is None or dependency:
        reason = dependency or pc.dependency or "RESOLVER_ABSENT"
        if cls == "implement":
            return "hold", f"CLAIM_HELD_AUTHORITY_UNAVAILABLE:{reason}"
        return "allow", f"AUTHORITY_UNAVAILABLE:{reason}"
    try:
        decision, reason = pc.resolver.claim_admitted(resolution, task, point=point)
    except Exception as exc:  # noqa: BLE001
        logger.warning("work_priority: claim_admitted raised %s", exc)
        return (("hold", "CLAIM_HELD_AUTHORITY_UNAVAILABLE:RESOLVER_ERROR") if cls == "implement"
                else ("allow", "AUTHORITY_UNAVAILABLE:RESOLVER_ERROR"))
    decision = str(decision or "").lower()
    if decision == "continue":
        decision = "allow"
    if decision not in ("allow", "hold", "refuse"):
        decision = "hold" if cls == "implement" else "allow"
        reason = f"RESOLVER_ERROR:unknown decision {decision!r}"
    return decision, str(reason or "")


#: Columns a pass reads per row: indexed columns and ``json_extract`` only, never
#: a Python parse of the full context inside the claim transaction (§6.3).
ROW_EXTRAS = (
    "json_extract(context, '$.repo') AS wp_repo, "
    "json_extract(context, '$.issue') AS wp_issue, "
    "json_extract(context, '$.issue_number') AS wp_issue_number, "
    "json_extract(context, '$.work_priority') AS wp_binding, "
    "json_extract(context, '$.work_class') AS wp_class")
ROW_COLUMNS = "task_id, task_type, priority, created_at, status, " + ROW_EXTRAS


def _row_key(pc: PassContext, row) -> tuple[Optional[str], bool]:
    issue = row["wp_issue"] if row["wp_issue"] is not None else row["wp_issue_number"]
    return task_key(row["wp_repo"], issue, project=pc.project)


def _scope_validated(conn, pc: PassContext, key: Optional[str], binding: Optional[dict],
                     malformed: bool, work_class=None) -> bool:
    """§6.2 scope check against stored lineage only (no new receipt/store).

    A binding that names a parent must name an existing row of the same key;
    a malformed binding or key is unverified. Absence of a binding is legacy,
    not forgery. A protective class is never taken from the row's own claim:
    no crew producer writes ``work_class``, so it is validated only when the
    stored parent carries the same class (case 33); otherwise it is reported
    unverified rather than inferred.
    """
    if malformed:
        return False
    parent_id = (binding or {}).get("inherited_from")
    protective = work_class in PROTECTIVE_CLASSES
    if not parent_id:
        return not protective
    pc.stats["scope_lookups"] += 1
    parent = conn.execute(
        "SELECT json_extract(context, '$.repo') AS wp_repo, "
        "json_extract(context, '$.issue') AS wp_issue, "
        "json_extract(context, '$.issue_number') AS wp_issue_number, "
        "json_extract(context, '$.work_class') AS wp_class "
        "FROM tasks WHERE task_id = ?", (str(parent_id),)).fetchone()
    if parent is None:
        # A missing link cannot prove a mismatch: the row orders at its stored
        # int (§6.2 branch (3) ROOT_UNREACHABLE, case 38 control). It can never
        # carry a protective exemption on an unprovable lineage.
        return not protective
    if _row_key(pc, parent)[0] != key:
        return False
    return not protective or parent["wp_class"] == work_class


def _root_fallback(conn, pc: PassContext, key: str, binding: dict) -> tuple[Optional[int], str]:
    """§6.2 branch (2): the valid lineage root's stored int, or a sub-reason."""
    start = str(binding.get("inherited_from") or "")
    if not start:
        return None, "NO_VALID_ROOT"
    if start in pc.roots:
        return pc.roots[start]
    cur, seen, result = start, set(), (None, "ROOT_UNREACHABLE")
    for _hop in range(ROOT_MAX_HOPS):
        if cur in seen:
            break
        seen.add(cur)
        pc.stats["root_lookups"] += 1
        row = conn.execute(
            "SELECT task_id, priority, "
            "json_extract(context, '$.repo') AS wp_repo, "
            "json_extract(context, '$.issue') AS wp_issue, "
            "json_extract(context, '$.issue_number') AS wp_issue_number, "
            "json_extract(context, '$.work_priority') AS wp_binding "
            "FROM tasks WHERE task_id = ?", (cur,)).fetchone()
        if row is None:
            break
        root_binding, malformed = _binding(row["wp_binding"])
        if root_binding and root_binding.get("inherited_from"):
            cur = str(root_binding["inherited_from"])
            continue
        level = (root_binding or {}).get("level")
        valid = (not malformed and _row_key(pc, row)[0] == key
                 and (root_binding is None or level in TYPED_UNKNOWN))
        result = (int(row["priority"]), row["task_id"]) if valid else (None, "NO_VALID_ROOT")
        break
    pc.roots[start] = result
    return result


def evaluate_row(conn, pc: PassContext, row, *, point: str = "claim",
                 status: str = "pending") -> Evaluation:
    """§6.2 ``effective_int`` plus the §6.4 decision for one row (no writes)."""
    pc.stats["evaluations"] += 1
    stored = int(row["priority"])
    ev = Evaluation(task_id=row["task_id"], task_type=str(row["task_type"] or ""),
                    created_at=float(row["created_at"] or 0), stored=stored,
                    effective=stored, order="ORDER_STORED_INT", order_detail="NO_KEY")
    key, key_malformed = _row_key(pc, row)
    binding, binding_malformed = _binding(row["wp_binding"])
    ev.binding_level = (binding or {}).get("level")
    if key is None and not key_malformed:
        return ev  # no-key rows: today's gates, stored int
    ev.key = key
    scope_ok = (not key_malformed) and _scope_validated(conn, pc, key, binding, binding_malformed,
                                                        row["wp_class"])
    ev.scope_validated = scope_ok
    context = {"work_priority": binding} if binding else {}
    if row["wp_class"] is not None:
        context["work_class"] = row["wp_class"]
    resolution = resolve(pc, key) if key else _dependency_resolution("", "MALFORMED_KEY")
    task = {"task_id": ev.task_id, "task_type": ev.task_type, "status": status,
            "priority": stored, "context": context, "scope_validated": scope_ok}
    ev.decision, ev.reason = decide(pc, resolution, task, point=point)
    if not scope_ok:
        ev.order_detail = "HELD"
        return ev
    state = resolution.get("authority_state")
    level = resolution.get("work_priority")
    ev.current_level = level
    if state == "CURRENT" and level in QUEUE_PRIORITY:
        try:
            ev.effective = int(pc.resolver.to_queue(level))
        except Exception:  # noqa: BLE001
            ev.order_detail = "RESOLVER_ERROR"
            return ev
        ev.order, ev.order_detail = "ORDER_CURRENT_LEVEL", level
        return ev
    cls = _work_class(ev.task_type, row["wp_class"], scope_ok)
    if (state == "CURRENT" and cls in ("review", "protective")
            and ev.binding_level in QUEUE_PRIORITY):
        root_int, detail = _root_fallback(conn, pc, key, binding)
        if root_int is not None:
            ev.effective, ev.order, ev.order_detail = root_int, "ORDER_ROOT_FALLBACK", detail
            return ev
        ev.order_detail = detail
        return ev
    ev.order_detail = "LEGACY" if state == "CURRENT" else f"AUTHORITY_{state or 'UNAVAILABLE'}"
    return ev


def event_fields(ev: Evaluation, pc: PassContext, **extra) -> dict:
    fields = {"mode": pc.mode, "key": ev.key, "decision": ev.decision, "reason": ev.reason,
              "stored_int": ev.stored, "effective_int": ev.effective, "order": ev.order,
              "order_detail": ev.order_detail, "binding_level": ev.binding_level,
              "current_level": ev.current_level,
              "revision": (pc.snapshot or {}).get("revision")}
    fields.update(extra)
    return fields


# ── §7.2 ingress and §7.3 inheritance ─────────────────────────────────────

def check_ingress_priority(priority, context) -> None:
    """§7.2: a known binding level fixes the int; bool/0/5-for-P0 are refused."""
    binding = (context or {}).get("work_priority") if isinstance(context, dict) else None
    if binding is None:
        return
    if not isinstance(binding, dict):
        raise PriorityMismatchError("PRIORITY_MISMATCH: context.work_priority must be an object")
    level = binding.get("level")
    if level not in QUEUE_PRIORITY:
        return  # typed UNKNOWN keeps the caller int
    if type(priority) is not int or priority != QUEUE_PRIORITY[level]:
        raise PriorityMismatchError(
            f"PRIORITY_MISMATCH: priority={priority!r} for work_priority {level} "
            f"(expected {QUEUE_PRIORITY[level]})")


def inherit_binding(context: dict, parent_task_id: str, parent_context) -> None:
    """§7.3.1: successor binding = parent binding, ``inherited_from`` = parent id.

    Never re-resolved at successor creation. A parent with no binding leaves the
    successor legacy (no binding), exactly as the parent is.
    """
    parent = parent_context if isinstance(parent_context, dict) else {}
    binding = parent.get("work_priority")
    if isinstance(binding, dict):
        context["work_priority"] = {**binding, "inherited_from": parent_task_id}
    else:
        context.pop("work_priority", None)


def clock_seconds() -> float:
    return time.perf_counter()
