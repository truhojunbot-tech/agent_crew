"""Test double of alfred's ``tools/priority_drift.py`` resolver surface (alfred#405 O01).

⛔Fixture only. agent_crew loads it from a file path through
  ``AGENT_CREW_PRIORITY_RESOLVER`` exactly as production loads alfred's file;
  nothing under ``src/agent_crew`` imports or re-implements it.

The contract is alfred PR #680 head ``e0cc71cc44d8ff762cc9853cb761cf4154940775``:
``resolve_work(snapshot, key, *, now)``, ``claim_admitted(resolution, task, *,
point)``, ``to_queue(level)``, ``RESOLUTION_TTL_S``,
``collect_resolver_snapshot()``. ``claim_admitted`` is that revision's §6.4
table verbatim. ``resolve_work`` reads a pre-parsed snapshot instead of the #44
body (parsing is alfred's C1 and is tested there):

    snapshot = {"ssot": {"rows": {"agent_crew#1": {"disposition": "ACTIVE",
                                                   "level": "P1"}},
                         "standing": {"repo": "STOP"}, "as_of": "<iso>"},
                "revision": "sha256:...", "as_of": "<iso>", "fetched_at": <datetime>}
"""
from datetime import datetime

WORK_PRIORITY = ("P0", "P1", "P2", "P3", "P4")
QUEUE_PRIORITY = {"P0": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5}
TYPED_UNKNOWN = ("UNKNOWN", "MALFORMED", "CONFLICT")
RESOLUTION_TTL_S = 900
SSOT_MAX_AGE_SECONDS = 24 * 3600
PROTECTIVE_CLASSES = {"protective", "reconcile", "stop_path"}

#: Tests may replace this with a callable returning a snapshot (or raising).
SNAPSHOT_SOURCE = None


class PriorityBoundaryError(ValueError):
    pass


def to_queue(level):
    if not isinstance(level, str) or level not in QUEUE_PRIORITY:
        raise PriorityBoundaryError(f"not a work_priority: {level!r}")
    return QUEUE_PRIORITY[level]


def collect_resolver_snapshot():
    return SNAPSHOT_SOURCE() if callable(SNAPSHOT_SOURCE) else None


def _as_datetime(value):
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def resolve_work(snapshot, key, *, now, projections=None):
    ssot = (snapshot or {}).get("ssot") if isinstance(snapshot, dict) else None
    res = {"key": key, "work_priority": "UNKNOWN", "queue_priority": None,
           "disposition": "UNKNOWN", "disposition_conflict": [], "repo_stop": False,
           "authority_state": "UNAVAILABLE",
           "source": {"kind": "none", "revision": None, "fetched_at": None},
           "projection_drift": []}
    if not isinstance(ssot, dict):
        return res
    fetched = _as_datetime(snapshot.get("fetched_at"))
    res["source"].update({"revision": snapshot.get("revision"),
                          "fetched_at": fetched.isoformat() if fetched else None})
    repo = str(key).split("#", 1)[0]
    standing = (ssot.get("standing") or {}).get(repo)
    res["repo_stop"] = standing in {"STOP", "KILL"}
    row = (ssot.get("rows") or {}).get(key)
    state = "CURRENT"
    if row is not None:
        disposition, level = row.get("disposition", "UNKNOWN"), row.get("level", "UNKNOWN")
        res["source"]["kind"] = "row"
        res["disposition_conflict"] = list(row.get("conflict") or [])
    elif standing is not None:
        disposition, level = standing, "UNKNOWN"
        res["source"]["kind"] = "standing"
    else:
        disposition, level, state = "UNKNOWN", "UNKNOWN", "NO_ROW"
    as_of = _as_datetime(ssot.get("as_of"))
    if (fetched is None or not 0 <= (now - fetched).total_seconds() <= RESOLUTION_TTL_S
            or as_of is None or not 0 <= (now - as_of).total_seconds() <= SSOT_MAX_AGE_SECONDS):
        state = "STALE"
    res.update({"work_priority": level, "queue_priority": QUEUE_PRIORITY.get(level),
                "disposition": disposition, "authority_state": state})
    return res


def claim_admitted(resolution, task, *, point):
    """alfred PR #680 @ e0cc71cc ``claim_admitted``, verbatim."""
    del point
    context = task.get("context") or {}
    binding = context.get("work_priority") if isinstance(context.get("work_priority"), dict) else None
    status = str(task.get("status") or "pending").lower()
    task_type = str(task.get("task_type") or "").lower()
    if task.get("scope_validated") is True and context.get("work_class") in PROTECTIVE_CLASSES:
        work_class = "protective"
    elif task_type in {"review", "test"}:
        work_class = "review"
    else:
        work_class = "implement"
    disposition = resolution.get("disposition")
    state = resolution.get("authority_state")
    stop = resolution.get("repo_stop") or disposition in {"STOP", "KILL"}
    if status in {"in_progress", "claimed", "running"}:
        return "continue", "STOP_RUNNING_TASK" if stop else "OK"
    if task.get("scope_validated") is False:
        return "hold", "TARGET_BINDING_UNVERIFIED"
    if stop:
        if work_class == "protective" and context.get("work_class") == "stop_path":
            return "allow", "STOP_PATH"
        return "refuse", "CLAIM_REFUSED_STOP"
    unknown = None
    if state != "CURRENT":
        unknown = state or "UNAVAILABLE"
    elif disposition not in {"ACTIVE", "CURRENT-LOWER-PRIORITY", "PARK", "DEFER"}:
        unknown = "DISPOSITION_UNKNOWN"
    elif resolution.get("disposition_conflict") and disposition not in {"PARK", "DEFER"}:
        unknown = "DISPOSITION_CONFLICT"
    elif binding and binding.get("resolved_at"):
        fetched = _as_datetime((resolution.get("source") or {}).get("fetched_at"))
        bound = _as_datetime(binding["resolved_at"])
        if fetched is None or (bound is not None and fetched < bound):
            unknown = "SNAPSHOT_OLDER_THAN_BINDING"
    if unknown:
        return ("hold", f"CLAIM_HELD_AUTHORITY_{unknown}") if work_class == "implement" \
            else ("allow", f"AUTHORITY_{unknown}")
    if disposition in {"PARK", "DEFER"}:
        return ("hold", f"CLAIM_HELD_{disposition}") if work_class == "implement" \
            else ("allow", f"DISPOSITION_{disposition}")
    level = resolution.get("work_priority")
    if level not in WORK_PRIORITY:
        if binding and binding.get("level") in WORK_PRIORITY:
            return ("hold", "BINDING_UNVERIFIED") if work_class == "implement" \
                else ("allow", "BINDING_UNVERIFIED")
        return "allow", f"PRIORITY_{level if level in TYPED_UNKNOWN else 'UNKNOWN'}"
    return "allow", "OK"
