"""Live project limits. Only names in this table can be configured."""
import json
import logging
from pathlib import Path
from threading import Lock

_LIMITS = {
    "same_file_lookup_seconds": (10, 1, 30),  # default, minimum, maximum
    "gemini_reserve_fraction": (0, 0, 1),
    "gemini_limit_wait_seconds": (1800, 60, 21600),
}
_reported = set()
_lock = Lock()


def _warn_once(path, fault):
    with _lock:
        if (path, fault) in _reported:
            return
        _reported.add((path, fault))
    logging.getLogger(__name__).warning("%s: %s", path, fault)


def get_limit(project_dir, name):
    """Read one limit at use time. Return None for unregistered names."""
    if name not in _LIMITS:
        return None
    default, low, high = _LIMITS[name]
    if project_dir is None:
        return default
    path = Path(project_dir) / "limits.json"
    try:
        if not path.is_file():
            raise OSError("missing or not a regular file")
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise TypeError("expected a JSON object")
        for key in settings.keys() - _LIMITS.keys():
            _warn_once(path, f"ignoring unknown limit {key!r}")
        value = settings.get(name, default)
        if type(value) in (int, float) and low <= value <= high:
            return value
        _warn_once(path, f"invalid {type(value).__name__} for {name}, expected a number in [{low}, {high}]")
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        _warn_once(path, f"{type(exc).__name__}: {exc}, using defaults")
    return default
