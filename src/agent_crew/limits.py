"""Live project limits. Only names in this table can be configured."""
import json
import logging
from pathlib import Path
from threading import Lock

_LIMITS = {
    "same_file_lookup_seconds": (10, 1, 30),  # default, minimum, maximum
    "gemini_reserve_fraction": (0, 0, 1),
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
    path, settings = _load_settings(project_dir, warn_missing=True)
    if settings is None:
        return default
    value = settings.get(name, default)
    if type(value) in (int, float) and low <= value <= high:
        return value
    _warn_once(path, f"invalid {type(value).__name__} for {name}, expected a number in [{low}, {high}]")
    return default


_STRINGS = frozenset({"auto_first_extra_round"})


def _load_settings(project_dir, *, warn_missing):
    path = Path(project_dir) / "limits.json"
    try:
        if not warn_missing and not path.exists() and not path.is_symlink():
            return path, None
        if not path.is_file():
            raise OSError("missing or not a regular file")
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise TypeError("expected a JSON object")
        for key in settings.keys() - _LIMITS.keys() - _STRINGS:
            _warn_once(path, f"ignoring unknown limit {key!r}")
        return path, settings
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        _warn_once(path, f"{type(exc).__name__}: {exc}, using defaults")
        return path, None


def get_string_limit(project_dir, name):
    """Read one string setting at use time. Absent or empty returns None."""
    if name not in _STRINGS or not project_dir:
        return None
    path, settings = _load_settings(project_dir, warn_missing=False)
    if settings is None or name not in settings:
        return None
    value = settings[name]
    if isinstance(value, str):
        return value if value.strip() else None
    _warn_once(path, f"invalid {type(value).__name__} for {name}, expected a string")
    return None
