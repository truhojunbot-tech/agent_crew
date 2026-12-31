"""Best-effort, per-project HTTP admission refusal log (#1549)."""

import fcntl
import json
import logging
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from agent_crew.memory_capture import _redact

logger = logging.getLogger(__name__)
_PROJECT_LIMIT = 50 * 1024 * 1024


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8", "backslashreplace")


def _json_float(text):
    # A syntactically valid number can overflow Python's float (e.g. 1e999).
    number = float(text)
    return number if math.isfinite(number) else text


def _decode(chunks):
    raw = b"".join(chunks)
    try:
        return _redact(json.loads(raw, parse_constant=str, parse_float=_json_float))
    except (ValueError, RecursionError):
        # FastAPI can reject a body before it has a JSON representation.
        return _redact(raw.decode("utf-8", "replace"))


def _object(value):
    return value if isinstance(value, dict) else {}


def _prefix(text, budget):
    """Fit the escaped UTF-8 text, excluding its enclosing quotes."""
    low, high = 0, min(len(text), budget)
    while low < high:
        mid = (low + high + 1) // 2
        if len(_encode(text[:mid])) - 2 <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def _bounded(body, limit, row, key, chunks, task=None):
    """Trim the redacted copy, preserving structured context wherever it fits."""
    size = sum(map(len, chunks))
    encoded = _encode(body)
    if max(size, len(encoded)) > limit:
        row["truncated"] = True
        row[f"{key}_original_bytes"] = size
    if len(encoded) <= limit:
        return body
    if task is not None:
        description = task.get("description")
        if isinstance(description, str):
            task["description"] = ""
            encoded = _encode(body)
            room = limit - len(encoded)
            if room >= 0:
                task["description"] = _prefix(description, room)
                return body
        if "context" in task:
            minimal = {"context": task["context"]}
            if task is not body:
                minimal = {"task": minimal}
            if len(_encode(minimal)) <= limit:
                return minimal
    return _prefix(encoded.decode(), limit - 2)


def _retained_bytes(directory: int, today: date) -> int:
    files = os.listdir(directory)
    new_day = f"{today}.jsonl" not in files
    cutoff = today - timedelta(days=90)
    total = 0
    for file in files:
        try:
            day = date.fromisoformat(file.removesuffix(".jsonl"))
        except ValueError:
            continue
        if file != f"{day}.jsonl":
            continue
        if new_day and day < cutoff:
            os.unlink(file, dir_fd=directory)
        else:
            total += os.stat(file, dir_fd=directory, follow_symlinks=False).st_size
    return total


class RefusalLog:
    def __init__(self, db_path: str):
        self.folder = Path(db_path).parent / "admission_refusals"
        self.warned_full = False

    def record(self, path: str, status: int, request: list[bytes], response: list[bytes]):
        answer = _decode(response)
        envelope = _object(answer)
        if status < 400 and not envelope.get("suppressed_by_pause"):
            return
        body = _decode(request)
        outer = _object(body)
        if path == "/work-intents/admit":
            if outer.get("task") is None:
                return
            task = _object(outer["task"])
        else:
            task = outer
        context = _object(task.get("context"))
        detail = envelope.get("detail")
        fields = _object(detail) or envelope
        validation = _object(detail[0]) if isinstance(detail, list) and detail else {}
        now = datetime.now(timezone.utc)
        row = {
            "time": now.isoformat(), "path": path, "status": status,
            "error": fields.get("error") or validation.get("type") or (
                "suppressed_by_pause" if status == 200 else None),
            "reason": fields.get("reason") or fields.get("message") or validation.get("msg") or detail,
            "blocking_task_id": fields.get("blocking_task_id") or fields.get("existing_task_id"),
            "task_id": fields.get("task_id") or task.get("task_id"),
            "issue": outer.get("issue") or context.get("issue") or context.get("issue_number"),
            "pr_number": task.get("pr_number") or context.get("pr_number"),
        }
        # Invalid inputs and echoed validation errors must not bypass the body limits.
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                row[key] = None
            elif isinstance(value, str):
                row[key] = value[:1024]
        row["request"] = _bounded(body, 64 * 1024, row, "request", request, task)
        row["response"] = _bounded(answer, 16 * 1024, row, "response", response)
        self._append(now.date(), _encode(row) + b"\n")
        return row

    def _append(self, today: date, line: bytes):
        self.folder.mkdir(mode=0o700, exist_ok=True)
        directory = os.open(self.folder, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # Serialize retention, quota and append across threads and server processes.
            fcntl.flock(directory, fcntl.LOCK_EX)
            mode = os.fstat(directory).st_mode
            if mode & 0o077:
                os.fchmod(directory, mode & 0o700)
            if _retained_bytes(directory, today) + len(line) > _PROJECT_LIMIT:
                if not self.warned_full:
                    logger.warning("admission refusal log size limit reached in %s", self.folder)
                    self.warned_full = True
                return
            self.warned_full = False
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
            fd = os.open(f"{today}.jsonl", flags, 0o600, dir_fd=directory)
            try:
                if os.fstat(fd).st_mode & 0o077:
                    os.fchmod(fd, 0o600)
                written = os.write(fd, line)
                if written != len(line):
                    os.ftruncate(fd, os.fstat(fd).st_size - written)
                    raise OSError("short refusal log write")
            finally:
                os.close(fd)
        finally:
            os.close(directory)
