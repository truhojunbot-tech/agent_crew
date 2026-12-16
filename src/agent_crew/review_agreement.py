"""Per-PR-head review agreement log between required ChatGPT and advisory Gemini (#1268).

One JSONL row per ``(pr_number, head_sha)`` in
``~/.agent_crew/<project>/review_agreement.jsonl``. Updated atomically via
non-blocking flock + temp-file rename so concurrent ChatGPT and Gemini results
for the same PR head merge cleanly into a single row without losing either
verdict.

Required and watchdog paths NEVER perform JSONL file I/O or acquire the
agreement file lock directly. Instead they persist an idempotent event into
SQLite (``review_agreement_outbox``) and wake a shared background daemon
flusher. If the JSONL lock is contended or the server crashes before flush,
unflushed events stay durable in SQLite and are recovered idempotently on
retry or server restart.
"""
from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

REVIEW_AGREEMENT_FILENAME = "review_agreement.jsonl"
_REAL_VERDICTS = frozenset({"approve", "request_changes"})
_GEMINI_VERDICTS = frozenset({"approve", "request_changes", "error", "skipped"})
_CHATGPT_VERDICTS = frozenset({"approve", "request_changes", "error"})

_DEFAULT_LOCK_TIMEOUT_S = 0.25
_LOCK_POLL_INTERVAL_S = 0.01
_FLUSHER_RETRY_DELAY_S = 0.15
_FLUSHER_MAX_CONSECUTIVE_BUSY = 20

_write_lock = threading.Lock()


class AgreementLockBusy(RuntimeError):
    """Raised when the agreement JSONL lock is contended past its bounded timeout."""


def agreement_log_path(db_or_dir: str) -> str:
    """Resolve ``<state_dir>/review_agreement.jsonl`` from a DB path or dir."""
    raw = os.path.expanduser(str(db_or_dir or "").strip())
    if not raw or raw == ":memory:":
        return ""
    abs_path = os.path.abspath(raw)
    if os.path.isdir(abs_path):
        state_dir = abs_path
    elif abs_path.endswith((".db", ".sqlite", ".sqlite3")) or os.path.isfile(abs_path):
        state_dir = os.path.dirname(abs_path)
    else:
        state_dir = abs_path
    return os.path.join(state_dir, REVIEW_AGREEMENT_FILENAME)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_pr(pr_number: object) -> Optional[int]:
    if isinstance(pr_number, bool):
        return None
    if isinstance(pr_number, int) and pr_number > 0:
        return pr_number
    if isinstance(pr_number, str) and pr_number.strip().isdigit():
        val = int(pr_number.strip())
        return val if val > 0 else None
    return None


def _compute_agreed(chatgpt_verdict: Optional[str],
                    gemini_verdict: Optional[str]) -> Optional[bool]:
    if chatgpt_verdict in _REAL_VERDICTS and gemini_verdict in _REAL_VERDICTS:
        return chatgpt_verdict == gemini_verdict
    return None


def agreement_event_key(pr_number: object, head_sha: object, side: str,
                        task_id: Optional[str] = None) -> str:
    """Deterministic idempotency key for one agreement outbox event."""
    pr = _normalize_pr(pr_number)
    sha = str(head_sha or "").strip().lower()
    tid = str(task_id or "").strip()
    return f"{pr}:{sha}:{side}:{tid}"


def read_review_agreements(log_path: str) -> list[dict]:
    """Read all valid JSONL rows from ``log_path`` (empty list if missing)."""
    if not log_path or not os.path.exists(log_path):
        return []
    rows: list[dict] = []
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                logger.warning("review_agreement: skipping malformed JSONL line in %s", log_path)
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _acquire_file_lock_bounded(fd: int, timeout_s: float) -> None:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AgreementLockBusy("review_agreement lock busy") from exc
            time.sleep(min(_LOCK_POLL_INTERVAL_S, remaining))


def _normalize_event_payload(
    *,
    project: str,
    pr_number: object,
    head_sha: object,
    side: str,
    verdict: str,
    task_id: Optional[str] = None,
    finding_count: Optional[int] = None,
    reviewer: Optional[str] = None,
    repo: str = "",
    skip_reason: Optional[str] = None,
    error: Optional[str] = None,
    recorded_at: Optional[str] = None,
) -> Optional[dict]:
    pr = _normalize_pr(pr_number)
    sha = str(head_sha or "").strip().lower()
    if pr is None or not sha:
        return None
    if side == "gemini":
        norm_verdict = verdict if verdict in _GEMINI_VERDICTS else "error"
    elif side == "chatgpt":
        norm_verdict = verdict if verdict in _CHATGPT_VERDICTS else "error"
    else:
        raise ValueError(f"unknown agreement side {side!r}; expected 'chatgpt' or 'gemini'")
    return {
        "project": str(project or ""),
        "pr_number": pr,
        "head_sha": sha,
        "side": side,
        "verdict": norm_verdict,
        "task_id": str(task_id) if task_id else None,
        "finding_count": int(finding_count) if finding_count is not None else None,
        "reviewer": str(reviewer) if reviewer else None,
        "repo": str(repo or ""),
        "skip_reason": str(skip_reason) if skip_reason else None,
        "error": str(error)[:300] if error else None,
        "recorded_at": recorded_at or _utc_now_iso(),
    }


def _apply_event_to_rows(rows: list[dict], event: dict) -> dict:
    pr = _normalize_pr(event.get("pr_number"))
    sha = str(event.get("head_sha") or "").strip().lower()
    side = str(event.get("side") or "")
    norm_verdict = str(event.get("verdict") or "error")
    ts = str(event.get("recorded_at") or _utc_now_iso())
    project = str(event.get("project") or "")
    repo = str(event.get("repo") or "")
    task_id = event.get("task_id")
    finding_count = event.get("finding_count")
    reviewer = event.get("reviewer")
    skip_reason = event.get("skip_reason")
    error = event.get("error")

    target_idx: Optional[int] = None
    for idx, existing in enumerate(rows):
        if (_normalize_pr(existing.get("pr_number")) == pr
                and str(existing.get("head_sha") or "").strip().lower() == sha):
            target_idx = idx
            break

    if target_idx is not None:
        row = dict(rows[target_idx])
    else:
        row = {
            "project": project,
            "repo": repo,
            "pr_number": pr,
            "head_sha": sha,
            "chatgpt_task_id": None,
            "chatgpt_reviewer": None,
            "chatgpt_verdict": None,
            "chatgpt_finding_count": None,
            "chatgpt_recorded_at": None,
            "gemini_task_id": None,
            "gemini_verdict": None,
            "gemini_finding_count": None,
            "gemini_recorded_at": None,
            "gemini_skip_reason": None,
            "gemini_error": None,
            "agreed": None,
            "created_at": ts,
            "updated_at": ts,
        }

    if project and not row.get("project"):
        row["project"] = project
    if repo and not row.get("repo"):
        row["repo"] = repo

    if side == "chatgpt":
        row["chatgpt_task_id"] = task_id or row.get("chatgpt_task_id")
        if reviewer:
            row["chatgpt_reviewer"] = str(reviewer)
        row["chatgpt_verdict"] = norm_verdict
        if finding_count is not None:
            row["chatgpt_finding_count"] = int(finding_count)
        row["chatgpt_recorded_at"] = ts
    else:
        # Never let a replay/late skip overwrite an already-recorded verdict/error.
        if not (norm_verdict == "skipped"
                and row.get("gemini_verdict") in ("approve", "request_changes", "error")):
            row["gemini_task_id"] = task_id or row.get("gemini_task_id")
            row["gemini_verdict"] = norm_verdict
            if finding_count is not None:
                row["gemini_finding_count"] = int(finding_count)
            elif norm_verdict == "skipped":
                row["gemini_finding_count"] = 0
            row["gemini_recorded_at"] = ts
            row["gemini_skip_reason"] = skip_reason if norm_verdict == "skipped" else None
            row["gemini_error"] = str(error)[:300] if (norm_verdict == "error" and error) else None

    row["agreed"] = _compute_agreed(row.get("chatgpt_verdict"), row.get("gemini_verdict"))
    row["updated_at"] = ts

    if target_idx is not None:
        rows[target_idx] = row
    else:
        rows.append(row)
    return row


def _write_rows_locked(log_path: str, events: list[dict], *,
                       lock_timeout_s: float = _DEFAULT_LOCK_TIMEOUT_S) -> list[dict]:
    if not log_path or not events:
        return []
    parent = os.path.dirname(os.path.abspath(log_path))
    os.makedirs(parent, exist_ok=True)
    lock_path = os.path.join(parent, f".{REVIEW_AGREEMENT_FILENAME}.lock")

    timeout = max(0.0, float(lock_timeout_s))
    acquired = (_write_lock.acquire(blocking=False)
                if timeout == 0.0
                else _write_lock.acquire(timeout=timeout))
    if not acquired:
        raise AgreementLockBusy("review_agreement in-process lock busy")
    try:
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            _acquire_file_lock_bounded(lock_fh.fileno(), timeout)
            try:
                rows = read_review_agreements(log_path)
                updated = [_apply_event_to_rows(rows, ev) for ev in events]
                fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".review_agreement.")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                        for item in rows:
                            tmp_fh.write(json.dumps(item, sort_keys=False) + "\n")
                        tmp_fh.flush()
                    os.replace(tmp_path, log_path)
                except BaseException:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
                return updated
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    finally:
        _write_lock.release()


def record_review_agreement(
    log_path: str,
    *,
    project: str,
    pr_number: object,
    head_sha: object,
    side: str,
    verdict: str,
    task_id: Optional[str] = None,
    finding_count: Optional[int] = None,
    reviewer: Optional[str] = None,
    repo: str = "",
    skip_reason: Optional[str] = None,
    error: Optional[str] = None,
    recorded_at: Optional[str] = None,
    lock_timeout_s: float = _DEFAULT_LOCK_TIMEOUT_S,
) -> Optional[dict]:
    """Upsert one side (``chatgpt`` or ``gemini``) into the PR head's JSONL row.

    Uses bounded non-blocking lock acquisition so contention raises
    :class:`AgreementLockBusy` instead of hanging indefinitely.
    """
    if not log_path:
        return None
    event = _normalize_event_payload(
        project=project, pr_number=pr_number, head_sha=head_sha,
        side=side, verdict=verdict, task_id=task_id,
        finding_count=finding_count, reviewer=reviewer, repo=repo,
        skip_reason=skip_reason, error=error, recorded_at=recorded_at,
    )
    if event is None:
        return None
    updated = _write_rows_locked(log_path, [event], lock_timeout_s=lock_timeout_s)
    return updated[-1] if updated else None


def flush_review_agreement_outbox(
    db_or_queue: object,
    log_path: Optional[str] = None,
    *,
    lock_timeout_s: float = 0.05,
    limit: int = 100,
) -> int:
    """Drain unflushed rows from SQLite ``review_agreement_outbox`` into ``review_agreement.jsonl``.

    Idempotent and crash-recoverable: if the JSONL lock is busy, rows stay
    unflushed in SQLite and are retried on the next flush or server restart.
    Returns the number of outbox events flushed in this call.
    """
    db_path = (
        str(db_or_queue) if isinstance(db_or_queue, str)
        else str(getattr(db_or_queue, "_db_path", "") or "")
    )
    if not db_path or db_path == ":memory:" or not os.path.exists(db_path):
        return 0
    resolved_log = log_path or agreement_log_path(db_path)
    if not resolved_log:
        return 0

    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT event_key, payload FROM review_agreement_outbox "
            "WHERE flushed_at IS NULL ORDER BY created_at ASC LIMIT ?",
            (int(limit),),
        ).fetchall()
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()

    if not rows:
        return 0

    flushed = 0
    for row in rows:
        event_key = row["event_key"]
        payload_raw = row["payload"]
        try:
            event = json.loads(payload_raw)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            _mark_outbox_flushed(db_path, event_key, payload_raw)
            continue
        record_review_agreement(
            resolved_log,
            project=str(event.get("project") or ""),
            pr_number=event.get("pr_number"),
            head_sha=event.get("head_sha"),
            side=str(event.get("side") or ""),
            verdict=str(event.get("verdict") or "error"),
            task_id=event.get("task_id"),
            finding_count=event.get("finding_count"),
            reviewer=event.get("reviewer"),
            repo=str(event.get("repo") or ""),
            skip_reason=event.get("skip_reason"),
            error=event.get("error"),
            recorded_at=event.get("recorded_at"),
            lock_timeout_s=lock_timeout_s,
        )
        _mark_outbox_flushed(db_path, event_key, payload_raw)
        flushed += 1
    return flushed


def _mark_outbox_flushed(db_path: str, event_key: str, payload_raw: str) -> None:
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        conn.execute(
            "UPDATE review_agreement_outbox SET flushed_at = ? "
            "WHERE event_key = ? AND payload = ?",
            (time.time(), event_key, payload_raw),
        )
        conn.commit()
    finally:
        conn.close()


class _AgreementFlusher:
    """Shared non-blocking daemon worker that flushes SQLite outboxes off request paths."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pending: dict[tuple[str, str], int] = {}
        self._in_flight = False
        self._thread: Optional[threading.Thread] = None

    def _ensure_started_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run,
                name="agent-crew-review-agreement-flusher",
                daemon=True,
            )
            self._thread.start()

    def schedule(self, db_path: str, log_path: str) -> None:
        if not db_path or db_path == ":memory:" or not log_path:
            return
        with self._cond:
            self._pending[(db_path, log_path)] = 0
            self._ensure_started_locked()
            self._cond.notify()

    def wait_idle(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._pending or self._in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def _run(self) -> None:
        while True:
            retry_sleep = 0.0
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                items = list(self._pending.items())
                self._pending.clear()
                self._in_flight = True
            requeue: dict[tuple[str, str], int] = {}
            try:
                for (db_path, log_path), attempts in items:
                    try:
                        flush_review_agreement_outbox(
                            db_path, log_path, lock_timeout_s=0.05,
                        )
                    except AgreementLockBusy:
                        if attempts + 1 < _FLUSHER_MAX_CONSECUTIVE_BUSY:
                            requeue[(db_path, log_path)] = attempts + 1
                            retry_sleep = _FLUSHER_RETRY_DELAY_S
                        else:
                            logger.warning(
                                "review_agreement: lock stayed busy for %s; "
                                "events remain durable in outbox for later recovery",
                                log_path,
                            )
                    except (OSError, sqlite3.Error):
                        logger.debug("review_agreement: background flush skipped for %s",
                                     log_path, exc_info=True)
                    except Exception:
                        logger.exception("review_agreement: background flush failed for %s",
                                         log_path)
            finally:
                with self._cond:
                    for key, attempts in requeue.items():
                        self._pending.setdefault(key, attempts)
                    self._in_flight = False
                    self._cond.notify_all()
            if retry_sleep > 0:
                time.sleep(retry_sleep)


_flusher = _AgreementFlusher()


def trigger_agreement_flush(db_or_queue: object,
                            log_path: Optional[str] = None) -> None:
    """Non-blocking wake-up of the background agreement flusher (for recovery/ticks)."""
    db_path = (
        str(db_or_queue) if isinstance(db_or_queue, str)
        else str(getattr(db_or_queue, "_db_path", "") or "")
    )
    if not db_path or db_path == ":memory:":
        return
    resolved_log = log_path or agreement_log_path(db_path)
    if resolved_log:
        _flusher.schedule(db_path, resolved_log)


def wait_for_agreement_flushes(timeout: float = 2.0) -> bool:
    """Wait until currently scheduled background agreement flushes finish (for tests)."""
    return _flusher.wait_idle(timeout=timeout)


def enqueue_review_agreement(
    queue: object,
    *,
    project: str,
    pr_number: object,
    head_sha: object,
    side: str,
    verdict: str,
    task_id: Optional[str] = None,
    finding_count: Optional[int] = None,
    reviewer: Optional[str] = None,
    repo: str = "",
    skip_reason: Optional[str] = None,
    error: Optional[str] = None,
    recorded_at: Optional[str] = None,
    log_path: Optional[str] = None,
) -> Optional[dict]:
    """Durably enqueue an idempotent agreement event and flush it off-path.

    Never acquires the JSONL file lock or performs JSONL I/O on the caller's
    thread. Persists the event in ``queue``'s SQLite outbox table (surviving
    lock contention and crashes) and notifies the background flusher daemon.
    """
    event = _normalize_event_payload(
        project=project, pr_number=pr_number, head_sha=head_sha,
        side=side, verdict=verdict, task_id=task_id,
        finding_count=finding_count, reviewer=reviewer, repo=repo,
        skip_reason=skip_reason, error=error, recorded_at=recorded_at,
    )
    if event is None:
        return None
    db_path = str(getattr(queue, "_db_path", "") or "")
    resolved_log = log_path or agreement_log_path(db_path)
    if not resolved_log:
        return None
    key = agreement_event_key(event["pr_number"], event["head_sha"],
                              event["side"], event["task_id"])
    recorder = getattr(queue, "record_review_agreement_event", None)
    if callable(recorder):
        recorder(key, event)
        trigger_agreement_flush(db_path, resolved_log)
        return event
    return None
