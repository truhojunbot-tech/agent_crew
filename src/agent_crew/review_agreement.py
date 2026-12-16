"""Per-PR-head review agreement log between required ChatGPT and advisory Gemini (#1268).

One JSONL row per ``(pr_number, head_sha)`` in
``~/.agent_crew/<project>/review_agreement.jsonl``. Updated atomically via
flock + temp-file rename so concurrent ChatGPT and Gemini results for the same
PR head merge cleanly into a single row without losing either verdict.

Best-effort telemetry: callers wrap writes so an I/O failure can never block,
delay, or fail a review submission or merge.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

REVIEW_AGREEMENT_FILENAME = "review_agreement.jsonl"
_REAL_VERDICTS = frozenset({"approve", "request_changes"})
_GEMINI_VERDICTS = frozenset({"approve", "request_changes", "error", "skipped"})
_CHATGPT_VERDICTS = frozenset({"approve", "request_changes", "error"})

_write_lock = threading.Lock()


def agreement_log_path(db_or_dir: str) -> str:
    """Resolve ``<state_dir>/review_agreement.jsonl`` from a DB path or dir."""
    raw = os.path.expanduser(str(db_or_dir or "").strip())
    if not raw:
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
) -> Optional[dict]:
    """Upsert one side (``chatgpt`` or ``gemini``) into the PR head's JSONL row.

    Returns the updated row dict, or ``None`` if inputs are incomplete (e.g.
    missing ``log_path``, ``pr_number``, or ``head_sha``).
    """
    if not log_path:
        return None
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

    ts = recorded_at or _utc_now_iso()
    parent = os.path.dirname(os.path.abspath(log_path))
    os.makedirs(parent, exist_ok=True)
    lock_path = os.path.join(parent, f".{REVIEW_AGREEMENT_FILENAME}.lock")

    with _write_lock:
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                rows = read_review_agreements(log_path)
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
                        "project": str(project or ""),
                        "repo": str(repo or ""),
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
                    row["project"] = str(project)
                if repo and not row.get("repo"):
                    row["repo"] = str(repo)

                if side == "chatgpt":
                    row["chatgpt_task_id"] = task_id or row.get("chatgpt_task_id")
                    if reviewer:
                        row["chatgpt_reviewer"] = str(reviewer)
                    row["chatgpt_verdict"] = norm_verdict
                    if finding_count is not None:
                        row["chatgpt_finding_count"] = int(finding_count)
                    row["chatgpt_recorded_at"] = ts
                else:
                    # Never let a replay skip overwrite an already-recorded verdict/error.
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
                return row
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
