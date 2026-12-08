"""Audited repair for missing ``task_attribution`` rows (#1179).

Reconstructs a missing ``task_attribution`` row *solely* from independently
authenticated, attempt-bound execution evidence fetched by the repair itself:

1. The ``tasks`` row and current-attempt ``task_exec_events`` rows inside the
   project's SQLite DB (``claimed``, ``dispatched``, ``result`` /
   ``dispatcher_failed`` / ``force_failed``: agent, role, build_commit,
   channel, dispatch_attempt, timestamps, outcome).
2. Registered project runtime dispatch/server logs directly inside the DB's
   own runtime directory (``dispatch_*.log``, ``server.log``; symlinks escaping
   the runtime directory are rejected). Logs corroborate or contradict DB
   evidence and may supply ``worktree_path``; they NEVER establish ``agent`` or
   execution proof when the DB itself lacks authenticated claim/dispatch proof.
3. GitHub PR evidence fetched directly via ``gh api`` for the task's exact
   ``repo`` and ``pr_number`` (head SHA, head branch ref, PR commits, and
   canonical ``base.repo.full_name``). Full 40-hex SHA equality only — prefix
   matches are rejected.

Fail-closed invariants:
- Caller arguments are ONLY selectors or cross-check hints, NEVER proof.
  Untrusted hints (including ``context.agent_override``,
  ``context.implementer_agent``, or caller-provided expected SHAs/branches)
  never fill missing evidence and never override or mask a conflicting
  authenticated source; any contradiction between a hint and fetched evidence
  is a refusal.
- Missing PR evidence (for implementer tasks or any task with a ``pr_number``),
  any contradiction between authenticated sources, unauthenticated log paths,
  malformed/short SHAs, or cross-attempt mismatches all refuse fail-closed.
- DB evidence read, attempt/snapshot revalidation, absence check, and atomic
  ``INSERT INTO task_attribution`` + ``attribution_repaired`` audit event run
  in ONE ``BEGIN IMMEDIATE`` transaction. If the task row, ``attempt_id``, or
  execution events changed after external probing, the transaction rolls back,
  preserves any existing row untouched, and refuses (``stale_task_snapshot``).
- Never overwrites an existing ``task_attribution`` row: concurrent or repeated
  runs on an unchanged attempt produce one row, one audit event, and an
  idempotent ``noop`` receipt.
"""

from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from agent_crew.context_identity import CONTEXT_SCHEMA_VERSION
from agent_crew.protocol import RESULT_BRANCH_CONTEXT_KEY, RESULT_COMMIT_CONTEXT_KEY
from agent_crew.queue import (
    TERMINAL_TASK_STATUSES,
    TaskQueue,
    _normalize_risk_declaration,
    retry_on_sqlite_lock,
)
from agent_crew.risk_tier import RISK_DECLARATION_FIELDS

AUDIT_EVENT_NAME = "attribution_repaired"

#: Channels whose name uniquely identifies the executing provider.
#: Generic channels (``api``, ``tmux_pane``) carry no provider identity.
CHANNEL_TO_AGENT: Mapping[str, str] = {
    "claude_p": "claude",
    "codex_exec": "codex",
    "gemini_cli": "gemini",
    "claude_cloud": "claude_cloud",
    "chatgpt_review": "chatgpt",
    "chatgpt_pr": "chatgpt",
}

#: Deterministic role mapping for standard non-discuss task types, used only
#: when execution is already authenticated in the DB and no explicit role
#: contradicts it.
TASK_TYPE_TO_ROLE: Mapping[str, str] = {
    "implement": "implementer",
    "review": "reviewer",
    "test": "tester",
}

_DISPATCH_LINE_RE = re.compile(
    r"dispatcher:\s+(?P<agent>[A-Za-z0-9_.-]+)\s+"
    r"task=(?P<task_id>\S+)\s+"
    r"role=(?P<role>[A-Za-z0-9_.-]+)\s+"
    r"wt=(?P<wt>.+?)\s+"
    r"timeout=(?P<timeout>[0-9.]+)s"
)
_WORKTREE_PREPARED_RE = re.compile(
    r"dispatcher:\s+worktree prepared for\s+(?P<role>[A-Za-z0-9_.-]+)\s+"
    r"task_id=(?P<task_id>\S+)\s+"
    r"branch=(?P<branch>\S+)\s+"
    r"at\s+(?P<sha>\S+)"
)
_DISPATCH_LOG_HEADER_RE = re.compile(
    r"^TASK\s+(?P<task_id>\S+)\s+\|\s+(?P<role>[A-Za-z0-9_.-]+)\s+\|\s+"
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})$"
)
_LOG_PREFIX_TS_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2})(?:[.,]\d+)?(?P<tz>Z|[+-]\d{2}:?\d{2})?"
)
_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REGISTERED_LOG_BASENAME_RE = re.compile(r"^(?:dispatch_[A-Za-z0-9_.-]+\.log|server\.log)$")

#: Columns of ``tasks`` that define the task's execution generation / snapshot.
_SNAPSHOT_TASK_COLUMNS: tuple[str, ...] = (
    "task_id",
    "project",
    "task_type",
    "branch",
    "status",
    "pr_number",
    "context",
    "error_info",
    "claimed_at",
    "claimed_by_role",
    "claimed_by_agent",
    "claimed_via",
    "claim_build_commit",
    "dispatched_at",
    "dispatch_channel",
    "dispatch_agent",
    "dispatch_target",
    "dispatch_attempt",
    "result_posted_at",
    "status_changed_at",
)

#: Clock skew allowance (seconds) when matching registered disk log timestamps
#: against DB attempt timestamps.
_LOG_ATTEMPT_SKEW_S = 5.0


@dataclass
class AttributionRepairRefused(Exception):
    """Raised when attribution cannot be proved cleanly from authenticated evidence."""

    task_id: str
    reason: str
    missing_fields: list[str]
    contradictions: list[dict[str, Any]]
    receipt: dict[str, Any]

    def __str__(self) -> str:
        parts = [f"attribution repair refused for {self.task_id}: {self.reason}"]
        if self.missing_fields:
            parts.append(f"missing={','.join(self.missing_fields)}")
        if self.contradictions:
            fields = ",".join(sorted({c["field"] for c in self.contradictions}))
            parts.append(f"contradictions={fields}")
        return " ".join(parts)


@dataclass(frozen=True)
class PrEvidence:
    """Authenticated PR metadata fetched directly from GitHub via ``gh api``."""

    repo: str
    pr_number: int
    head_sha: str
    head_ref: str
    commits: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class TaskSnapshot:
    """Consistent in-transaction DB snapshot for a single task generation."""

    existing_attribution: Optional[dict[str, Any]]
    task_dict: Optional[dict[str, Any]]
    all_exec_rows: tuple[dict[str, Any], ...]
    current_attempt_exec_rows: tuple[dict[str, Any], ...]
    attempt_id: dict[str, Any]
    snapshot_digest: str
    last_requeued_at: Optional[float]


def _receipt_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_full_sha(value: Optional[str]) -> Optional[str]:
    cand = (value or "").strip().lower()
    if not cand or not _FULL_SHA_RE.fullmatch(cand):
        return None
    return cand


def _sha_matches_exact(candidate: str, commits: Sequence[str]) -> bool:
    """Exact 40-hex SHA equality only — prefix matches are never accepted."""
    cand = _normalize_full_sha(candidate)
    if cand is None:
        return False
    for sha in commits:
        norm = _normalize_full_sha(sha)
        if norm is not None and norm == cand:
            return True
    return False


def _normalize_repo_slug(raw: Optional[str]) -> Optional[str]:
    text = (raw or "").strip()
    if not text:
        return None
    m = re.match(
        r"^(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)"
        r"(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
        text,
    )
    if m:
        text = m.group("slug")
    if text.endswith(".git"):
        text = text[:-4]
    if not _REPO_SLUG_RE.fullmatch(text):
        return None
    return text


def _agent_from_channel(channel: Optional[str]) -> Optional[str]:
    ch = (channel or "").strip().lower()
    if not ch:
        return None
    if ch in CHANNEL_TO_AGENT:
        return CHANNEL_TO_AGENT[ch]
    if ch.endswith("_cli") and len(ch) > 4:
        return ch[:-4]
    return None


def _parse_log_timestamp(raw_line: str) -> Optional[float]:
    m = _LOG_PREFIX_TS_RE.match(raw_line.strip())
    if not m:
        return None
    ts_str = m.group("ts").replace("T", " ")
    tz_str = m.group("tz") or ""
    try:
        dt = _dt.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        if tz_str == "Z":
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        elif tz_str:
            sign = 1 if tz_str[0] == "+" else -1
            body = tz_str[1:].replace(":", "")
            offset = _dt.timedelta(hours=int(body[:2]), minutes=int(body[2:4]))
            dt = dt.replace(tzinfo=_dt.timezone(sign * offset))
        return dt.timestamp()
    except ValueError:
        return None


def _is_registered_runtime_log(db_path: str, candidate: str) -> Optional[str]:
    """Return canonical path iff ``candidate`` is a registered runtime log inside DB dir."""
    if not candidate:
        return None
    db_dir = os.path.realpath(os.path.dirname(os.path.abspath(db_path)))
    expanded = os.path.abspath(os.path.expanduser(candidate))
    real = os.path.realpath(expanded)
    # Require direct containment inside the registered project runtime directory
    # (no parent traversal, no symlink escape, no arbitrary /tmp text files).
    if os.path.dirname(real) != db_dir:
        return None
    if not _REGISTERED_LOG_BASENAME_RE.fullmatch(os.path.basename(real)):
        return None
    if not os.path.isfile(real):
        return None
    return real


def _discover_registered_dispatch_logs(
    db_path: str,
    selector_logs: Optional[Sequence[str]] = None,
) -> tuple[list[str], list[str]]:
    """Discover registered runtime logs inside the DB directory.

    Returns ``(registered_paths, rejected_unauthenticated_paths)``.
    Caller-supplied ``selector_logs`` may ONLY select registered runtime logs
    within the DB's own runtime directory; any path outside that directory or
    with a non-registered filename is rejected as unauthenticated.
    """
    db_dir = os.path.realpath(os.path.dirname(os.path.abspath(db_path)))
    found: list[str] = []
    seen: set[str] = set()
    rejected: list[str] = []

    def _add_registered(path: str) -> bool:
        real = _is_registered_runtime_log(db_path, path)
        if real is None:
            return False
        if real not in seen:
            seen.add(real)
            found.append(real)
        return True

    for path in sorted(glob.glob(os.path.join(db_dir, "dispatch_*.log"))):
        _add_registered(path)
    _add_registered(os.path.join(db_dir, "server.log"))

    for raw in selector_logs or ():
        if not raw:
            continue
        if not _add_registered(raw):
            rejected.append(str(raw))

    return found, rejected


def _scan_dispatch_logs(
    task_id: str,
    log_paths: Sequence[str],
    *,
    last_requeued_at: Optional[float] = None,
    attempt_start_at: Optional[float] = None,
    attempt_end_at: Optional[float] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Extract attempt-bound observations from registered runtime logs."""
    obs: dict[str, list[dict[str, Any]]] = {
        "agent": [],
        "role": [],
        "worktree_path": [],
        "git_branch": [],
        "started_at": [],
    }
    was_requeued = last_requeued_at is not None

    def _in_attempt_window(line_ts: Optional[float]) -> bool:
        if line_ts is None:
            # If the task was requeued, an untimestamped line cannot be proved
            # to belong to the current attempt rather than a prior attempt.
            return not was_requeued
        if last_requeued_at is not None and line_ts < (last_requeued_at - _LOG_ATTEMPT_SKEW_S):
            return False
        if attempt_start_at is not None and line_ts < (attempt_start_at - 300.0):
            return False
        if attempt_end_at is not None and line_ts > (attempt_end_at + 300.0):
            return False
        return True

    for path in log_paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for lineno, raw_line in enumerate(fh, 1):
                    if task_id not in raw_line:
                        continue
                    line = raw_line.strip()
                    src = f"runtime_log:{path}:{lineno}"
                    m = _DISPATCH_LINE_RE.search(line)
                    if m and m.group("task_id") == task_id:
                        line_ts = _parse_log_timestamp(line)
                        if not _in_attempt_window(line_ts):
                            continue
                        obs["agent"].append({"value": m.group("agent").strip(), "source": src})
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        wt = m.group("wt").strip()
                        if wt:
                            obs["worktree_path"].append({"value": wt, "source": src})
                        continue
                    m = _WORKTREE_PREPARED_RE.search(line)
                    if m and m.group("task_id") == task_id:
                        line_ts = _parse_log_timestamp(line)
                        if not _in_attempt_window(line_ts):
                            continue
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        branch = m.group("branch").strip()
                        if branch and branch != "(none)":
                            obs["git_branch"].append({"value": branch, "source": src})
                        continue
                    m = _DISPATCH_LOG_HEADER_RE.match(line)
                    if m and m.group("task_id") == task_id:
                        hdr_ts: Optional[float] = None
                        try:
                            dt = _dt.datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S")
                            hdr_ts = dt.timestamp()
                        except ValueError:
                            hdr_ts = None
                        if not _in_attempt_window(hdr_ts):
                            continue
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        if hdr_ts is not None:
                            obs["started_at"].append({"value": hdr_ts, "source": src})
        except OSError:
            continue
    return obs


def _git_output(repo_path: str, *args: str) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_path, *args],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _fetch_pr_evidence_gh(repo: str, pr_number: int) -> Optional[PrEvidence]:
    """Fetch authenticated PR head/branch/repo/commits directly from GitHub via ``gh api``."""
    slug = _normalize_repo_slug(repo)
    if not slug or not pr_number or int(pr_number) <= 0:
        return None
    pr_num = int(pr_number)
    pr_endpoint = f"repos/{slug}/pulls/{pr_num}"
    commits_endpoint = f"repos/{slug}/pulls/{pr_num}/commits"
    try:
        pr_proc = subprocess.run(
            ["gh", "api", pr_endpoint],
            capture_output=True, text=True, timeout=15,
        )
        if pr_proc.returncode != 0 or not pr_proc.stdout.strip():
            return None
        pr_data = json.loads(pr_proc.stdout)
        if not isinstance(pr_data, dict):
            return None
        head_obj = pr_data.get("head") if isinstance(pr_data.get("head"), dict) else {}
        base_obj = pr_data.get("base") if isinstance(pr_data.get("base"), dict) else {}
        base_repo_obj = base_obj.get("repo") if isinstance(base_obj.get("repo"), dict) else {}
        head_sha = _normalize_full_sha(head_obj.get("sha"))
        head_ref = str(head_obj.get("ref") or "").strip()
        fetched_repo = _normalize_repo_slug(base_repo_obj.get("full_name") or slug)
        fetched_num = pr_data.get("number")
        if head_sha is None or not head_ref or fetched_repo is None:
            return None
        if fetched_num is not None and int(fetched_num) != pr_num:
            return None

        c_proc = subprocess.run(
            ["gh", "api", commits_endpoint, "--paginate", "--jq", ".[].sha"],
            capture_output=True, text=True, timeout=15,
        )
        if c_proc.returncode != 0:
            return None
        commits: list[str] = []
        for line in c_proc.stdout.splitlines():
            sha = _normalize_full_sha(line)
            if sha is not None and sha not in commits:
                commits.append(sha)
        if not commits or head_sha not in commits:
            return None
        return PrEvidence(
            repo=fetched_repo,
            pr_number=pr_num,
            head_sha=head_sha,
            head_ref=head_ref,
            commits=tuple(commits),
            sources=(f"gh:{pr_endpoint}", f"gh:{commits_endpoint}"),
        )
    except Exception:
        return None


def _resolve_consistent_value(
    field: str,
    observations: Sequence[dict[str, Any]],
    contradictions: list[dict[str, Any]],
    *,
    normalize_lower: bool = False,
) -> tuple[Optional[str], list[str]]:
    """Require all authenticated observations for ``field`` to agree."""
    cleaned: list[tuple[str, str, str]] = []
    for item in observations:
        raw = str(item.get("value") or "").strip()
        if not raw:
            continue
        norm = raw.lower() if normalize_lower else raw
        cleaned.append((raw, norm, str(item["source"])))
    if not cleaned:
        return None, []
    distinct_norms = {norm for _, norm, _ in cleaned}
    if len(distinct_norms) > 1:
        contradictions.append({
            "field": field,
            "observations": [
                {"value": raw, "source": src} for raw, _, src in cleaned
            ],
        })
        return None, [src for _, _, src in cleaned]
    sources: list[str] = []
    for _, _, src in cleaned:
        if src not in sources:
            sources.append(src)
    return cleaned[0][0], sources


def _read_task_snapshot(conn, task_id: str) -> TaskSnapshot:
    """Read a consistent generation snapshot of ``tasks``, ``task_exec_events``,
    and ``task_attribution`` on an already-open transaction.
    """
    existing_row = conn.execute(
        "SELECT * FROM task_attribution WHERE task_id = ?", (task_id,)
    ).fetchone()
    existing_dict = dict(existing_row) if existing_row is not None else None

    task_row = conn.execute(
        "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
    ).fetchone()
    task_dict = dict(task_row) if task_row is not None else None

    exec_rows = [
        {
            "event_id": r["event_id"],
            "event": r["event"],
            "at": r["at"],
            "fields": json.loads(r["fields"] or "{}"),
        }
        for r in conn.execute(
            "SELECT event_id, event, at, fields FROM task_exec_events "
            "WHERE task_id = ? ORDER BY event_id ASC",
            (task_id,),
        ).fetchall()
    ]

    # Exclude repair audit events from generation comparison so concurrent
    # idempotent repair runs see the same underlying execution generation.
    non_audit_rows = [ev for ev in exec_rows if ev["event"] != AUDIT_EVENT_NAME]

    last_requeue_idx = -1
    last_requeue_event_id: Optional[int] = None
    last_requeued_at: Optional[float] = None
    requeue_count = 0
    for idx, ev in enumerate(non_audit_rows):
        if ev["event"] == "requeued":
            last_requeue_idx = idx
            last_requeue_event_id = int(ev["event_id"])
            last_requeued_at = float(ev["at"])
            requeue_count += 1

    current_attempt_rows = (
        non_audit_rows[last_requeue_idx + 1 :] if last_requeue_idx >= 0 else list(non_audit_rows)
    )

    claim_events = [ev for ev in current_attempt_rows if ev["event"] == "claimed"]
    dispatch_events = [ev for ev in current_attempt_rows if ev["event"] == "dispatched"]
    end_events = [
        ev for ev in current_attempt_rows
        if ev["event"] in ("result", "dispatcher_failed", "force_failed")
    ]

    attempt_id = {
        "dispatch_attempt": int((task_dict or {}).get("dispatch_attempt") or 0),
        "requeue_count": requeue_count,
        "last_requeue_event_id": last_requeue_event_id,
        "claim_event_id": int(claim_events[-1]["event_id"]) if claim_events else None,
        "dispatch_event_id": int(dispatch_events[-1]["event_id"]) if dispatch_events else None,
        "end_event_id": int(end_events[-1]["event_id"]) if end_events else None,
    }

    digest_payload = {
        "task": (
            {col: task_dict.get(col) for col in _SNAPSHOT_TASK_COLUMNS}
            if task_dict is not None
            else None
        ),
        "attempt_id": attempt_id,
        "exec_events": non_audit_rows,
    }
    snapshot_digest = _receipt_hash(digest_payload)

    return TaskSnapshot(
        existing_attribution=existing_dict,
        task_dict=task_dict,
        all_exec_rows=tuple(exec_rows),
        current_attempt_exec_rows=tuple(current_attempt_rows),
        attempt_id=attempt_id,
        snapshot_digest=snapshot_digest,
        last_requeued_at=last_requeued_at,
    )


def _extract_selectors(task_dict: Mapping[str, Any]) -> tuple[Optional[int], Optional[str], Optional[str], dict[str, Any], dict[str, Any]]:
    try:
        task_context = json.loads(task_dict.get("context") or "{}")
        if not isinstance(task_context, dict):
            task_context = {}
    except Exception:
        task_context = {}
    try:
        error_info = json.loads(task_dict.get("error_info") or "{}")
        if not isinstance(error_info, dict):
            error_info = {}
    except Exception:
        error_info = {}

    raw_task_pr = task_dict.get("pr_number")
    raw_ctx_pr = task_context.get("pr_number")
    pr_number: Optional[int] = None
    for raw in (raw_task_pr, raw_ctx_pr):
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            pr_number = raw
            break
        if isinstance(raw, str) and raw.strip().isdigit() and int(raw.strip()) > 0:
            pr_number = int(raw.strip())
            break

    repo_slug = _normalize_repo_slug(str(task_context.get("repo") or ""))
    result_commit = str(task_context.get(RESULT_COMMIT_CONTEXT_KEY) or "").strip() or None
    return pr_number, repo_slug, result_commit, task_context, error_info


def _evaluate_evidence(
    task_id: str,
    snapshot: TaskSnapshot,
    *,
    log_paths: Sequence[str],
    rejected_logs: Sequence[str],
    log_obs: Mapping[str, list[dict[str, Any]]],
    pr_evidence: Optional[PrEvidence],
    repo_path: Optional[str],
    expected_commits: Sequence[str],
    expected_branch: Optional[str],
    expected_agent: Optional[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[str], list[dict[str, Any]]]:
    """Validate and assemble attribution fields from authenticated evidence.

    Returns ``(repaired_fields, sources, provenance, evidence_checked,
    declaration, missing_fields, contradictions)``.
    """
    assert snapshot.task_dict is not None
    task_dict = snapshot.task_dict
    exec_rows = snapshot.current_attempt_exec_rows
    pr_number, repo_slug, raw_result_commit, task_context, error_info = _extract_selectors(task_dict)

    contradictions: list[dict[str, Any]] = []
    missing_fields: list[str] = []
    sources: dict[str, Any] = {}

    if rejected_logs:
        contradictions.append({
            "field": "dispatch_log",
            "observations": [
                {"value": p, "source": "caller:unauthenticated_dispatch_log"}
                for p in rejected_logs
            ],
        })

    status = str(task_dict.get("status") or "").strip()
    if status in ("pending", "waiting_pool"):
        missing_fields.append("execution_proof")

    project = str(task_dict.get("project") or "").strip()
    if project:
        sources["project"] = ["tasks.project"]
    else:
        missing_fields.append("project")

    task_type = str(task_dict.get("task_type") or "").strip()
    if task_type:
        sources["task_type"] = ["tasks.task_type"]
    else:
        missing_fields.append("task_type")

    # Cross-check tasks.pr_number vs tasks.context.pr_number when both are present.
    pr_obs: list[dict[str, Any]] = []
    if task_dict.get("pr_number") not in (None, ""):
        pr_obs.append({"value": str(task_dict["pr_number"]), "source": "tasks.pr_number"})
    if task_context.get("pr_number") not in (None, ""):
        pr_obs.append({"value": str(task_context["pr_number"]), "source": "tasks.context.pr_number"})
    resolved_pr_str, pr_sources = _resolve_consistent_value("pr_number", pr_obs, contradictions)
    if resolved_pr_str is not None:
        sources["pr_number"] = pr_sources

    # ── Authenticated DB agent & execution proof (current attempt only) ──
    db_agent_obs: list[dict[str, Any]] = []
    if task_dict.get("dispatch_agent"):
        db_agent_obs.append({"value": task_dict["dispatch_agent"], "source": "tasks.dispatch_agent"})
    if task_dict.get("claimed_by_agent"):
        db_agent_obs.append({"value": task_dict["claimed_by_agent"], "source": "tasks.claimed_by_agent"})
    ch_agent = _agent_from_channel(task_dict.get("dispatch_channel"))
    if ch_agent:
        db_agent_obs.append({"value": ch_agent, "source": "tasks.dispatch_channel"})

    channel_obs: list[dict[str, Any]] = []
    if task_dict.get("dispatch_channel"):
        channel_obs.append({"value": task_dict["dispatch_channel"], "source": "tasks.dispatch_channel"})

    build_commit_obs: list[dict[str, Any]] = []
    if task_dict.get("claim_build_commit"):
        build_commit_obs.append({"value": task_dict["claim_build_commit"], "source": "tasks.claim_build_commit"})

    db_role_obs: list[dict[str, Any]] = []
    if task_dict.get("claimed_by_role"):
        db_role_obs.append({"value": task_dict["claimed_by_role"], "source": "tasks.claimed_by_role"})

    dispatched_event_ats: list[tuple[float, str]] = []
    claimed_event_ats: list[tuple[float, str]] = []
    end_events: list[dict[str, Any]] = []
    row_dispatch_attempt = int(task_dict.get("dispatch_attempt") or 0)

    for ev in exec_rows:
        ev_name = ev["event"]
        ev_fields = ev["fields"]
        ev_id = ev["event_id"]
        if ev_name == "claimed":
            claimed_event_ats.append((float(ev["at"]), f"task_exec_events[event_id={ev_id}:claimed].at"))
            if ev_fields.get("agent"):
                db_agent_obs.append({
                    "value": ev_fields["agent"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].agent",
                })
            if ev_fields.get("role"):
                db_role_obs.append({
                    "value": ev_fields["role"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].role",
                })
            if ev_fields.get("build_commit"):
                build_commit_obs.append({
                    "value": ev_fields["build_commit"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].build_commit",
                })
        elif ev_name == "dispatched":
            ev_attempt = ev_fields.get("attempt")
            if row_dispatch_attempt > 0 and ev_attempt is not None and int(ev_attempt) != row_dispatch_attempt:
                # Ignore dispatched events from an earlier dispatch attempt on the same row.
                continue
            dispatched_event_ats.append((float(ev["at"]), f"task_exec_events[event_id={ev_id}:dispatched].at"))
            if ev_fields.get("agent"):
                db_agent_obs.append({
                    "value": ev_fields["agent"],
                    "source": f"task_exec_events[event_id={ev_id}:dispatched].agent",
                })
            if ev_fields.get("channel"):
                channel_obs.append({
                    "value": ev_fields["channel"],
                    "source": f"task_exec_events[event_id={ev_id}:dispatched].channel",
                })
                ev_ch_agent = _agent_from_channel(ev_fields.get("channel"))
                if ev_ch_agent:
                    db_agent_obs.append({
                        "value": ev_ch_agent,
                        "source": f"task_exec_events[event_id={ev_id}:dispatched].channel",
                    })
        elif ev_name in ("result", "dispatcher_failed", "force_failed"):
            end_events.append(ev)

    # DB MUST prove agent identity on its own; disk logs can ONLY corroborate
    # or contradict DB evidence, never fill in a missing DB agent record.
    if not db_agent_obs:
        missing_fields.append("agent")
        agent = None
    else:
        combined_agent_obs = [*db_agent_obs, *log_obs["agent"]]
        agent, agent_sources = _resolve_consistent_value(
            "agent", combined_agent_obs, contradictions, normalize_lower=True
        )
        if agent is not None:
            sources["agent"] = agent_sources
        elif not any(c["field"] == "agent" for c in contradictions):
            missing_fields.append("agent")

    # Caller expected_agent is strictly a cross-check hint, NEVER proof.
    if expected_agent:
        norm_hint_agent = expected_agent.strip().lower()
        if agent is not None and norm_hint_agent != agent.lower():
            contradictions.append({
                "field": "agent",
                "observations": [
                    {"value": agent, "source": ",".join(sources.get("agent", []))},
                    {"value": norm_hint_agent, "source": "hint:expected_agent"},
                ],
            })

    dispatch_channel, channel_sources = _resolve_consistent_value(
        "dispatch_channel", channel_obs, contradictions, normalize_lower=True
    )
    if dispatch_channel is not None:
        sources["dispatch_channel"] = channel_sources

    claim_build_commit, build_commit_sources = _resolve_consistent_value(
        "claim_build_commit", build_commit_obs, contradictions, normalize_lower=True
    )
    if claim_build_commit is not None:
        sources["claim_build_commit"] = build_commit_sources

    # ── Execution timestamp (started_at) proof — DB required ─────────────
    has_db_execution_evidence = bool(
        task_dict.get("dispatched_at")
        or dispatched_event_ats
        or end_events
        or task_dict.get("result_posted_at")
    )
    started_at: Optional[float] = None
    started_at_source: Optional[str] = None
    if task_dict.get("dispatched_at"):
        started_at = float(task_dict["dispatched_at"])
        started_at_source = "tasks.dispatched_at"
    elif dispatched_event_ats:
        started_at, started_at_source = dispatched_event_ats[-1]
    elif has_db_execution_evidence and task_dict.get("claimed_at"):
        started_at = float(task_dict["claimed_at"])
        started_at_source = "tasks.claimed_at"
    elif has_db_execution_evidence and claimed_event_ats:
        started_at, started_at_source = claimed_event_ats[-1]

    if started_at is not None and started_at > 0 and status not in ("pending", "waiting_pool"):
        sources["started_at"] = [started_at_source]
    else:
        if "execution_proof" not in missing_fields:
            missing_fields.append("started_at")

    # ── Role proof ──────────────────────────────────────────────────────
    combined_role_obs = [*db_role_obs, *log_obs["role"]] if db_role_obs or has_db_execution_evidence else []
    role, role_sources = _resolve_consistent_value(
        "role", combined_role_obs, contradictions, normalize_lower=True
    )
    if role is not None:
        sources["role"] = role_sources
    elif not any(c["field"] == "role" for c in contradictions):
        mapped_role = TASK_TYPE_TO_ROLE.get(task_type)
        if mapped_role and has_db_execution_evidence:
            role = mapped_role
            sources["role"] = [f"tasks.task_type:{task_type}"]
        else:
            missing_fields.append("role")

    # ── PR & commit proof (mandatory for implementer and any PR-bound task) ──
    pr_required = (task_type == "implement") or (pr_number is not None) or bool(raw_result_commit)
    verified_pr_commits: list[str] = []
    pr_commit_sources: list[str] = []
    fetched_head_branch: Optional[str] = None
    fetched_head_sha: Optional[str] = None

    if pr_required:
        if not repo_slug:
            missing_fields.append("repo")
        if pr_number is None:
            missing_fields.append("pr_number")
        if pr_evidence is None:
            missing_fields.append("pr_evidence")
        else:
            # Verify exact repo and PR number identity against fetched PR.
            if repo_slug and pr_evidence.repo.lower() != repo_slug.lower():
                contradictions.append({
                    "field": "repo",
                    "observations": [
                        {"value": repo_slug, "source": "tasks.context.repo"},
                        {"value": pr_evidence.repo, "source": pr_evidence.sources[0]},
                    ],
                })
            if pr_number is not None and pr_evidence.pr_number != pr_number:
                contradictions.append({
                    "field": "pr_number",
                    "observations": [
                        {"value": str(pr_number), "source": "tasks.pr_number"},
                        {"value": str(pr_evidence.pr_number), "source": pr_evidence.sources[0]},
                    ],
                })
            verified_pr_commits = list(pr_evidence.commits)
            pr_commit_sources = list(pr_evidence.sources)
            fetched_head_branch = pr_evidence.head_ref
            fetched_head_sha = pr_evidence.head_sha

    # Validate result_commit (exact 40-hex SHA; mandatory for implementer tasks).
    result_commit_sha = _normalize_full_sha(raw_result_commit) if raw_result_commit else None
    if raw_result_commit and result_commit_sha is None:
        contradictions.append({
            "field": "result_commit",
            "observations": [
                {"value": raw_result_commit, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}:invalid_sha"},
            ],
        })
    elif task_type == "implement" and result_commit_sha is None:
        missing_fields.append("result_commit")

    # Cross-check review's reviewed_sha against fetched PR commits when present.
    raw_reviewed_sha = str(task_context.get("reviewed_sha") or "").strip()
    reviewed_sha = _normalize_full_sha(raw_reviewed_sha) if raw_reviewed_sha else None
    if raw_reviewed_sha and reviewed_sha is None:
        contradictions.append({
            "field": "reviewed_sha",
            "observations": [
                {"value": raw_reviewed_sha, "source": "tasks.context.reviewed_sha:invalid_sha"},
            ],
        })

    if result_commit_sha and verified_pr_commits:
        if not _sha_matches_exact(result_commit_sha, verified_pr_commits):
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": result_commit_sha, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}"},
                    {"value": verified_pr_commits, "source": ",".join(pr_commit_sources)},
                ],
            })
        else:
            sources["pr_head_commits"] = [
                f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}", *pr_commit_sources
            ]
    elif reviewed_sha and verified_pr_commits:
        if not _sha_matches_exact(reviewed_sha, verified_pr_commits):
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": reviewed_sha, "source": "tasks.context.reviewed_sha"},
                    {"value": verified_pr_commits, "source": ",".join(pr_commit_sources)},
                ],
            })
        else:
            sources["pr_head_commits"] = ["tasks.context.reviewed_sha", *pr_commit_sources]
    elif verified_pr_commits:
        sources["pr_head_commits"] = list(pr_commit_sources)

    # Caller commit hints are STRICTLY cross-checks against fetched PR evidence,
    # NEVER proof and NEVER unioned into verified_pr_commits.
    for raw_hint in expected_commits:
        hint_sha = _normalize_full_sha(raw_hint)
        if hint_sha is None:
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": str(raw_hint), "source": "hint:expected_commit:invalid_sha"},
                ],
            })
            continue
        if not verified_pr_commits:
            if "pr_evidence" not in missing_fields:
                missing_fields.append("pr_evidence")
            continue
        if not _sha_matches_exact(hint_sha, verified_pr_commits):
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": hint_sha, "source": "hint:expected_commit"},
                    {"value": verified_pr_commits, "source": ",".join(pr_commit_sources)},
                ],
            })
        elif result_commit_sha and hint_sha != result_commit_sha:
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": hint_sha, "source": "hint:expected_commit"},
                    {"value": result_commit_sha, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}"},
                ],
            })

    # ── Branch proof ─────────────────────────────────────────────────────
    branch_obs: list[dict[str, Any]] = []
    if task_dict.get("branch"):
        branch_obs.append({"value": task_dict["branch"], "source": "tasks.branch"})
    if task_context.get(RESULT_BRANCH_CONTEXT_KEY):
        branch_obs.append({
            "value": task_context[RESULT_BRANCH_CONTEXT_KEY],
            "source": f"tasks.context.{RESULT_BRANCH_CONTEXT_KEY}",
        })
    branch_obs.extend(log_obs["git_branch"])
    if fetched_head_branch and pr_evidence is not None:
        branch_obs.append({
            "value": fetched_head_branch,
            "source": f"{pr_evidence.sources[0]}.head.ref",
        })

    git_branch, branch_sources = _resolve_consistent_value(
        "git_branch", branch_obs, contradictions, normalize_lower=False
    )
    if git_branch is not None:
        sources["git_branch"] = branch_sources
    elif task_type in ("implement", "review", "test") and not any(
        c["field"] == "git_branch" for c in contradictions
    ):
        missing_fields.append("git_branch")
    else:
        git_branch = ""
        sources["git_branch"] = []

    # Caller expected_branch is STRICTLY a cross-check hint, NEVER proof.
    if expected_branch:
        clean_hint_branch = expected_branch.strip()
        if not git_branch:
            if "git_branch" not in missing_fields:
                missing_fields.append("git_branch")
        elif clean_hint_branch != git_branch:
            contradictions.append({
                "field": "git_branch",
                "observations": [
                    {"value": git_branch, "source": ",".join(sources.get("git_branch", []))},
                    {"value": clean_hint_branch, "source": "hint:expected_branch"},
                ],
            })

    # ── Optional worktree_path & local git checkout cross-check ──────────
    worktree_path, wt_sources = _resolve_consistent_value(
        "worktree_path", log_obs["worktree_path"], contradictions, normalize_lower=False
    )
    if worktree_path is None:
        worktree_path = ""
        sources["worktree_path"] = []
    else:
        sources["worktree_path"] = wt_sources

    git_probe_path = ""
    if repo_path and os.path.isdir(repo_path):
        git_probe_path = os.path.abspath(repo_path)
    elif worktree_path and os.path.isdir(worktree_path):
        git_probe_path = worktree_path

    repo_url = ""
    if git_probe_path:
        remote = _git_output(git_probe_path, "remote", "get-url", "origin")
        if remote:
            remote_slug = _normalize_repo_slug(remote)
            if repo_slug and remote_slug and remote_slug.lower() != repo_slug.lower():
                contradictions.append({
                    "field": "repo_url",
                    "observations": [
                        {"value": repo_slug, "source": "tasks.context.repo"},
                        {"value": remote, "source": f"git:{git_probe_path}:remote.origin.url"},
                    ],
                })
            else:
                repo_url = remote
                sources["repo_url"] = [f"git:{git_probe_path}:remote.origin.url"]

    if result_commit_sha and git_probe_path and not any(c["field"] == "repo_url" for c in contradictions):
        obj_type = _git_output(git_probe_path, "cat-file", "-t", result_commit_sha)
        if obj_type != "commit":
            contradictions.append({
                "field": "result_commit",
                "observations": [
                    {"value": result_commit_sha, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}"},
                    {"value": obj_type or "missing", "source": f"git:{git_probe_path}"},
                ],
            })
        else:
            sources.setdefault("pr_head_commits", []).append(f"git:{git_probe_path}:{result_commit_sha}")

    if not repo_url and repo_slug:
        repo_url = f"https://github.com/{repo_slug}"
        sources["repo_url"] = ["tasks.context.repo"]
    if "repo_url" not in sources:
        sources["repo_url"] = []

    # ── Terminal status / outcome / completed_at proof ───────────────────
    sources["task_id"] = ["tasks.task_id"]
    sources["status"] = ["tasks.status"]
    outcome = ""
    completed_at = 0.0
    if status in TERMINAL_TASK_STATUSES:
        last_end = end_events[-1] if end_events else None
        if last_end and last_end["fields"].get("outcome"):
            outcome = str(last_end["fields"]["outcome"])
            sources["outcome"] = [
                f"task_exec_events[event_id={last_end['event_id']}:{last_end['event']}].outcome"
            ]
        elif status == "failed" and error_info.get("reason"):
            outcome = f"failed:{error_info['reason']}"
            sources["outcome"] = ["tasks.status", "tasks.error_info.reason"]
        else:
            outcome = status
            sources["outcome"] = ["tasks.status"]

        if task_dict.get("result_posted_at"):
            completed_at = float(task_dict["result_posted_at"])
            sources["completed_at"] = ["tasks.result_posted_at"]
        elif last_end and last_end.get("at"):
            completed_at = float(last_end["at"])
            sources["completed_at"] = [
                f"task_exec_events[event_id={last_end['event_id']}:{last_end['event']}].at"
            ]
        elif task_dict.get("status_changed_at"):
            completed_at = float(task_dict["status_changed_at"])
            sources["completed_at"] = ["tasks.status_changed_at"]
        elif task_dict.get("last_activity_at"):
            completed_at = float(task_dict["last_activity_at"])
            sources["completed_at"] = ["tasks.last_activity_at"]
        else:
            missing_fields.append("completed_at")
    else:
        sources["outcome"] = []
        sources["completed_at"] = []

    if started_at is not None and completed_at > 0 and completed_at < started_at:
        contradictions.append({
            "field": "timestamps",
            "observations": [
                {"value": started_at, "source": started_at_source},
                {"value": completed_at, "source": ",".join(sources.get("completed_at", []))},
            ],
        })

    # Lineage & risk declaration from tasks.context.
    previous_task_id = str(task_context.get("prev_task_id") or "").strip()
    retry_of = str(task_context.get("retry_of") or "").strip()
    fallback_of = str(task_context.get("fallback_from_task_id") or "").strip()
    sources["previous_task_id"] = ["tasks.context.prev_task_id"] if previous_task_id else []
    sources["retry_of"] = ["tasks.context.retry_of"] if retry_of else []
    sources["fallback_of"] = ["tasks.context.fallback_from_task_id"] if fallback_of else []

    raw_decl = task_context.get("risk_declaration")
    declaration = _normalize_risk_declaration(raw_decl if isinstance(raw_decl, dict) else None)
    sources["risk_declaration"] = (
        ["tasks.context.risk_declaration"] if isinstance(raw_decl, dict) else []
    )

    codex_logs_path = (
        os.path.join(worktree_path, ".codex_local", "logs_2.sqlite")
        if agent == "codex" and worktree_path
        else ""
    )
    repaired_fields = {
        "task_id": task_id,
        "project": project,
        "agent": agent or "",
        "role": role or "",
        "task_type": task_type,
        "worktree_path": worktree_path,
        "codex_logs_path": codex_logs_path,
        "repo_url": repo_url,
        "git_branch": git_branch,
        "status": status,
        "outcome": outcome,
        "started_at": started_at or 0.0,
        "completed_at": completed_at,
        "previous_task_id": previous_task_id,
        "retry_of": retry_of,
        "fallback_of": fallback_of,
    }
    provenance = {
        "attempt_id": snapshot.attempt_id,
        "snapshot_digest": snapshot.snapshot_digest,
        "claim_build_commit": claim_build_commit,
        "dispatch_channel": dispatch_channel,
        "pr_repo": pr_evidence.repo if pr_evidence else None,
        "pr_number": pr_evidence.pr_number if pr_evidence else pr_number,
        "pr_head_sha": fetched_head_sha,
        "pr_head_commits": verified_pr_commits,
    }
    evidence_checked = {
        "tasks_row": True,
        "task_exec_events_count": len(exec_rows),
        "attempt_id": snapshot.attempt_id,
        "dispatch_logs": list(log_paths),
        "rejected_dispatch_logs": list(rejected_logs),
        "pr_fetched": pr_evidence is not None,
        "pr_head_sha": fetched_head_sha,
        "pr_head_commits": verified_pr_commits,
    }
    return (
        repaired_fields,
        sources,
        provenance,
        evidence_checked,
        declaration,
        missing_fields,
        contradictions,
    )


def repair_task_attribution(
    queue: TaskQueue,
    task_id: str,
    *,
    dispatch_logs: Optional[Sequence[str]] = None,
    repo_path: Optional[str] = None,
    expected_commits: Optional[Sequence[str]] = None,
    expected_branch: Optional[str] = None,
    expected_agent: Optional[str] = None,
    dry_run: bool = False,
    pr_fetcher: Optional[Callable[[str, int], Optional[PrEvidence]]] = None,
    _after_probe_hook: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """Rebuild a missing ``task_attribution`` row from authenticated evidence.

    The repair fetches all evidence itself:
    - ``tasks`` and ``task_exec_events`` from ``queue``'s SQLite DB,
    - registered runtime dispatch/server logs directly inside the DB directory,
    - GitHub PR head/branch/commits via ``gh api`` (always fetched for
      implementer tasks or any task with a ``pr_number``).

    Caller arguments (``dispatch_logs``, ``repo_path``, ``expected_commits``,
    ``expected_branch``, ``expected_agent``) are ONLY selectors or cross-check
    hints and NEVER prove any field.

    Phase 2 executes DB evidence re-read, attempt/snapshot revalidation,
    absence check, and atomic ``INSERT INTO task_attribution`` + audit event
    in ONE ``BEGIN IMMEDIATE`` transaction.
    """
    # Phase 1: Consistent read transaction to learn selectors & capture the
    # baseline task generation before external disk/gh probes.
    def _read_initial_snapshot() -> TaskSnapshot:
        conn = queue._connect()
        try:
            conn.execute("BEGIN DEFERRED")
            snap = _read_task_snapshot(conn, task_id)
            conn.execute("COMMIT")
            return snap
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    initial_snapshot = retry_on_sqlite_lock(_read_initial_snapshot)
    if initial_snapshot.existing_attribution is not None:
        noop_core = {
            "action": "noop",
            "repaired": False,
            "task_id": task_id,
            "reason": "attribution_already_exists",
            "audit_event_id": None,
            "attempt_id": initial_snapshot.attempt_id,
            "existing_row": initial_snapshot.existing_attribution,
        }
        return {**noop_core, "receipt_sha256": _receipt_hash(noop_core)}

    if initial_snapshot.task_dict is None:
        refusal_core = {
            "action": "refused",
            "repaired": False,
            "task_id": task_id,
            "reason": "task_not_found",
            "missing_fields": ["tasks_row"],
            "contradictions": [],
            "sources": {},
        }
        receipt = {**refusal_core, "receipt_sha256": _receipt_hash(refusal_core)}
        raise AttributionRepairRefused(
            task_id=task_id, reason="task_not_found",
            missing_fields=["tasks_row"], contradictions=[], receipt=receipt,
        )

    # External probes using selectors from the initial DB snapshot only.
    log_paths, rejected_logs = _discover_registered_dispatch_logs(
        queue._db_path, dispatch_logs
    )
    attempt_start_at = (
        float(initial_snapshot.task_dict["dispatched_at"])
        if initial_snapshot.task_dict.get("dispatched_at")
        else (
            float(initial_snapshot.task_dict["claimed_at"])
            if initial_snapshot.task_dict.get("claimed_at")
            else None
        )
    )
    attempt_end_at = (
        float(initial_snapshot.task_dict["result_posted_at"])
        if initial_snapshot.task_dict.get("result_posted_at")
        else (
            float(initial_snapshot.task_dict["status_changed_at"])
            if initial_snapshot.task_dict.get("status_changed_at")
            and str(initial_snapshot.task_dict.get("status") or "") in TERMINAL_TASK_STATUSES
            else None
        )
    )
    log_obs = _scan_dispatch_logs(
        task_id,
        log_paths,
        last_requeued_at=initial_snapshot.last_requeued_at,
        attempt_start_at=attempt_start_at,
        attempt_end_at=attempt_end_at,
    )

    pr_number, repo_slug, _raw_commit, _ctx, _err = _extract_selectors(initial_snapshot.task_dict)
    fetcher = pr_fetcher or _fetch_pr_evidence_gh
    pr_evidence: Optional[PrEvidence] = None
    if pr_number is not None and repo_slug:
        pr_evidence = fetcher(repo_slug, pr_number)

    if _after_probe_hook is not None:
        _after_probe_hook()

    clean_expected_commits = tuple(c for c in (expected_commits or ()) if c is not None and str(c).strip())

    # Phase 2: ONE BEGIN IMMEDIATE transaction for DB evidence read,
    # attempt/snapshot revalidation, absence check, and atomic insert.
    def _revalidate_and_insert() -> dict[str, Any]:
        now = time.time()
        conn = queue._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            current_snapshot = _read_task_snapshot(conn, task_id)

            if current_snapshot.task_dict is None:
                conn.execute("ROLLBACK")
                refusal_core = {
                    "action": "refused",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": "task_not_found",
                    "missing_fields": ["tasks_row"],
                    "contradictions": [],
                    "sources": {},
                }
                receipt = {**refusal_core, "receipt_sha256": _receipt_hash(refusal_core)}
                raise AttributionRepairRefused(
                    task_id=task_id, reason="task_not_found",
                    missing_fields=["tasks_row"], contradictions=[], receipt=receipt,
                )

            # Atomic generation/attempt revalidation: refuse if the task row,
            # attempt_id, or non-audit exec events changed after collection.
            # Any existing attribution row is preserved untouched.
            if (
                current_snapshot.attempt_id != initial_snapshot.attempt_id
                or current_snapshot.snapshot_digest != initial_snapshot.snapshot_digest
            ):
                conn.execute("ROLLBACK")
                contradictions = [{
                    "field": "task_snapshot",
                    "observations": [
                        {
                            "value": {
                                "attempt_id": initial_snapshot.attempt_id,
                                "snapshot_digest": initial_snapshot.snapshot_digest,
                            },
                            "source": "collection_snapshot",
                        },
                        {
                            "value": {
                                "attempt_id": current_snapshot.attempt_id,
                                "snapshot_digest": current_snapshot.snapshot_digest,
                            },
                            "source": "begin_immediate_snapshot",
                        },
                    ],
                }]
                refusal_core = {
                    "action": "refused",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": "stale_task_snapshot",
                    "missing_fields": [],
                    "contradictions": contradictions,
                    "sources": {},
                    "existing_row_preserved": current_snapshot.existing_attribution is not None,
                }
                receipt = {**refusal_core, "receipt_sha256": _receipt_hash(refusal_core)}
                raise AttributionRepairRefused(
                    task_id=task_id, reason="stale_task_snapshot",
                    missing_fields=[], contradictions=contradictions, receipt=receipt,
                )

            # Re-check that the attribution row is still absent inside the
            # same BEGIN IMMEDIATE transaction (concurrent idempotence).
            if current_snapshot.existing_attribution is not None:
                conn.execute("ROLLBACK")
                noop_core = {
                    "action": "noop",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": "attribution_already_exists",
                    "audit_event_id": None,
                    "attempt_id": current_snapshot.attempt_id,
                    "existing_row": current_snapshot.existing_attribution,
                }
                return {**noop_core, "receipt_sha256": _receipt_hash(noop_core)}

            (
                repaired_fields,
                sources,
                provenance,
                evidence_checked,
                declaration,
                missing_fields,
                contradictions,
            ) = _evaluate_evidence(
                task_id,
                current_snapshot,
                log_paths=log_paths,
                rejected_logs=rejected_logs,
                log_obs=log_obs,
                pr_evidence=pr_evidence,
                repo_path=repo_path,
                expected_commits=clean_expected_commits,
                expected_branch=expected_branch,
                expected_agent=expected_agent,
            )

            if contradictions or missing_fields:
                conn.execute("ROLLBACK")
                if rejected_logs and not missing_fields and len(contradictions) == 1 and contradictions[0]["field"] == "dispatch_log":
                    reason = "unauthenticated_evidence_source"
                elif contradictions:
                    reason = "contradictory_evidence"
                else:
                    reason = "missing_evidence"
                refusal_core = {
                    "action": "refused",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": reason,
                    "missing_fields": missing_fields,
                    "contradictions": contradictions,
                    "sources": sources,
                    "evidence_checked": evidence_checked,
                }
                receipt = {**refusal_core, "receipt_sha256": _receipt_hash(refusal_core)}
                raise AttributionRepairRefused(
                    task_id=task_id, reason=reason,
                    missing_fields=missing_fields, contradictions=contradictions,
                    receipt=receipt,
                )

            if dry_run:
                conn.execute("ROLLBACK")
                dry_core = {
                    "action": "dry_run",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": "proved_from_authenticated_evidence",
                    "audit_event_id": None,
                    "fields": repaired_fields,
                    "sources": sources,
                    "provenance": provenance,
                    "evidence_checked": evidence_checked,
                }
                return {**dry_core, "receipt_sha256": _receipt_hash(dry_core)}

            conn.execute(
                """
                INSERT INTO task_attribution
                    (task_id, project, agent, role, task_type, worktree_path,
                     codex_logs_path, repo_url, git_branch, created_at, updated_at, status,
                     schema_version, model, context_id, provider_session_id, context_policy,
                     context_generation, session_task_index, previous_task_id, retry_of,
                     fallback_of, started_at, completed_at, outcome,
                     coordinator_id, coordinator_generation, coordinator_provider,
                     coordinator_model, coordinator_provider_session_id,
                     coordinator_checkpoint_ref, safety_or_live_change,
                     broad_architecture_change, bounded_routine_fix, human_gate_required,
                     risk_declaration_source, risk_declaration_confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    repaired_fields["project"],
                    repaired_fields["agent"],
                    repaired_fields["role"],
                    repaired_fields["task_type"],
                    repaired_fields["worktree_path"],
                    repaired_fields["codex_logs_path"],
                    repaired_fields["repo_url"],
                    repaired_fields["git_branch"],
                    repaired_fields["started_at"],
                    now,
                    repaired_fields["status"],
                    CONTEXT_SCHEMA_VERSION, "", "", "", "",
                    0, 0,
                    repaired_fields["previous_task_id"],
                    repaired_fields["retry_of"],
                    repaired_fields["fallback_of"],
                    repaired_fields["started_at"],
                    repaired_fields["completed_at"],
                    repaired_fields["outcome"],
                    "unknown", 0, "unknown", "unknown", "unknown", "",
                    *(None if declaration[field] is None else int(declaration[field])
                      for field in RISK_DECLARATION_FIELDS),
                    declaration["declaration_source"], declaration["confidence"],
                ),
            )
            receipt_core = {
                "action": "repaired",
                "repaired": True,
                "task_id": task_id,
                "reason": "repaired_from_authenticated_evidence",
                "fields": repaired_fields,
                "sources": sources,
                "provenance": provenance,
                "evidence_checked": evidence_checked,
            }
            receipt_sha = _receipt_hash(receipt_core)
            audit_payload = {
                "attempt_id": current_snapshot.attempt_id,
                "snapshot_digest": current_snapshot.snapshot_digest,
                "repaired_fields": repaired_fields,
                "sources": sources,
                "provenance": provenance,
                "receipt_sha256": receipt_sha,
            }
            cur = conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?, ?, ?, ?)",
                (task_id, AUDIT_EVENT_NAME, now, json.dumps(audit_payload, sort_keys=True)),
            )
            audit_event_id = cur.lastrowid
            conn.commit()
            return {
                **receipt_core,
                "audit_event_id": audit_event_id,
                "repaired_at": now,
                "receipt_sha256": receipt_sha,
            }
        except AttributionRepairRefused:
            raise
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    return retry_on_sqlite_lock(_revalidate_and_insert)
