"""Audited repair for missing ``task_attribution`` rows (#1179).

Reconstructs a missing ``task_attribution`` row *solely* from authenticated
execution evidence:

1. The ``tasks`` row (execution snapshot columns, status, timestamps, context).
2. ``task_exec_events`` rows (``claimed``, ``dispatched``, ``result`` /
   ``dispatcher_failed`` / ``force_failed``: agent, role, build_commit, channel,
   timestamps, outcome).
3. Authenticated dispatch / server log lines emitted by the dispatcher.
4. PR head commits (supplied explicitly, verified in a local git checkout, or
   fetched from GitHub when requested).

Fail-closed invariants:
- Never guesses or infers ``agent`` from untrusted ingress hints such as
  ``context.agent_override`` or ``context.implementer_agent``.
- Refuses when ANY required field cannot be proved.
- Refuses when ANY two authenticated sources contradict each other (e.g., an
  evidence source disagrees with ``tasks.dispatch_agent``).
- Never overwrites an existing ``task_attribution`` row: running twice produces
  one row and a no-op receipt on the second run.
- Writes an ``attribution_repaired`` audit event into ``task_exec_events`` in
  the same ``BEGIN IMMEDIATE`` transaction as the ``INSERT INTO
  task_attribution``.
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
from typing import Any, Mapping, Optional, Sequence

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
#: when execution is already authenticated and no explicit role column/event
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
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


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


def _agent_from_channel(channel: Optional[str]) -> Optional[str]:
    ch = (channel or "").strip().lower()
    if not ch:
        return None
    if ch in CHANNEL_TO_AGENT:
        return CHANNEL_TO_AGENT[ch]
    if ch.endswith("_cli") and len(ch) > 4:
        return ch[:-4]
    return None


def _discover_dispatch_logs(
    db_path: str, explicit_logs: Optional[Sequence[str]] = None
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        real = os.path.abspath(os.path.expanduser(path))
        if real not in seen and os.path.isfile(real):
            seen.add(real)
            found.append(real)

    db_dir = os.path.dirname(os.path.abspath(db_path))
    for path in sorted(glob.glob(os.path.join(db_dir, "dispatch_*.log"))):
        _add(path)
    for path in explicit_logs or ():
        _add(path)
    return found


def _scan_dispatch_logs(task_id: str, log_paths: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Extract authenticated dispatcher log observations for ``task_id``."""
    obs: dict[str, list[dict[str, Any]]] = {
        "agent": [],
        "role": [],
        "worktree_path": [],
        "git_branch": [],
        "started_at": [],
    }
    for path in log_paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for lineno, raw_line in enumerate(fh, 1):
                    if task_id not in raw_line:
                        continue
                    line = raw_line.strip()
                    src = f"dispatch_log:{path}:{lineno}"
                    m = _DISPATCH_LINE_RE.search(line)
                    if m and m.group("task_id") == task_id:
                        obs["agent"].append({"value": m.group("agent").strip(), "source": src})
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        wt = m.group("wt").strip()
                        if wt:
                            obs["worktree_path"].append({"value": wt, "source": src})
                        continue
                    m = _WORKTREE_PREPARED_RE.search(line)
                    if m and m.group("task_id") == task_id:
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        branch = m.group("branch").strip()
                        if branch and branch != "(none)":
                            obs["git_branch"].append({"value": branch, "source": src})
                        continue
                    m = _DISPATCH_LOG_HEADER_RE.match(line)
                    if m and m.group("task_id") == task_id:
                        obs["role"].append({"value": m.group("role").strip(), "source": src})
                        try:
                            dt = _dt.datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S")
                            obs["started_at"].append({"value": dt.timestamp(), "source": src})
                        except ValueError:
                            pass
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


def _fetch_pr_evidence_gh(repo: str, pr_number: int) -> tuple[list[str], Optional[str]]:
    """Query GitHub via ``gh`` for authenticated PR head commits and branch."""
    if not repo or not pr_number:
        return [], None
    commits: list[str] = []
    head_ref: Optional[str] = None
    try:
        pr_proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{int(pr_number)}", "--jq", ".head.ref"],
            capture_output=True, text=True, timeout=15,
        )
        if pr_proc.returncode == 0 and pr_proc.stdout.strip():
            head_ref = pr_proc.stdout.strip()
        c_proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{int(pr_number)}/commits", "--jq", ".[].sha"],
            capture_output=True, text=True, timeout=15,
        )
        if c_proc.returncode == 0:
            for line in c_proc.stdout.splitlines():
                sha = line.strip()
                if sha and _SHA_RE.match(sha):
                    commits.append(sha.lower())
    except Exception:
        return commits, head_ref
    return commits, head_ref


def _sha_matches(candidate: str, commits: Sequence[str]) -> bool:
    cand = (candidate or "").strip().lower()
    if not cand:
        return False
    for sha in commits:
        s = (sha or "").strip().lower()
        if not s:
            continue
        if s == cand or s.startswith(cand) or cand.startswith(s):
            return True
    return False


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


def _receipt_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def repair_task_attribution(
    queue: TaskQueue,
    task_id: str,
    *,
    dispatch_logs: Optional[Sequence[str]] = None,
    repo_path: Optional[str] = None,
    pr_head_commits: Optional[Sequence[str]] = None,
    pr_head_branch: Optional[str] = None,
    fetch_pr_commits: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Rebuild a missing ``task_attribution`` row from authenticated evidence.

    Returns a structured receipt dictionary naming the source of every field.
    If a row already exists, returns a no-op receipt without modifying the DB.
    Raises :class:`AttributionRepairRefused` when any required field cannot be
    proved or when authenticated evidence sources contradict one another.
    """
    existing = retry_on_sqlite_lock(queue.get_attribution, task_id)
    if existing is not None:
        noop_core = {
            "action": "noop",
            "repaired": False,
            "task_id": task_id,
            "reason": "attribution_already_exists",
            "audit_event_id": None,
            "existing_row": existing,
        }
        return {**noop_core, "receipt_sha256": _receipt_hash(noop_core)}

    conn = queue._connect()
    try:
        task_row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if task_row is None:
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
        task_dict = dict(task_row)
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
    finally:
        conn.close()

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

    log_paths = _discover_dispatch_logs(queue._db_path, dispatch_logs)
    log_obs = _scan_dispatch_logs(task_id, log_paths)

    # Collect PR head commit evidence (explicit, fetched, and/or local git).
    verified_pr_commits: list[str] = []
    pr_commit_sources: list[str] = []
    for sha in pr_head_commits or ():
        s = (sha or "").strip().lower()
        if s:
            verified_pr_commits.append(s)
            if "cli:pr_head_commit" not in pr_commit_sources:
                pr_commit_sources.append("cli:pr_head_commit")

    fetched_head_branch: Optional[str] = None
    pr_number = task_dict.get("pr_number") or task_context.get("pr_number")
    repo_slug = str(task_context.get("repo") or "").strip()
    if fetch_pr_commits and pr_number and repo_slug:
        gh_commits, fetched_head_branch = _fetch_pr_evidence_gh(repo_slug, int(pr_number))
        for sha in gh_commits:
            if sha not in verified_pr_commits:
                verified_pr_commits.append(sha)
        if gh_commits:
            pr_commit_sources.append(f"gh:repos/{repo_slug}/pulls/{int(pr_number)}/commits")

    contradictions: list[dict[str, Any]] = []
    missing_fields: list[str] = []
    sources: dict[str, Any] = {}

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

    # ── Authenticated agent proof ───────────────────────────────────────
    agent_obs: list[dict[str, Any]] = []
    if task_dict.get("dispatch_agent"):
        agent_obs.append({"value": task_dict["dispatch_agent"], "source": "tasks.dispatch_agent"})
    if task_dict.get("claimed_by_agent"):
        agent_obs.append({"value": task_dict["claimed_by_agent"], "source": "tasks.claimed_by_agent"})
    ch_agent = _agent_from_channel(task_dict.get("dispatch_channel"))
    if ch_agent:
        agent_obs.append({"value": ch_agent, "source": "tasks.dispatch_channel"})

    channel_obs: list[dict[str, Any]] = []
    if task_dict.get("dispatch_channel"):
        channel_obs.append({"value": task_dict["dispatch_channel"], "source": "tasks.dispatch_channel"})

    build_commit_obs: list[dict[str, Any]] = []
    if task_dict.get("claim_build_commit"):
        build_commit_obs.append({"value": task_dict["claim_build_commit"], "source": "tasks.claim_build_commit"})

    role_obs: list[dict[str, Any]] = []
    if task_dict.get("claimed_by_role"):
        role_obs.append({"value": task_dict["claimed_by_role"], "source": "tasks.claimed_by_role"})

    dispatched_event_ats: list[tuple[float, str]] = []
    claimed_event_ats: list[tuple[float, str]] = []
    end_events: list[dict[str, Any]] = []

    for ev in exec_rows:
        ev_name = ev["event"]
        ev_fields = ev["fields"]
        ev_id = ev["event_id"]
        if ev_name == "claimed":
            claimed_event_ats.append((float(ev["at"]), f"task_exec_events[event_id={ev_id}:claimed].at"))
            if ev_fields.get("agent"):
                agent_obs.append({
                    "value": ev_fields["agent"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].agent",
                })
            if ev_fields.get("role"):
                role_obs.append({
                    "value": ev_fields["role"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].role",
                })
            if ev_fields.get("build_commit"):
                build_commit_obs.append({
                    "value": ev_fields["build_commit"],
                    "source": f"task_exec_events[event_id={ev_id}:claimed].build_commit",
                })
        elif ev_name == "dispatched":
            dispatched_event_ats.append((float(ev["at"]), f"task_exec_events[event_id={ev_id}:dispatched].at"))
            if ev_fields.get("agent"):
                agent_obs.append({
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
                    agent_obs.append({
                        "value": ev_ch_agent,
                        "source": f"task_exec_events[event_id={ev_id}:dispatched].channel",
                    })
        elif ev_name in ("result", "dispatcher_failed", "force_failed"):
            end_events.append(ev)

    agent_obs.extend(log_obs["agent"])
    role_obs.extend(log_obs["role"])

    agent, agent_sources = _resolve_consistent_value(
        "agent", agent_obs, contradictions, normalize_lower=True
    )
    if agent is not None:
        sources["agent"] = agent_sources
    elif not any(c["field"] == "agent" for c in contradictions):
        missing_fields.append("agent")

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

    # ── Execution timestamp (started_at) proof ──────────────────────────
    has_execution_evidence = bool(
        task_dict.get("dispatched_at")
        or dispatched_event_ats
        or log_obs["agent"]
        or log_obs["started_at"]
        or end_events
        or task_dict.get("result_posted_at")
    )
    started_at: Optional[float] = None
    started_at_source: Optional[str] = None
    if task_dict.get("dispatched_at"):
        started_at = float(task_dict["dispatched_at"])
        started_at_source = "tasks.dispatched_at"
    elif dispatched_event_ats:
        started_at, started_at_source = dispatched_event_ats[0]
    elif has_execution_evidence and task_dict.get("claimed_at"):
        started_at = float(task_dict["claimed_at"])
        started_at_source = "tasks.claimed_at"
    elif has_execution_evidence and claimed_event_ats:
        started_at, started_at_source = claimed_event_ats[0]
    elif log_obs["started_at"]:
        started_at = float(log_obs["started_at"][0]["value"])
        started_at_source = str(log_obs["started_at"][0]["source"])

    if started_at is not None and started_at > 0 and status not in ("pending", "waiting_pool"):
        sources["started_at"] = [started_at_source]
    else:
        if "execution_proof" not in missing_fields:
            missing_fields.append("started_at")

    # ── Role proof ──────────────────────────────────────────────────────
    role, role_sources = _resolve_consistent_value(
        "role", role_obs, contradictions, normalize_lower=True
    )
    if role is not None:
        sources["role"] = role_sources
    elif not any(c["field"] == "role" for c in contradictions):
        mapped_role = TASK_TYPE_TO_ROLE.get(task_type)
        if mapped_role and has_execution_evidence:
            role = mapped_role
            sources["role"] = [f"tasks.task_type:{task_type}"]
        else:
            missing_fields.append("role")

    # ── Branch & PR head commit proof ───────────────────────────────────
    branch_obs: list[dict[str, Any]] = []
    if task_dict.get("branch"):
        branch_obs.append({"value": task_dict["branch"], "source": "tasks.branch"})
    if task_context.get(RESULT_BRANCH_CONTEXT_KEY):
        branch_obs.append({
            "value": task_context[RESULT_BRANCH_CONTEXT_KEY],
            "source": f"tasks.context.{RESULT_BRANCH_CONTEXT_KEY}",
        })
    branch_obs.extend(log_obs["git_branch"])
    if pr_head_branch:
        branch_obs.append({"value": pr_head_branch, "source": "cli:pr_head_branch"})
    if fetched_head_branch:
        branch_obs.append({
            "value": fetched_head_branch,
            "source": f"gh:repos/{repo_slug}/pulls/{int(pr_number)}.head.ref",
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

    result_commit = str(task_context.get(RESULT_COMMIT_CONTEXT_KEY) or "").strip()
    if result_commit and verified_pr_commits:
        if not _sha_matches(result_commit, verified_pr_commits):
            contradictions.append({
                "field": "pr_head_commits",
                "observations": [
                    {"value": result_commit, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}"},
                    {"value": verified_pr_commits, "source": ",".join(pr_commit_sources)},
                ],
            })
        else:
            sources["pr_head_commits"] = [
                f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}", *pr_commit_sources
            ]
    elif verified_pr_commits:
        sources["pr_head_commits"] = list(pr_commit_sources)

    # ── Optional worktree_path & repo_url proof ─────────────────────────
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

    if result_commit and git_probe_path:
        obj_type = _git_output(git_probe_path, "cat-file", "-t", result_commit)
        if obj_type != "commit":
            contradictions.append({
                "field": "result_commit",
                "observations": [
                    {"value": result_commit, "source": f"tasks.context.{RESULT_COMMIT_CONTEXT_KEY}"},
                    {"value": obj_type or "missing", "source": f"git:{git_probe_path}"},
                ],
            })
        else:
            sources.setdefault("pr_head_commits", []).append(f"git:{git_probe_path}:{result_commit}")

    repo_url = ""
    if git_probe_path:
        remote = _git_output(git_probe_path, "remote", "get-url", "origin")
        if remote:
            repo_url = remote
            sources["repo_url"] = [f"git:{git_probe_path}:remote.origin.url"]
    if not repo_url and repo_slug:
        repo_url = f"https://github.com/{repo_slug}"
        sources["repo_url"] = ["tasks.context.repo"]
    if "repo_url" not in sources:
        sources["repo_url"] = []

    # ── Terminal status / outcome / completed_at proof ──────────────────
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

    if (started_at is not None and completed_at > 0 and completed_at < started_at):
        contradictions.append({
            "field": "timestamps",
            "observations": [
                {"value": started_at, "source": started_at_source},
                {"value": completed_at, "source": ",".join(sources.get("completed_at", []))},
            ],
        })

    # Lineage & risk declaration from tasks.context (authenticated admission fields).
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

    if contradictions or missing_fields:
        reason = "contradictory_evidence" if contradictions else "missing_evidence"
        refusal_core = {
            "action": "refused",
            "repaired": False,
            "task_id": task_id,
            "reason": reason,
            "missing_fields": missing_fields,
            "contradictions": contradictions,
            "sources": sources,
            "evidence_checked": {
                "tasks_row": True,
                "task_exec_events_count": len(exec_rows),
                "dispatch_logs": log_paths,
                "pr_head_commits": verified_pr_commits,
            },
        }
        receipt = {**refusal_core, "receipt_sha256": _receipt_hash(refusal_core)}
        raise AttributionRepairRefused(
            task_id=task_id, reason=reason,
            missing_fields=missing_fields, contradictions=contradictions,
            receipt=receipt,
        )

    assert agent is not None and role is not None and started_at is not None

    codex_logs_path = (
        os.path.join(worktree_path, ".codex_local", "logs_2.sqlite")
        if agent == "codex" and worktree_path
        else ""
    )
    repaired_fields = {
        "task_id": task_id,
        "project": project,
        "agent": agent,
        "role": role,
        "task_type": task_type,
        "worktree_path": worktree_path,
        "codex_logs_path": codex_logs_path,
        "repo_url": repo_url,
        "git_branch": git_branch,
        "status": status,
        "outcome": outcome,
        "started_at": started_at,
        "completed_at": completed_at,
        "previous_task_id": previous_task_id,
        "retry_of": retry_of,
        "fallback_of": fallback_of,
    }
    provenance = {
        "claim_build_commit": claim_build_commit,
        "dispatch_channel": dispatch_channel,
        "pr_head_commits": verified_pr_commits,
    }
    evidence_checked = {
        "tasks_row": True,
        "task_exec_events_count": len(exec_rows),
        "dispatch_logs": log_paths,
        "pr_head_commits": verified_pr_commits,
    }

    if dry_run:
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

    def _insert_atomic() -> dict[str, Any]:
        now = time.time()
        conn = queue._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing_row = conn.execute(
                "SELECT * FROM task_attribution WHERE task_id = ?", (task_id,)
            ).fetchone()
            if existing_row is not None:
                conn.execute("ROLLBACK")
                existing_dict = dict(existing_row)
                noop_core = {
                    "action": "noop",
                    "repaired": False,
                    "task_id": task_id,
                    "reason": "attribution_already_exists",
                    "audit_event_id": None,
                    "existing_row": existing_dict,
                }
                return {**noop_core, "receipt_sha256": _receipt_hash(noop_core)}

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
                    task_id, project, agent, role, task_type, worktree_path,
                    codex_logs_path, repo_url, git_branch, started_at, now, status,
                    CONTEXT_SCHEMA_VERSION, "", "", "", "",
                    0, 0, previous_task_id, retry_of,
                    fallback_of, started_at, completed_at, outcome,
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
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    return retry_on_sqlite_lock(_insert_atomic)
