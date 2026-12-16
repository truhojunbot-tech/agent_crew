#!/usr/bin/env python3
"""Repo-owned, evidence-gated crew runtime swap. Never changes live STOP state.

Usage: runtime_swap.sh PROJECT FULL_SHA preflight|go|post [--accept-env-diff KEY[,KEY]]
       runtime_swap.sh PROJECT FULL_SHA go --decision-id T0-ID --actor NAME
Use the project's private fleet.env and cea.env files. A rollback uses
this same command with the previous full SHA after a healthy swap. For recovery
after a failed relaunch, see docs/runtime_swap.md. Only spawned groups may be SIGKILLed.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import grp
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent_crew.cea_launch import parse_env_file, resolve_cea_file
if __package__:
    from .spawn_from_env import launch_env, parse_env
else:
    from spawn_from_env import launch_env, parse_env

SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
PROJECT = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project")
    parser.add_argument("sha")
    parser.add_argument("step", choices=("preflight", "go", "post"))
    parser.add_argument("--accept-env-diff", default="", metavar="KEY[,KEY]")
    parser.add_argument("--decision-id", default="", metavar="T0-ID")
    parser.add_argument("--actor", default=None, metavar="NAME")
    args = parser.parse_args(argv)
    if not PROJECT.fullmatch(args.project):
        parser.error("project must be a simple name")
    if not SHA.fullmatch(args.sha):
        parser.error("sha must be a full lowercase git object ID")
    if args.step == "go" and not args.decision_id.strip():
        parser.error("go requires --decision-id")
    args.actor = (args.actor if args.actor is not None else
                  os.environ.get("AGENT_CREW_SWAP_ACTOR", "")).strip()
    if args.step == "go" and not args.actor:
        parser.error("go requires --actor NAME or AGENT_CREW_SWAP_ACTOR")
    if args.step == "go" and args.actor and not PROJECT.fullmatch(args.actor):
        parser.error("actor must be a simple name")
    names = args.accept_env_diff.split(",") if args.accept_env_diff else []
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names):
        parser.error("--accept-env-diff needs comma-separated key names")
    args.accept_env_diff = set(names)
    return args


@contextmanager
def swap_lock(directory: Path):
    """Hold the project launcher lock for one complete swap step."""
    lock_path = directory / "swap.lock"
    pid_path = directory / "swap.pid"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            try:
                holder = pid_path.read_text().strip() or "unknown"
            except OSError:
                holder = "unknown"
            raise RuntimeError(f"swap already running; holder pid {holder}") from exc
        pid_path.write_text(str(os.getpid()) + "\n")
        try:
            yield
        finally:
            pid_path.unlink(missing_ok=True)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def recheck_precheck(project: str) -> None:
    """Repeat the owner precheck at the process boundary without echoing its output."""
    command = os.environ.get("AGENT_CREW_SWAP_PRECHECK", "").strip()
    if not command:
        raise RuntimeError("AGENT_CREW_SWAP_PRECHECK is unset")
    if command == "none":
        return
    try:
        result = subprocess.run([*shlex.split(command), project], capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"swap precheck timed out for {project}") from None
    if result.returncode:
        raise RuntimeError(f"swap precheck refused {project} (rc={result.returncode})")


def verify_swap_decision(project: str, sha: str, decision_id: str,
                         env: dict[str, str], actor: str) -> None:
    """Use the same signed-snapshot T0 authority as crew resume for the target build."""
    from agent_crew.cea.wiring import build_wiring
    from agent_crew.queue import SnapshotLooseningAuthority

    wiring = build_wiring(env, project=project)
    snapshot = wiring.providers.get("snapshots")
    if snapshot is None or wiring.authority is None:
        raise RuntimeError("swap T0 decision cannot be verified from a signed snapshot")
    authority = SnapshotLooseningAuthority(snapshot, build_commit=sha,
                                           runtime=project, project=project)
    verdict = authority.verify(frm="STOPPED", to="ACTIVE", who=f"owner:{actor}",
                               decision_id=decision_id)
    if not verdict.granted:
        raise RuntimeError(f"swap T0 decision refused: {verdict.reason}")


def repoint_cli_source(home: Path, source: Path, sha: str) -> bool:
    """Point cli_src at the checkout only after every configured crew serves it."""
    root = home / ".agent_crew"
    problems = []
    state_paths = sorted(root.glob("*/state.json"))
    for state_path in state_paths:
        project = state_path.parent.name
        try:
            port = int(json.loads(state_path.read_text())["port"])
            if not 0 < port <= 65535:
                raise ValueError("invalid port")
        except (OSError, ValueError, KeyError, TypeError):
            problems.append((str(state_path), "unreadable state or port"))
            continue
        try:
            health = api(port, "/health", project)
            if not isinstance(health, dict) or not isinstance(health.get("build"), dict):
                problems.append((str(port), "malformed health"))
            elif health.get("project") != project or health["build"].get("commit") != sha:
                problems.append((str(port), "build differs"))
        except Exception:  # noqa: BLE001 — an optional CLI update cannot fail a verified post
            problems.append((str(port), "health unavailable"))
    if not state_paths:
        problems.append((str(root), "no crew state files"))
    if problems:
        for label, reason in problems:
            print(f"CLI source unchanged: {label}: {reason}")
        return False
    target = root / "cli_src"
    temporary = root / f".cli_src-{os.getpid()}"
    try:
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(source)
        os.replace(temporary, target)
    except Exception:  # noqa: BLE001 — symlink failure is non-fatal after verified post
        print("CLI source unchanged: cli_src: update failed")
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def project_env_files(directory: Path) -> tuple[Path, Path]:
    fleet_file = directory / "fleet.env"
    if not fleet_file.is_file() or fleet_file.resolve() != directory.resolve() / "fleet.env":
        raise RuntimeError("fleet.env missing for project")
    cea_file = resolve_cea_file(directory)
    if cea_file.resolve() != directory.resolve() / "cea.env":
        raise RuntimeError("CEA env must be project-local cea.env")
    if not cea_file.is_file():
        raise RuntimeError("project-local cea.env missing")
    return fleet_file, cea_file


def check_env_diff(live_raw: bytes, declared: dict[str, str], evidence: Path,
                   accepted: set[str]) -> None:
    live_names = set(parse_env(complete_environ(live_raw)))
    declared_names = set(declared)
    diff = {"live_but_undeclared": sorted(live_names - declared_names),
            "declared_but_not_live": sorted(declared_names - live_names)}
    write_json(evidence / "env_diff.json", diff)
    names = (live_names - declared_names) | (declared_names - live_names)
    if names != accepted:
        raise RuntimeError("env diff requires --accept-env-diff naming exactly: "
                           + ", ".join(sorted(names)))


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def check_checkout(path: Path, sha: str) -> None:
    if not (path / "src" / "agent_crew").is_dir():
        raise RuntimeError(f"runtime dir missing: {path}")
    head = run("git", "-C", str(path), "rev-parse", "HEAD")
    if head != sha:
        raise RuntimeError(f"runtime HEAD {head} != {sha}")
    if run("git", "-C", str(path), "status", "--porcelain"):
        raise RuntimeError(f"runtime dirty: {path}")


def prepare_checkout(path: Path, sha: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # The source is the checked-out agent_crew repository, not Alfred scratch.
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", str(REPO), str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--quiet", "--detach", sha], check=True)
    check_checkout(path, sha)


# External push/pull claim sources that survive a runtime restart because
# _requeue_orphans() resets only claim_source == "dispatcher" (#1274).
# In-process workers (dispatcher, script_tester) and missing/unknown sources
# are intentionally excluded so the idle check fails closed.
# Push claims additionally require verified current-attempt channel/owner and
# recoverable handoff evidence so unbound/in-flight local handoffs still block.
CARRYABLE_PUSH_CLAIM_SOURCES = frozenset({
    "chatgpt_push",
    "cloud_push",
})
CARRYABLE_PULL_CLAIM_SOURCES = frozenset({
    "http_poll",
    "mcp",
})
CARRYABLE_CLAIM_SOURCES = CARRYABLE_PUSH_CLAIM_SOURCES | CARRYABLE_PULL_CLAIM_SOURCES

_PUSH_EXPECTED_CHANNEL = {
    "chatgpt_push": "chatgpt_review",
    "cloud_push": "claude_cloud",
}
_PUSH_OWNER_PREFIX = {
    "chatgpt_push": "chatgpt:",
    "cloud_push": "cloud:",
}
_ATTEMPT_END_EVENTS = frozenset({
    "requeued",
    "result",
    "dispatcher_failed",
    "cancelled",
    "force_failed",
    "codex_quota_parked",
    "duplicate_review_refused",
    "requeue_refused_no_receipt",
})
_SHA40_RE = re.compile(r"[0-9a-fA-F]{40}")
_CHATGPT_TARGET_RE = re.compile(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9]\d*)")
_SNAPSHOT_REQUIRED_TASK_COLUMNS = frozenset({
    "task_id",
    "status",
    "task_type",
    "claim_source",
    "pr_number",
    "context",
    "push_at",
    "claimed_at",
    "claimed_via",
    "dispatched_at",
    "dispatch_channel",
    "dispatch_agent",
    "dispatch_target",
    "dispatch_attempt",
    "lease_owner",
    "lease_expires_at",
})


def _is_positive_int(value) -> bool:
    return type(value) is int and value > 0


def _is_positive_finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _thread_matches_target(thread, target_repo: str, target_num: int) -> bool:
    return (
        isinstance(thread, dict)
        and isinstance(thread.get("repo"), str)
        and thread["repo"].strip().casefold() == target_repo
        and _is_positive_int(thread.get("number"))
        and thread["number"] == target_num
    )


def _validate_push_handoff(
    task_id: str,
    claim_source: str,
    detail: dict | None,
    *,
    dispatch_pane_id: str | None = None,
) -> str | None:
    """Return None when a push claim has current-attempt, recoverable handoff evidence.

    Excludes stale prior-attempt metadata by requiring a matching ``dispatched``
    event strictly after the latest ``claimed`` event (with no intervening end
    event) plus source-specific recoverable handoff proof.
    """
    if not isinstance(detail, dict):
        return "missing_execution_state"
    if "task_id" in detail and detail["task_id"] != task_id:
        return "malformed_execution_state"
    if "status" in detail and detail["status"] != "in_progress":
        return "status_changed"
    execution = detail.get("execution")
    if not isinstance(execution, dict):
        return "missing_execution_state"
    context = detail.get("context")
    if context is None:
        context = {}
    if not isinstance(context, dict):
        return "malformed_execution_state"

    expected_channel = _PUSH_EXPECTED_CHANNEL[claim_source]
    expected_owner = f"{_PUSH_OWNER_PREFIX[claim_source]}{task_id}"
    claimed_via = execution.get("claimed_via")
    if claimed_via is not None and claimed_via != claim_source:
        return "claim_via_mismatch"

    dispatch_channel = execution.get("dispatch_channel")
    lease_owner = execution.get("lease_owner")
    dispatch_attempt = execution.get("dispatch_attempt")
    dispatched_at = execution.get("dispatched_at")
    dispatch_target = execution.get("dispatch_target")
    if (
        dispatch_channel != expected_channel
        or lease_owner != expected_owner
        or not _is_positive_int(dispatch_attempt)
        or not _is_positive_finite(dispatched_at)
    ):
        return "unbound_push"

    events = execution.get("events")
    if not isinstance(events, list) or any(not isinstance(ev, dict) for ev in events):
        return "missing_exec_events"
    last_claim_idx = None
    for idx, ev in enumerate(events):
        if ev.get("event") == "claimed":
            last_claim_idx = idx
    if last_claim_idx is None:
        return "missing_claim_event"
    claim_via_ev = events[last_claim_idx].get("via")
    if claim_via_ev not in (None, claim_source):
        return "claim_via_mismatch"

    current_events = events[last_claim_idx + 1:]
    if any(ev.get("event") in _ATTEMPT_END_EVENTS for ev in current_events):
        return "attempt_ended"

    disp_idx = None
    for idx, ev in enumerate(current_events):
        if ev.get("event") == "dispatched":
            disp_idx = idx
    if disp_idx is None:
        return "stale_dispatch"
    disp_event = current_events[disp_idx]
    if (
        disp_event.get("channel") != expected_channel
        or disp_event.get("lease_owner") != expected_owner
        or disp_event.get("attempt") != dispatch_attempt
    ):
        return "stale_dispatch"
    if dispatch_target is not None and disp_event.get("target") != dispatch_target:
        return "stale_dispatch"

    post_dispatch_events = current_events[disp_idx + 1:]

    if claim_source == "chatgpt_push":
        if detail.get("task_type") not in (None, "review"):
            return "invalid_push_task_type"
        target_match = (
            _CHATGPT_TARGET_RE.fullmatch(dispatch_target)
            if isinstance(dispatch_target, str) else None
        )
        if target_match is None:
            return "invalid_dispatch_target"
        target_repo = target_match.group(1).casefold()
        target_num = int(target_match.group(2))

        pr_number = context.get("pr_number") or detail.get("pr_number")
        sha = context.get("reviewed_sha")
        if not _is_positive_int(pr_number) or not isinstance(sha, str) or not _SHA40_RE.fullmatch(sha):
            return "unpinned_review"
        sha_lower = sha.lower()

        # Proof (a): bound posted-request event for the current pinned sha.
        posted_events = [
            ev for ev in events
            if ev.get("event") == "chatgpt_request_posted"
            and str(ev.get("sha") or "").lower() == sha_lower
        ]
        if len(posted_events) == 1:
            posted = posted_events[0]
            comment_id = posted.get("request_comment_id")
            if (
                _is_positive_int(comment_id)
                and _thread_matches_target(posted.get("thread"), target_repo, target_num)
                and context.get("chatgpt_request_comment_id") == comment_id
                and _thread_matches_target(context.get("chatgpt_thread"), target_repo, target_num)
            ):
                return None

        # Proof (b): current-attempt push with recorded comment + thread binding
        # (covers both adopted requests and pre-#1256 posted requests).
        has_current_push = any(ev.get("event") == "pushed" for ev in post_dispatch_events)
        pending_sha = context.get("chatgpt_request_pending_sha")
        if (
            has_current_push
            and _is_positive_finite(execution.get("push_at"))
            and _is_positive_int(context.get("chatgpt_request_comment_id"))
            and _thread_matches_target(context.get("chatgpt_thread"), target_repo, target_num)
            and (not pending_sha or (isinstance(pending_sha, str) and pending_sha.lower() == sha_lower))
        ):
            return None

        # Proof (c): recoverable frozen/pending intent for the current sha
        # (e.g. request_unconfirmed after post readback, recoverable by reconciler).
        frozen_events = [
            ev for ev in events
            if ev.get("event") == "chatgpt_request_frozen"
            and str(ev.get("sha") or "").lower() == sha_lower
        ]
        if len(frozen_events) == 1 and isinstance(frozen_events[0].get("request"), dict):
            req = frozen_events[0]["request"]
            if (
                _thread_matches_target(req.get("thread"), target_repo, target_num)
                and isinstance(pending_sha, str)
                and pending_sha.lower() == sha_lower
                and context.get("chatgpt_request_pending_thread") == req.get("thread")
            ):
                return None
        if (
            isinstance(pending_sha, str)
            and pending_sha.lower() == sha_lower
            and _thread_matches_target(context.get("chatgpt_request_pending_thread"), target_repo, target_num)
            and _is_positive_finite(context.get("chatgpt_request_pending_at"))
            and isinstance(context.get("chatgpt_request_pending_base"), str)
            and _SHA40_RE.fullmatch(context["chatgpt_request_pending_base"])
            and isinstance(context.get("chatgpt_request_pending_producer"), str)
            and bool(context["chatgpt_request_pending_producer"].strip())
        ):
            return None

        return "handoff_incomplete"

    if claim_source == "cloud_push":
        has_current_push = any(ev.get("event") == "pushed" for ev in post_dispatch_events)
        session_id = context.get("cloud_session_id")
        launched_at = context.get("cloud_launched_at")
        if not (
            has_current_push
            and _is_positive_finite(execution.get("push_at"))
            and isinstance(session_id, str)
            and bool(session_id.strip())
            and _is_positive_finite(launched_at)
        ):
            return "handoff_incomplete"
        if dispatch_pane_id is not None and dispatch_pane_id != f"cloud:{session_id}":
            return "handoff_incomplete"
        return None

    return "unsupported_push_source"


def _fetch_push_task_details(
    port: int,
    project: str,
    tasks_payload,
    leases_payload,
) -> dict[str, dict]:
    """Fetch read-only GET /tasks/{id} execution state for candidate push claims."""
    tasks = _extract_task_list(tasks_payload, error_message="task response malformed")
    running = [task for task in tasks if task.get("status") == "in_progress"]
    lease_rows = _extract_lease_rows(leases_payload) if leases_payload is not None else []
    if not running and not lease_rows:
        return {}

    task_by_id: dict[str, dict] = {}
    for task in running:
        task_id = _valid_task_id(task)
        if task_id is not None and task_id not in task_by_id:
            task_by_id[task_id] = task
    lease_by_id: dict[str, dict] = {}
    for row in lease_rows:
        task_id = _valid_task_id(row)
        if task_id is not None and task_id not in lease_by_id:
            lease_by_id[task_id] = row

    details: dict[str, dict] = {}
    for task_id in sorted(set(task_by_id) | set(lease_by_id)):
        task_row = task_by_id.get(task_id)
        lease_row = lease_by_id.get(task_id)
        task_source = (task_row.get("claim_source")
                       if task_row is not None and "claim_source" in task_row else None)
        lease_source = (lease_row.get("claim_source")
                        if lease_row is not None and "claim_source" in lease_row else None)
        effective_source = lease_source if lease_source is not None else task_source
        if (
            effective_source not in CARRYABLE_PUSH_CLAIM_SOURCES
            or (task_source is not None and lease_source is not None and task_source != lease_source)
            or any(row is not None and (bool(row.get("has_dispatcher_lease")) or bool(row.get("orphan")))
                   for row in (task_row, lease_row))
        ):
            continue
        if task_row is not None and isinstance(task_row.get("execution"), dict):
            details[task_id] = task_row
            continue
        quoted_id = urllib.parse.quote(task_id, safe="")
        try:
            detail = api(port, f"/tasks/{quoted_id}", project)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"queue not idle: push task {task_id} unreadable (HTTP {exc.code})"
            ) from None
        if not isinstance(detail, dict):
            raise RuntimeError(f"task detail response malformed for {task_id}")
        details[task_id] = detail
    return details


def _extract_task_list(payload, *, error_message: str) -> list[dict]:
    if isinstance(payload, list):
        tasks = payload
    elif isinstance(payload, dict):
        tasks = payload.get("tasks")
    else:
        tasks = None
    if not isinstance(tasks, list) or any(not isinstance(task, dict) for task in tasks):
        raise RuntimeError(error_message)
    return tasks


def _needs_lease_lookup(payload) -> bool:
    tasks = _extract_task_list(payload, error_message="task response malformed")
    running = [task for task in tasks if task.get("status") == "in_progress"]
    return any("claim_source" not in task for task in running)


def _extract_lease_rows(leases_payload) -> list[dict]:
    rows = _extract_task_list(leases_payload, error_message="lease response malformed")
    if isinstance(leases_payload, dict):
        for key in ("in_progress", "listed"):
            if key in leases_payload:
                value = leases_payload[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise RuntimeError("lease response malformed")
        if "listed" in leases_payload and leases_payload["listed"] != len(rows):
            raise RuntimeError("lease response incomplete")
        if "in_progress" in leases_payload and leases_payload["in_progress"] != len(rows):
            raise RuntimeError("lease response incomplete")
    return [row for row in rows if row.get("status", "in_progress") == "in_progress"]


def _valid_task_id(row: dict) -> str | None:
    task_id = row.get("task_id")
    if isinstance(task_id, str) and task_id.strip():
        return task_id
    return None


def _claim_source_label(value) -> str:
    if isinstance(value, str) and value:
        return value
    return "missing"


def require_no_running_work(payload, leases_payload=None, task_details=None) -> list[dict]:
    """Fail closed on any in-progress row a restart would orphan or cannot verify.

    Returns carried restart-safe push/pull lease summaries sorted by task_id.
    """
    tasks = _extract_task_list(payload, error_message="task response malformed")
    running = [task for task in tasks if task.get("status") == "in_progress"]
    lease_rows = _extract_lease_rows(leases_payload) if leases_payload is not None else []
    if task_details is not None and not isinstance(task_details, dict):
        raise RuntimeError("task detail response malformed")
    if not running and not lease_rows:
        return []

    lease_by_id: dict[str, dict] = {}
    blocking: list[str] = []
    seen_task_ids: set[str] = set()
    for row in lease_rows:
        task_id = _valid_task_id(row)
        if task_id is None:
            blocking.append(f"<missing-id>:{_claim_source_label(row.get('claim_source'))}")
            continue
        if task_id in lease_by_id:
            raise RuntimeError("lease response malformed")
        lease_by_id[task_id] = row

    carried: list[dict] = []

    def classify(task_row: dict | None, lease_row: dict | None) -> None:
        source_row = task_row if task_row is not None else lease_row
        assert source_row is not None
        task_id = _valid_task_id(source_row)
        task_source = (task_row.get("claim_source")
                       if task_row is not None and "claim_source" in task_row else None)
        lease_source = (lease_row.get("claim_source")
                        if lease_row is not None and "claim_source" in lease_row else None)
        effective_source = lease_source if lease_source is not None else task_source

        if task_id is None:
            blocking.append(f"<missing-id>:{_claim_source_label(effective_source)}")
            return

        if leases_payload is not None and lease_row is None:
            blocking.append(f"{task_id}:missing_lease")
            return

        if any(row is not None and (bool(row.get("has_dispatcher_lease")) or bool(row.get("orphan")))
               for row in (task_row, lease_row)):
            blocking.append(f"{task_id}:{_claim_source_label(effective_source)}")
            return

        if task_source is not None and lease_source is not None and task_source != lease_source:
            blocking.append(f"{task_id}:conflict")
            return

        if not isinstance(effective_source, str) or effective_source not in CARRYABLE_CLAIM_SOURCES:
            blocking.append(f"{task_id}:{_claim_source_label(effective_source)}")
            return

        if effective_source in CARRYABLE_PUSH_CLAIM_SOURCES:
            detail = (
                task_details.get(task_id)
                if task_details is not None
                else (task_row if task_row is not None and "execution" in task_row else None)
            )
            push_reason = _validate_push_handoff(task_id, effective_source, detail)
            if push_reason is not None:
                blocking.append(f"{task_id}:{push_reason}")
                return

        entry: dict = {"task_id": task_id, "claim_source": effective_source}
        task_type = ((lease_row.get("task_type") if lease_row else None)
                     or (task_row.get("task_type") if task_row else None))
        if task_type:
            entry["task_type"] = task_type
        if lease_row is not None and lease_row.get("idle_s") is not None:
            entry["idle_s"] = lease_row["idle_s"]
        agent_override = lease_row.get("agent_override") if lease_row else None
        if agent_override is None and task_row is not None:
            ctx = task_row.get("context")
            if isinstance(ctx, dict):
                agent_override = ctx.get("agent_override") or None
        if agent_override:
            entry["agent_override"] = agent_override
        carried.append(entry)

    for task in running:
        task_id = _valid_task_id(task)
        if task_id is None:
            classify(task, None)
            continue
        if task_id in seen_task_ids:
            raise RuntimeError("task response malformed")
        seen_task_ids.add(task_id)
        classify(task, lease_by_id.get(task_id))

    for task_id, lease_row in lease_by_id.items():
        if task_id not in seen_task_ids:
            classify(None, lease_row)

    if blocking:
        detail = ", ".join(blocking)
        raise RuntimeError(f"queue not idle: {len(blocking)} in-progress task(s) ({detail})")

    carried.sort(key=lambda item: item["task_id"])
    return carried


def revalidate_carried_leases_snapshot(
    snapshot_db: Path,
    carried_leases: list[dict],
) -> list[dict]:
    """Revalidate all in-progress rows directly against the frozen go SQLite snapshot.

    Refuses any new, non-carryable, conflicting, or unresolved push claim present
    in ``tasks.db.pre`` before signalling the old listener.
    """
    carried_by_id = {row["task_id"]: row for row in carried_leases}
    with sqlite3.connect(snapshot_db) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        ids = [
            row["task_id"]
            for row in db.execute(
                "SELECT task_id FROM tasks WHERE status = 'in_progress' ORDER BY task_id"
            ).fetchall()
        ]
        if not ids:
            return []

        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(tasks)").fetchall()
        }
        has_events_table = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'task_exec_events'"
            ).fetchone()
            is not None
        )
        if not _SNAPSHOT_REQUIRED_TASK_COLUMNS.issubset(columns) or not has_events_table:
            raise RuntimeError(
                "queue not idle (go snapshot): execution state schema incomplete"
            )

        has_pane_col = "dispatch_pane_id" in columns
        select_cols = sorted(_SNAPSHOT_REQUIRED_TASK_COLUMNS) + (
            ["dispatch_pane_id"] if has_pane_col else []
        )
        rows = db.execute(
            f"SELECT {', '.join(select_cols)} FROM tasks "
            "WHERE status = 'in_progress' ORDER BY task_id"
        ).fetchall()

        events_by_id: dict[str, list[dict]] = {}
        blocking: list[str] = []
        revalidated: list[dict] = []

        for row in rows:
            task_id = row["task_id"]
            if not isinstance(task_id, str) or not task_id.strip():
                blocking.append("<missing-id>:unknown")
                continue
            claim_source = row["claim_source"] or "unknown"
            if claim_source not in CARRYABLE_CLAIM_SOURCES:
                blocking.append(f"{task_id}:{_claim_source_label(claim_source)}")
                continue
            prior = carried_by_id.get(task_id)
            if prior is None:
                blocking.append(f"{task_id}:new_since_check")
                continue
            if prior.get("claim_source") != claim_source:
                blocking.append(f"{task_id}:conflict")
                continue

            if claim_source in CARRYABLE_PUSH_CLAIM_SOURCES:
                raw_ctx = row["context"]
                try:
                    parsed_ctx = json.loads(raw_ctx) if raw_ctx else {}
                except (TypeError, ValueError):
                    blocking.append(f"{task_id}:malformed_execution_state")
                    continue
                if not isinstance(parsed_ctx, dict):
                    blocking.append(f"{task_id}:malformed_execution_state")
                    continue

                ev_list: list[dict] = []
                corrupt_event = False
                for ev in db.execute(
                    "SELECT event_id, event, at, fields FROM task_exec_events "
                    "WHERE task_id = ? ORDER BY event_id",
                    (task_id,),
                ).fetchall():
                    try:
                        fields = json.loads(ev["fields"] or "{}")
                    except (TypeError, ValueError):
                        corrupt_event = True
                        break
                    if not isinstance(fields, dict):
                        corrupt_event = True
                        break
                    ev_list.append({
                        "event_id": ev["event_id"],
                        "event": ev["event"],
                        "at": ev["at"],
                        **fields,
                    })
                if corrupt_event:
                    blocking.append(f"{task_id}:malformed_execution_state")
                    continue
                events_by_id[task_id] = ev_list

                detail = {
                    "task_id": task_id,
                    "status": row["status"],
                    "task_type": row["task_type"],
                    "pr_number": row["pr_number"],
                    "context": parsed_ctx,
                    "execution": {
                        "push_at": row["push_at"],
                        "claimed_at": row["claimed_at"],
                        "claimed_via": row["claimed_via"],
                        "dispatched_at": row["dispatched_at"],
                        "dispatch_channel": row["dispatch_channel"],
                        "dispatch_agent": row["dispatch_agent"],
                        "dispatch_target": row["dispatch_target"],
                        "dispatch_attempt": row["dispatch_attempt"],
                        "lease_owner": row["lease_owner"],
                        "lease_expires_at": row["lease_expires_at"],
                        "events": events_by_id[task_id],
                    },
                }
                pane_id = row["dispatch_pane_id"] if has_pane_col else None
                push_reason = _validate_push_handoff(
                    task_id, claim_source, detail, dispatch_pane_id=pane_id,
                )
                if push_reason is not None:
                    blocking.append(f"{task_id}:{push_reason}")
                    continue

            revalidated.append(dict(prior))

    if blocking:
        detail = ", ".join(blocking)
        raise RuntimeError(
            f"queue not idle (go snapshot): {len(blocking)} in-progress task(s) ({detail})"
        )
    revalidated.sort(key=lambda item: item["task_id"])
    return revalidated


def print_carried_leases(carried: list[dict]) -> None:
    if not carried:
        return
    print(f"CARRIED_LEASES count={len(carried)}", flush=True)
    for row in carried:
        parts = [f"task_id={row['task_id']}", f"claim_source={row['claim_source']}"]
        if row.get("task_type"):
            parts.append(f"task_type={row['task_type']}")
        if row.get("idle_s") is not None:
            parts.append(f"idle_s={row['idle_s']}")
        print("CARRIED_LEASE " + " ".join(parts), flush=True)


def api(port: int, path: str, project: str, *, max_timeout: float | None = None):
    raw_timeout = os.environ.get("AGENT_CREW_SWAP_API_TIMEOUT_S", "30")
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise ValueError("AGENT_CREW_SWAP_API_TIMEOUT_S must be a positive finite number") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("AGENT_CREW_SWAP_API_TIMEOUT_S must be a positive finite number")
    if max_timeout is not None:
        timeout = min(timeout, max_timeout)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"X-Agent-Crew-Project": project},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def listener_pid(port: int) -> int:
    result = run("ss", "-ltnp")
    for line in result.splitlines():
        if f"127.0.0.1:{port} " in line:
            found = re.search(r"pid=(\d+)", line)
            if found:
                return int(found.group(1))
    raise RuntimeError(f"no listener for 127.0.0.1:{port}")


def enter_client_group(broker_socket: str, argv: list[str], cea_file: Path) -> None:
    """Run preflight/go with the same socket group as spawn_from_env."""
    if not broker_socket:
        return
    gid = os.stat(Path(broker_socket).parent).st_gid
    if os.getegid() == gid:
        return
    group = grp.getgrgid(gid).gr_name
    command = ["env", f"HOME={Path.home()}",
               f"AGENT_CREW_SWAP_CEA_ENV_FILE={cea_file}",
               sys.executable, str(Path(__file__).resolve()), *argv]
    os.execvp("sg", ["sg", group, "-c", shlex.join(command)])
    raise RuntimeError("client-group relaunch returned unexpectedly")


def complete_environ(raw: bytes) -> bytes:
    """Never proceed to relaunch with an empty or truncated environment dump."""
    if not raw or not raw.endswith(b"\0"):
        raise RuntimeError("captured environment missing or incomplete")
    return raw


def read_live_environ(pid: int) -> bytes:
    """Capture only for comparison and recovery source discovery."""
    return complete_environ((Path("/proc") / str(pid) / "environ").read_bytes())


def counts(db_path: Path) -> list[tuple[str, int]]:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT status, count(*) FROM tasks GROUP BY status ORDER BY status").fetchall()


def pending_task_ids(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as db:
        return [row[0] for row in db.execute(
            "SELECT task_id FROM tasks WHERE status='pending' ORDER BY task_id")]


def review_inventory(db_path: Path, gh=None):
    """Classify the paused snapshot without mutating or retroactively freezing any row."""
    from agent_crew import chatgpt_review as cr
    gh = gh or cr.GhClient()
    inventory, threads = [], {}
    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
                "SELECT * FROM tasks WHERE task_type='review' AND dispatch_channel='chatgpt_review' "
                "AND status IN ('pending','in_progress') ORDER BY task_id"):
            task = cr.TaskQueue._task_from_row(row)
            pr, sha = cr._pinned(task)
            ctx = task.context
            artifact, request, _ = cr.TaskQueue._review_state_on(db, task.task_id, sha)
            if artifact:
                kind = "a" if request else "b"
            elif sha and ctx.get("chatgpt_request_pending_sha") == sha:
                kind = "c"
            else:
                target = cr._INTAKE_RE.fullmatch(row["dispatch_target"] or "")
                carrier = ((target[1], int(target[2])) if target else
                           cr.request_thread(ctx.get("repo"), pr)[0])
                if carrier and carrier not in threads:
                    threads[carrier] = gh.comments(*carrier)
                rows = threads.get(carrier)
                kind = "unknown" if rows is None or not sha else "e"
                for comment in rows or ():
                    header = cr._REQUEST_HEADER_RE.fullmatch(cr._first_line(comment))
                    if (header and header.groups()[:4] == (task.project, task.task_id, str(pr), sha)
                            and cr._author(comment) == gh.viewer_login()):
                        kind = "d"
                        break
            inventory.append(dict(task_id=task.task_id, sha=sha, status=row["status"],
                                  push_not_before=ctx.get("push_not_before"), classification=kind))
    return inventory


def paused(db_path: Path, health: dict) -> None:
    if health.get("stop", {}).get("paused") is not True:
        raise RuntimeError("runtime STOP must be paused before and after swap")
    with sqlite3.connect(db_path) as db:
        row = db.execute("SELECT paused FROM runtime_stop WHERE id=1").fetchone()
    if row is None or row[0] != 1:
        raise RuntimeError("database runtime STOP is not paused")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def startup_budget_seconds() -> float:
    budget = float(os.environ.get("AGENT_CREW_SWAP_STARTUP_BUDGET_SECONDS", "900"))
    if not 0 < budget <= 86400:
        raise ValueError("AGENT_CREW_SWAP_STARTUP_BUDGET_SECONDS must be positive and at most 86400")
    return budget


def wait_for_health(port: int, project: str, expected_sha: str, pid: int,
                    budget: float) -> dict:
    started = time.monotonic()
    next_notice = started + 30
    while True:
        if not process_alive(pid):
            raise RuntimeError(f"new process {pid} died before health")
        remaining = budget - (time.monotonic() - started)
        if remaining <= 0:
            raise RuntimeError(f"startup budget expired after {budget:g}s")
        try:
            health = api(port, "/health", project, max_timeout=remaining)
        except (OSError, ValueError):
            health = None
        now = time.monotonic()
        if now - started >= budget:
            raise RuntimeError(f"startup budget expired after {budget:g}s")
        if health is not None:
            if health.get("project") != project:
                raise RuntimeError(f"relaunch project differs: {health.get('project')} != {project}")
            served_sha = health.get("build", {}).get("commit")
            if served_sha != expected_sha:
                raise RuntimeError(f"relaunch build SHA differs: {served_sha} != {expected_sha}")
            return health
        if now >= next_notice:
            print(f"STARTING pid={pid} elapsed={now - started:.0f}s", flush=True)
            next_notice = now + 30
        time.sleep(min(1, budget - (now - started)))


def spawn_runtime(env_dump: Path, cea_file: Path, log: Path, port: int,
                  source: Path, cwd: str) -> int:
    enable_child_reaping()
    command = [sys.executable, str(SCRIPT_DIR / "spawn_from_env.py"),
               str(env_dump), str(cea_file), str(log), str(port), str(source)]
    result = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
    try:
        pid = int(result.stdout.strip())
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("spawn did not report a process PID") from exc
    if pid <= 0:
        raise RuntimeError("spawn reported an invalid process PID")
    return pid


def enable_child_reaping() -> None:
    # Linux PR_SET_CHILD_SUBREAPER: adopt the launcher's server and orphaned
    # sg/uvicorn descendants so cleanup can reap them, not leave zombies to PID 1.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def spawned_group_alive(pid: int) -> bool:
    # Reap only children in this launch's dedicated process group.
    try:
        while os.waitpid(-pid, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_spawned_runtime(pid: int, port: int) -> None:
    # spawn_from_env starts a new session: the reported PID is also its PGID.
    # Never resolve the port to a kill target; it may belong to another recovery.
    if pid <= 1 or pid == os.getpgrp():
        raise RuntimeError("refusing to stop an invalid spawned process group")
    for sig, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            spawned_group_alive(pid)  # reap any already-exited children
            return
        deadline = time.monotonic() + grace
        while spawned_group_alive(pid):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        else:
            return
    raise RuntimeError(f"spawned process group {pid} still present after SIGKILL")


def previous_source(env_dump: Path, new_source: Path) -> Path:
    path = parse_env(complete_environ(env_dump.read_bytes())).get("PYTHONPATH", "")
    for entry in path.split(":"):
        source = Path(entry)
        if entry and source != new_source and (source / "agent_crew").is_dir():
            return source
    raise RuntimeError("captured PYTHONPATH has no previous runtime src")


def scrub_captured_env(evidence: Path) -> None:
    env_dump = evidence / "env.pre.nul"
    if env_dump.exists():
        (evidence / "env.pre.sha256").write_text(hashlib.sha256(env_dump.read_bytes()).hexdigest() + "\n")
        env_dump.unlink()


def mark_cea_expected(state_path: Path) -> None:
    """Keep recover's CEA requirement after the swap listener exits."""
    state = json.loads(state_path.read_text())
    state["cea_env_expected"] = True
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=state_path.parent,
                                         prefix=".state-", delete=False) as file:
            temporary = Path(file.name)
            json.dump(state, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary, state_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_step(args, home: Path, directory: Path) -> int:
    state_path = directory / "state.json"
    state = json.loads(state_path.read_text())
    port = int(state["port"])
    if port <= 0 or port > 65535:
        raise RuntimeError("invalid port in state.json")
    db_path = Path(state["db"]).resolve()
    if not db_path.is_relative_to(directory.resolve()):
        raise RuntimeError("DB path escapes project directory")
    checkout = home / "alfred" / "runtime" / f"agent_crew-{args.sha[:7]}"
    evidence = home / ".sev0-evidence" / f"crew-swap-{args.project}-{args.sha[:7]}"
    fleet_file, cea_file = project_env_files(directory)
    cea_env = parse_env_file(cea_file)
    prepare_checkout(checkout, args.sha)
    try:
        health = api(port, "/health", args.project)
    except (OSError, ValueError) as exc:
        if args.step == "post":
            raise RuntimeError(f"post refused: health unavailable: {exc}") from exc
        raise
    paused(db_path, health)
    # Ask only for running work: the full list took 5.5-8.7s on a 4274-task
    # queue and overran api()'s 8s timeout (#1152). require_no_running_work
    # still filters locally, so a server ignoring the query refuses correctly.
    # When in-progress rows omit claim_source, enrich via /tasks/orphans so
    # restart-safe push/pull leases can be carried while failing closed on
    # dispatcher/unknown claims (#1274).
    tasks_payload = api(port, "/tasks?status=in_progress", args.project)
    leases_payload = (api(port, "/tasks/orphans", args.project)
                      if _needs_lease_lookup(tasks_payload) else None)
    task_details = _fetch_push_task_details(
        port, args.project, tasks_payload, leases_payload,
    )
    carried_leases = require_no_running_work(
        tasks_payload, leases_payload, task_details=task_details,
    )
    try:
        pid = listener_pid(port)
    except RuntimeError:
        # /health on this exact port proves a listener even when ss hides its
        # PID across the sg group boundary. Only post can use this proof: go
        # still needs a verified PID to signal and preflight to read /proc.
        if args.step != "post":
            raise
        if health.get("build", {}).get("commit") != args.sha:
            raise RuntimeError(f"build SHA differs: {health.get('build', {}).get('commit')} != {args.sha}")
        pid = None
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.parent.chmod(0o700)
    evidence.mkdir(exist_ok=True)
    evidence.chmod(0o700)
    if args.step == "preflight":
        captured = read_live_environ(pid)
        (evidence / "env.pre.nul").write_bytes(captured)
        (evidence / "env.pre.nul").chmod(0o600)
        check_env_diff(captured, launch_env(fleet_file, cea_file, checkout / "src"),
                       evidence, args.accept_env_diff)
        subprocess.run([sys.executable, str(SCRIPT_DIR / "spawn_from_env.py"), "--probe-broker",
                        str(fleet_file), str(cea_file), str(checkout / "src")], check=True)
        (evidence / "cmdline.pre.nul").write_bytes((Path("/proc") / str(pid) / "cmdline").read_bytes())
        (evidence / "cwd.pre").write_text(os.readlink(Path("/proc") / str(pid) / "cwd"))
        write_json(evidence / "health.pre.json", health)
        write_json(evidence / "preflight.json", {"sha": args.sha, "project": args.project,
                                                 "pid": pid, "port": port,
                                                 "fleet_sha256": hashlib.sha256(fleet_file.read_bytes()).hexdigest(),
                                                 "cea_sha256": hashlib.sha256(cea_file.read_bytes()).hexdigest(),
                                                 "carried_leases": carried_leases,
                                                 "at": datetime.now(timezone.utc).isoformat()})
        print_carried_leases(carried_leases)
        print(f"PREFLIGHT_OK evidence={evidence}")
        return 0
    preflight = json.loads((evidence / "preflight.json").read_text())
    if preflight["sha"] != args.sha or preflight["project"] != args.project or preflight["port"] != port:
        raise RuntimeError("preflight evidence does not match this swap")
    if args.step == "go":
        if preflight["pid"] != pid:
            raise RuntimeError("listener changed since preflight")
        if (preflight.get("fleet_sha256") and
                hashlib.sha256(fleet_file.read_bytes()).hexdigest() != preflight["fleet_sha256"]):
            raise RuntimeError("fleet.env changed since preflight")
        if (preflight.get("cea_sha256") and
                hashlib.sha256(cea_file.read_bytes()).hexdigest() != preflight["cea_sha256"]):
            raise RuntimeError("cea.env changed since preflight")
        diff_path = evidence / "env_diff.json"
        if diff_path.is_file():
            diff = json.loads(diff_path.read_text())
            required = set(diff["live_but_undeclared"]) | set(diff["declared_but_not_live"])
            if required != args.accept_env_diff:
                raise RuntimeError("go requires --accept-env-diff naming exactly: "
                                   + ", ".join(sorted(required)))
        if not (evidence / "env.pre.nul").is_file():
            raise RuntimeError("captured environment missing")
        complete_environ((evidence / "env.pre.nul").read_bytes())
        # Recheck immediately before the process boundary; permissions may have changed.
        subprocess.run([sys.executable, str(SCRIPT_DIR / "spawn_from_env.py"), "--probe-broker",
                        str(fleet_file), str(cea_file), str(checkout / "src")], check=True)
        # Back up before the irreversible process boundary. SQLite backup is consistent
        # even with WAL enabled; retain the original state and pause files verbatim.
        with sqlite3.connect(db_path) as source, sqlite3.connect(evidence / "tasks.db.pre") as target:
            source.backup(target)
        (evidence / "tasks.db.pre.sha256").write_text(
            hashlib.sha256((evidence / "tasks.db.pre").read_bytes()).hexdigest() + "\n")
        shutil.copy2(state_path, evidence / "state.json.pre")
        if (directory / "pause.json").exists():
            shutil.copy2(directory / "pause.json", evidence / "pause.json.pre")
        carried_leases = revalidate_carried_leases_snapshot(
            evidence / "tasks.db.pre", carried_leases,
        )
        write_json(evidence / "counts.pre.json", counts(evidence / "tasks.db.pre"))
        write_json(evidence / "pending.pre.json", pending_task_ids(evidence / "tasks.db.pre"))
        write_json(evidence / "carried_leases.pre.json", carried_leases)
        write_json(evidence / "chatgpt_reviews.pre.json", review_inventory(evidence / "tasks.db.pre"))
        log = evidence / "server.log"
        env_dump = evidence / "env.pre.nul"
        cwd = (evidence / "cwd.pre").read_text()
        previous_sha = json.loads((evidence / "health.pre.json").read_text())["build"]["commit"]
        old_source = previous_source(env_dump, checkout / "src")
        budget = startup_budget_seconds()
        recheck_precheck(args.project)
        verify_swap_decision(args.project, args.sha, args.decision_id,
                             launch_env(fleet_file, cea_file, checkout / "src"), args.actor)
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            time.sleep(1)
            try:
                listener_pid(port)
            except RuntimeError:
                break
        else:
            raise RuntimeError("listener still active after SIGTERM; no SIGKILL issued")
        new_pid = None
        try:
            new_pid = spawn_runtime(fleet_file, cea_file, log, port, checkout / "src", cwd)
            after = wait_for_health(port, args.project, args.sha, new_pid, budget)
            paused(db_path, after)
            write_json(evidence / "health.post.json", after)
            if any(key.startswith("AGENT_CREW_CEA_") for key in cea_env):
                mark_cea_expected(state_path)
        except Exception:
            rollback_pid = None
            try:
                if new_pid is not None:
                    stop_spawned_runtime(new_pid, port)
                rollback_pid = spawn_runtime(fleet_file, cea_file, log, port, old_source, cwd)
                restored = wait_for_health(port, args.project, previous_sha, rollback_pid, budget)
                paused(db_path, restored)
                scrub_captured_env(evidence)
                print(f"ROLLBACK_OK served_sha={restored['build']['commit']}", flush=True)
            except Exception as rollback_error:
                cleanup_error = None
                if rollback_pid is not None:
                    try:
                        stop_spawned_runtime(rollback_pid, port)
                    except Exception as exc:
                        cleanup_error = exc
                try:
                    listening_pid = listener_pid(port)
                    listener_state = f"listener pid={listening_pid} remains; inspect before recovery"
                except RuntimeError:
                    listener_state = f"no listener on port {port}; run one explicit recover"
                try:
                    served_sha = api(port, "/health", args.project).get("build", {}).get("commit")
                except Exception:
                    served_sha = None
                print(f"ROLLBACK_FAILED served_sha={served_sha or 'unknown'} error={rollback_error}; "
                      f"{listener_state}; paused STOP/HOLD and epoch unchanged"
                      + (f"; cleanup failed: {cleanup_error}" if cleanup_error else ""), flush=True)
            raise
        scrub_captured_env(evidence)
        print_carried_leases(carried_leases)
        print(f"GO_DONE evidence={evidence}; run post")
        return 0
    # post: all evidence gates are mandatory and failures are explicit.
    if health.get("build", {}).get("commit") != args.sha:
        raise RuntimeError(f"build SHA differs: {health.get('build', {}).get('commit')} != {args.sha}")
    post_counts = counts(db_path)
    if post_counts != [tuple(row) for row in json.loads((evidence / "counts.pre.json").read_text())]:
        raise RuntimeError("task status counts changed across swap")
    post_pending = pending_task_ids(db_path)
    if post_pending != json.loads((evidence / "pending.pre.json").read_text()):
        raise RuntimeError("pending task IDs changed across swap")
    write_json(evidence / "counts.post.json", post_counts)
    write_json(evidence / "pending.post.json", post_pending)
    write_json(evidence / "carried_leases.post.json", carried_leases)
    write_json(evidence / "health.post.json", health)
    # The captured environment can carry provider tokens. It is needed only
    # until a verified post; retain its digest, not its secret contents.
    scrub_captured_env(evidence)
    try:
        repoint_cli_source(home, checkout / "src", args.sha)
    except Exception:  # noqa: BLE001 — verified post remains successful
        print("CLI source unchanged: cli_src: update unavailable")
    print_carried_leases(carried_leases)
    print(f"POST_OK evidence={evidence}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    home = Path.home()
    directory = home / ".agent_crew" / args.project
    if args.step in ("preflight", "go"):
        _, cea_file = project_env_files(directory)
        cea_env = parse_env_file(cea_file)
        enter_client_group(cea_env.get("AGENT_CREW_CEA_BROKER_SOCKET", ""),
                           list(sys.argv[1:] if argv is None else argv), cea_file)
    with swap_lock(directory):
        return _run_step(args, home, directory)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
