import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import socket
import subprocess
import sys
import time
from pathlib import Path

import click
from click.core import ParameterSource

from agent_crew import setup as setup_module
from agent_crew.cea_launch import client_command, parse_env_file, resolve_cea_file
from agent_crew.conformance_gate import (
    ConformancePersistenceFailure, _conformance_gate_allows_merge,
    _registry_capability_for_paths, _review_design_conformance_allows_merge,
    resolve_merge_lineage, test_pass_for_head,
)
from agent_crew.pipeline import ARTIFACT_KINDS
from agent_crew.protocol import normalize_pr_number
from agent_crew.queue import CANCEL_REASON_ATTEMPT, _TYPE_TO_ROLE
from agent_crew.worktree_default_branch import remote_default_branch
from agent_crew.role_mapping import (
    ROLE_ORDER,
    default_role_mapping,
    effective_role_mapping,
    is_gemini_family,
    pane_provider,
    provider_family,
    resolve_agent_role,
    validate_explicit_role_agents,
)

_DEFAULT_BASE = os.path.expanduser("~/.agent_crew")
_DEFAULT_AGENTS = "codex,claude"
logger = logging.getLogger(__name__)


def _merge_held(pr_number: int, repo: str) -> bool:
    """Re-read the coordinator hold right before a CLI auto-merge (#1082)."""
    from agent_crew import github
    hold = github.pr_hold_reason(pr_number, repo=repo)
    if hold:
        click.echo(f"  Not merging PR #{pr_number} — {hold} "
                   f"(label {github.COORDINATOR_HOLD_LABEL}); merge left to coordinator.")
    return bool(hold)


def _auto_merge_pr(
    pr_number: int | None,
    repo_url: str,
    *,
    queue,
    review_id: str,
    review_only: bool = False,
    impl_id: str = "",
    project: str = "",
    task: str = "",
    issue: int | None = None,
    db: str = "",
) -> bool:
    """Run the CLI auto-merge gates for an implement-rooted or review-rooted lineage (#1456)."""
    from agent_crew import github, script_tester
    from agent_crew.loop import _adapter_project

    if not pr_number:
        click.echo("  Note: no PR number in results — skipping auto-merge")
        return False
    if not github.check_gh_installed():
        click.echo("Warning: gh CLI not installed, skipping auto-merge")
        return False
    resolved_repo = repo_url or github.get_repo()
    if not resolved_repo:
        click.echo("Warning: cannot auto-merge — repo not determined")
        return False

    is_review_rooted = False
    gate_task_id = impl_id
    lineage = None
    review_head = ""
    if hasattr(queue, "get_eligible_task") and review_id:
        def _fetch_head() -> str:
            nonlocal review_head
            review_head = github.pr_head_sha(pr_number, repo=resolved_repo) or ""
            return review_head

        lineage = resolve_merge_lineage(
            queue, review_id, int(pr_number), head_sha_fn=_fetch_head)
        if lineage.error or lineage.kind not in ("implement", "review"):
            reason = lineage.error or f"conformance gate lineage unresolved for review {review_id}"
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — {reason}")
            return False
        is_review_rooted = lineage.kind == "review"
        gate_task_id = (lineage.review_task.task_id if is_review_rooted
                        else (impl_id or lineage.root_task.task_id))
    elif not impl_id:
        click.echo(f"Warning: cannot auto-merge PR #{pr_number} — "
                   f"conformance gate lineage unresolved for review {review_id}")
        return False

    if review_only:
        if not is_review_rooted:
            click.echo("--review-id requires a review-rooted lineage.")
            return False
        for ancestor in lineage.ancestors.values():
            declared = ancestor.context.get("repo")
            if declared and (not isinstance(declared, str)
                             or github._repo_slug(declared).lower() != resolved_repo.lower()):
                click.echo(f"Review {ancestor.task_id} specifies a different repository.")
                return False

    if is_review_rooted:
        decision = _review_design_conformance_allows_merge(
            queue, lineage, pr_number=int(pr_number), head_sha=review_head)
        if isinstance(decision, ConformancePersistenceFailure):
            click.echo(f"Warning: could not record conformance gate receipt: {decision.error} "
                       f"— not merging PR #{pr_number}.")
            return False
        if not decision:
            gate_record = queue.get_task_context(gate_task_id).get("conformance_gate", {})
            reason = gate_record.get("error") or f"conformance gate BLOCK on PR #{pr_number}"
            click.echo(f"  Conformance gate BLOCK — not merging PR #{pr_number}: {reason}")
            return False
        if queue.get_task_context(gate_task_id).get("conformance") == "external_pr_no_implement":
            click.echo(f"  Conformance: external_pr_no_implement (review {gate_task_id})")
    else:
        receipt_dir = os.path.join(
            os.path.dirname(os.path.abspath(db)), "conformance_receipts") if db else ""
        decision = _conformance_gate_allows_merge(
            queue, gate_task_id, project=_adapter_project(queue, project),
            pr_number=pr_number, title=task.split('\n')[0][:72], task_desc=task,
            issue=issue, repo=resolved_repo, receipt_dir=receipt_dir)
        if isinstance(decision, ConformancePersistenceFailure):
            click.echo(f"Warning: could not record conformance gate receipt: {decision.error} "
                       f"— not merging PR #{pr_number}.")
            return False
        if not decision:
            click.echo(f"  Conformance gate BLOCK — not merging PR #{pr_number}; "
                       f"task {gate_task_id} needs_human.")
            return False

    head, reviewer_agent, approved_review_id, reason = github.independent_review_for_head(
        queue, pr_number, resolved_repo, review_id)
    if not head:
        click.echo(f"Warning: cannot auto-merge PR #{pr_number} — {reason}")
        return False
    expected, refusal, head_only = None, {}, True
    if os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) != "1":
        destination = github.receipt_destination(resolved_repo, pr_number)
        head_only = github.receipt_destination_head_only(destination)
        if destination["reason"] and not head_only:
            queue.patch_context(gate_task_id, {"receipt_destination": destination})
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — {destination['reason']}")
            return False
        if head_only:
            # Proven outside-scope destination: pre-receipt path.
            queue.patch_context(gate_task_id, {"receipt_destination": destination})
            click.echo(f"  Receipt path not used for PR #{pr_number} — "
                       f"{destination['reason']}")
    if not head_only:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(db)),
                                   "state.json")) as stream:
                receipt_state = json.load(stream)
            receipt_base_branch = script_tester.pr_base_branch(pr_number, resolved_repo)
            if not receipt_base_branch:
                raise ValueError("base branch unavailable")
            receipt_base, current_head = script_tester.resolve_refs(
                os.getcwd(), base_branch=receipt_base_branch, pr_number=pr_number)
            if current_head != head:
                raise ValueError("head_changed")
            expected = script_tester.expected_receipt(
                os.getcwd(), receipt_base, head, receipt_state)
        except Exception as exc:
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — receipt_inputs_unavailable: {exc}")
            return False
    if not test_pass_for_head(queue, review_id, pr_number, head,
                              expected=expected, refusal=refusal,
                              head_only=head_only):
        reason = ("structured test PASS for reviewed head missing" if head_only
                  else refusal.get("reason") or "receipt_missing")
        if expected is not None:
            invalidation = github.defer_receipt_publication(resolved_repo, pr_number, expected)
            queue.patch_context(gate_task_id, {"receipt_status_invalidation": invalidation})
        gate_extra = {"merge_test_gate": {"error": reason,
                                          "pr_number": pr_number,
                                          "head_sha": head}}
        if is_review_rooted:
            queue.patch_context(gate_task_id, gate_extra)
        else:
            queue.mark_needs_human(gate_task_id, reason, gate_extra)
        click.echo(f"Warning: cannot auto-merge PR #{pr_number} — "
                   f"{reason}")
        return False
    if expected is not None:
        boundary = github.receipt_boundary(resolved_repo, pr_number, expected)
        if boundary["reason"]:
            github.defer_receipt_publication(resolved_repo, pr_number, expected)
            boundary_extra = {"merge_test_gate": {"error": boundary["reason"],
                                                  "pr_number": pr_number, **boundary}}
            if is_review_rooted:
                queue.patch_context(gate_task_id, boundary_extra)
            else:
                queue.mark_needs_human(gate_task_id, boundary["reason"], boundary_extra)
            click.echo(f"Warning: cannot publish or merge PR #{pr_number} — {boundary['reason']}")
            return False
    if not github.publish_independent_review_status(
            resolved_repo, head, approved_review_id, reviewer_agent,
            pr_number=pr_number, expected=expected, refusal=refusal):
        click.echo(f"Warning: cannot auto-merge PR #{pr_number} — "
                   f"{refusal.get('reason') or 'independent-review status failed'}")
        return False
    if _merge_held(pr_number, resolved_repo):  # #1082: re-read last
        return False
    if github.merge_pr(pr_number, repo=resolved_repo, delete_branch=True,
                       **({"expected": expected, "refusal": refusal}
                          if expected is not None else {})):
        click.echo(f"  Auto-merged PR #{pr_number}.")
        return True
    click.echo(f"Warning: auto-merge failed: {refusal.get('reason') or 'gh pr merge failed'}")
    return False


def _proj_dir(base: str, project: str) -> str:
    return os.path.join(base, project)


def _crew_log(proj_dir: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    line = f"[{ts}] {msg}\n"
    try:
        with open(os.path.join(proj_dir, "crew.log"), "a") as f:
            f.write(line)
    except OSError:
        pass


def _retry_locked_queue_read(read, task_id: str):
    """Retry transient SQLite writer contention while crew run polls."""
    for attempt in range(4):
        try:
            return read(task_id)
        except sqlite3.OperationalError as exc:
            if "database is locked" not in str(exc).lower():
                raise
            if attempt == 3:
                raise click.ClickException(
                    f"database remained locked while polling task {task_id!r}") from exc
            time.sleep(0.05 * (2 ** attempt))


def _server_had_cea(state: dict | None) -> bool:
    """Remember a CEA launch, including a still-running legacy server."""
    if not state:
        return False
    if state.get("cea_env_expected"):
        return True
    pid = state.get("server_pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return False
    return any(item.startswith(b"AGENT_CREW_CEA_") for item in environ.split(b"\0"))


def _load_server_cea_env(proj_dir: str, allow_no_cea: bool,
                         required: bool) -> dict[str, str]:
    """Resolve and validate CEA before setup changes state or panes."""
    cea_file = resolve_cea_file(Path(proj_dir))
    if cea_file.is_file():
        try:
            return parse_env_file(cea_file)
        except (OSError, ValueError) as exc:
            raise click.ClickException(f"invalid CEA env file {cea_file}: {exc}") from exc
    if required and not allow_no_cea:
        raise click.ClickException(
            f"CEA env file missing: {cea_file}. Use --allow-no-cea to start without CEA.")
    return {}


def _server_spawn_args(port: int, server_env: dict[str, str],
                       cea_env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Use the swap CEA source and broker client group for every CLI server start."""
    env = {key: value for key, value in server_env.items()
           if not key.startswith("AGENT_CREW_CEA_")}
    env.update(cea_env)
    command = [sys.executable, "-m", "uvicorn", "agent_crew.server:app",
               "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"]
    try:
        return client_command(env, command), env
    except (OSError, KeyError) as exc:
        raise click.ClickException("cannot enter CEA broker client group") from exc


def _server_listener_pid(port: int) -> int:
    """Find the uvicorn listener rather than an sg/sh launch wrapper."""
    result = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True)
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if f"127.0.0.1:{port} " in line:
                found = re.search(r"pid=(\d+)", line)
                if found:
                    return int(found.group(1))
    raise click.ClickException(f"cannot verify server listener PID on port {port}")


def _server_pid(proc: subprocess.Popen, command: list[str], port: int) -> int:
    return _server_listener_pid(port) if command and command[0] == "sg" else proc.pid


def _stop_server_launch(proc: subprocess.Popen, command: list[str]) -> None:
    if command and command[0] == "sg":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    else:
        proc.terminate()


def _tmux_snapshot(session: str) -> str:
    """Return a one-line summary of all panes in the session."""
    r = subprocess.run(
        ["tmux", "list-panes", "-s", "-t", session,
         "-F", "#{pane_id}:#{pane_current_path}"],
        capture_output=True, text=True,
    )
    return r.stdout.strip().replace("\n", " | ") if r.returncode == 0 else "(session gone)"


def _state_path(base: str, project: str) -> str:
    return os.path.join(base, project, "state.json")


def _tokenomics_policy_path(proj_dir: str, state: dict | None = None) -> str:
    """Durable project-local location for the external shadow contract."""
    configured = (state or {}).get("tokenomics_policy_path")
    return configured if isinstance(configured, str) and configured else os.path.join(proj_dir, "tokenomics-policy.json")


def _context_pack_enabled(state: dict | None = None) -> bool:
    """Resolve the durable Context Pack default; absent state remains off."""
    return bool((state or {}).get("context_pack_enabled", False))


def _context_pack_launch_value(state: dict | None = None) -> tuple[str, str]:
    """Return effective flag and source; an explicit launch env wins once."""
    override = os.environ.get("AGENT_CREW_CONTEXT_PACK")
    if override is not None:
        return override, "environment"
    return ("1" if _context_pack_enabled(state) else "0"), "project_state"


def _codex_context_cap_state(project: str, state: dict | None) -> dict:
    """Seed the proven cap only for agent_crew; retain explicit project values."""
    result = dict(state or {})
    if project == "agent_crew":
        result.setdefault("codex_context_max_mb", 8)
    return result


def _codex_context_cap_launch_value(state: dict | None = None) -> tuple[str, str]:
    """Environment overrides durable project state, then the 64 MB default."""
    override = os.environ.get("AGENT_CREW_CODEX_CONTEXT_MAX_MB")
    if override is not None:
        return override, "environment"
    value = (state or {}).get("codex_context_max_mb")
    if value is not None:
        return str(value), "project_state"
    return "64", "built_in_default"


def _parse_interval(text: str) -> float:
    """Parse a '30s' / '5m' / '1h' duration into seconds (#224)."""
    import re as _re

    m = _re.fullmatch(r"(\d+)\s*(s|m|h)?", (text or "").strip(), _re.IGNORECASE)
    if not m:
        raise click.ClickException(
            f"Invalid interval: {text!r}. Use e.g. '30s', '5m', '1h'."
        )
    unit = (m.group(2) or "s").lower()
    return float(int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[unit])


def _read_state(base: str, project: str) -> dict | None:
    path = _state_path(base, project)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        state = json.load(f)
    try:
        if "port" in state:
            setup_module.require_project_port(state["port"], project)
    except ValueError as exc:
        logger.warning("Ignoring corrupt state for project %r: %s", project, exc)
        return None
    return state


def _writable_queue(db: str, *, base: str = "", project: str = ""):
    """Open a project DB only when its live server uses this queue schema."""
    import urllib.error
    import urllib.request

    state_path = (_state_path(base, project) if base and project else
                  os.path.join(os.path.dirname(os.path.abspath(db)), "state.json"))
    try:
        with open(state_path) as stream:
            state = json.load(stream)
    except (OSError, ValueError):
        state = None
    if (isinstance(state, dict)
            and os.path.realpath(str(state.get("db") or "")) == os.path.realpath(db)
            and state.get("port")):
        try:
            port = setup_module.require_project_port(
                state["port"], str(state.get("project") or ""))
        except ValueError as exc:
            logger.warning("Ignoring corrupt project port in %s: %s", state_path, exc)
            port = None
        if port is not None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    health = json.loads(response.read().decode())
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                # Unavailable or unreadable health keeps the legacy local CLI path.
                logger.warning("Cannot read /health for %s: %s", state_path, exc)
                health = None
            if health is not None:
                from agent_crew.queue import QUEUE_SCHEMA_VERSION

                server_schema = health.get("schema_version") if isinstance(health, dict) else None
                if type(server_schema) is not int or server_schema != QUEUE_SCHEMA_VERSION:
                    raise click.ClickException(
                        f"Refusing writable tasks.db access: server schema "
                        f"{server_schema if type(server_schema) is int else 'unknown'} "
                        f"differs from CLI schema {QUEUE_SCHEMA_VERSION}. "
                        f"Use the server's HTTP API at http://127.0.0.1:{port} "
                        f"or run a matching CLI schema version."
                    )
    from agent_crew.queue import TaskQueue

    return TaskQueue(db)


def _write_state(base: str, project: str, state: dict) -> None:
    if "port" in state:
        setup_module.require_project_port(state["port"], project)
    os.makedirs(_proj_dir(base, project), exist_ok=True)
    with open(_state_path(base, project), "w") as f:
        json.dump(state, f, indent=2)


def _port_listening(port: int, timeout: float = 5.0) -> bool:
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.1)
    return False


def _verify_project_server(port: int, project: str) -> None:
    """Refuse to attach to a recycled or unavailable project port (#362)."""
    if not _port_listening(port, timeout=5.0):
        raise click.ClickException(
            f"Server at port {port} unreachable — check crew status or run crew recover")
    from agent_crew.project_identity import ProjectIdentityError, verify_server_identity
    try:
        verify_server_identity(f"http://127.0.0.1:{port}", project)
    except ProjectIdentityError as exc:
        raise click.ClickException(str(exc)) from exc





def _git_repo_identity(path: str) -> tuple[str, str] | None:
    """Return real top-level and common Git directory for a repository path."""
    if not os.path.isdir(path) or not setup_module.validate_git_repo(path):
        return None
    try:
        top = subprocess.run(["git", "-C", path, "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True).stdout.strip()
        common = subprocess.run(["git", "-C", path, "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return os.path.realpath(top), os.path.realpath(os.path.join(path, common))


def _matching_projects(base: str) -> list[str]:
    cwd_identity = _git_repo_identity(os.getcwd())
    root = os.path.expanduser(base)
    if cwd_identity is None or not os.path.isdir(root):
        return []
    cwd = os.path.realpath(os.getcwd())
    top = cwd_identity[0]
    # The nearest marker is authoritative, including when several crews share
    # a Git repository. Never silently fall back from a broken marker.
    directory = cwd
    while True:
        marker = os.path.join(directory, ".crew-project")
        if os.path.exists(marker):
            try:
                with open(marker) as stream:
                    lines = stream.read().splitlines()
            except OSError as exc:
                raise click.ClickException(f"Cannot read {marker}: {exc}") from exc
            if (len(lines) != 1 or not lines[0] or lines[0] != lines[0].strip()
                    or lines[0] in (".", "..") or os.sep in lines[0]):
                raise click.ClickException(f"Invalid .crew-project marker at {marker}: expected one project name.")
            project = lines[0]
            if not os.path.isfile(_state_path(root, project)):
                raise click.ClickException(f".crew-project marker at {marker} names {project!r}, which is not registered.")
            return [project]
        if directory == top:
            break
        directory = os.path.dirname(directory)
    # A bot instance inherits its parent's Git identity but is not necessarily
    # the parent's crew project. Require an explicit project in this subtree.
    if "instances" in os.path.relpath(cwd, top).split(os.sep):
        return []
    exact_matches = []
    common_matches = []
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    for entry in entries:
        state_path = _state_path(root, entry)
        if not os.path.isfile(state_path):
            continue
        try:
            with open(state_path) as stream:
                state = json.load(stream)
            if not isinstance(state, dict):
                continue
            repo_path = state.get("repo_path")
            paths = ([repo_path] if isinstance(repo_path, str) and repo_path else [])
            worktrees = state.get("worktrees")
            if isinstance(worktrees, dict):
                paths.extend(path for path in worktrees.values() if isinstance(path, str))
            identities = [identity for path in paths
                          if (identity := _git_repo_identity(path)) is not None]
            if any(identity[0] == cwd_identity[0] for identity in identities):
                exact_matches.append(entry)
            elif any(identity[1] == cwd_identity[1] for identity in identities):
                common_matches.append(entry)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Skipping invalid project state %s: %s", state_path, exc)
    return exact_matches if exact_matches else common_matches


def _auto_detect_project(base: str) -> str | None:
    """Resolve cwd to exactly one registered crew project, never by mtime."""
    matches = _matching_projects(base)
    if len(matches) > 1:
        raise click.ClickException(
            f"Current repository matches multiple projects: {', '.join(matches)}. "
            "Specify --project."
        )
    return matches[0] if matches else None


def _select_project(base: str, project: str, allow_cross_project: bool) -> str:
    matches = _matching_projects(base)
    if not project:
        if len(matches) != 1:
            reason = ("matches multiple projects: " + ", ".join(matches)) if matches else "matches no registered project"
            raise click.ClickException(f"Current repository {reason}; specify --project (or --db), or add a .crew-project marker.")
        return matches[0]
    if len(matches) == 1 and matches[0] != project:
        if not allow_cross_project:
            raise click.ClickException(
                f"Current repository belongs to {matches[0]!r}, not {project!r}; "
                "pass --allow-cross-project to proceed."
            )
        message = f"Cross-project operation: cwd project {matches[0]!r} -> {project!r}"
        click.echo(message, err=True)
        _crew_log(_proj_dir(os.path.expanduser(base), project), message)
    elif len(matches) > 1 and project not in matches:
        if not allow_cross_project:
            raise click.ClickException(
                f"Current repository matches multiple projects: {', '.join(matches)}; "
                "pass --allow-cross-project to target another project."
            )
        message = f"Cross-project operation: cwd projects {', '.join(matches)} -> {project!r}"
        click.echo(message, err=True)
        _crew_log(_proj_dir(os.path.expanduser(base), project), message)
    return project


def _status_all_projects(base: str) -> None:
    """Print a one-line summary for every known project in base (#170).

    For each project with a state.json the function queries the server (if
    alive) or the local DB (if the server is down) for task counts.
    """
    proj_root = os.path.expanduser(base)
    if not os.path.isdir(proj_root):
        click.echo(f"No projects found (base dir {proj_root!r} does not exist).")
        return

    projects = []
    for entry in sorted(os.listdir(proj_root)):
        state_path = os.path.join(proj_root, entry, "state.json")
        if os.path.isfile(state_path):
            try:
                with open(state_path) as f:
                    st = json.load(f)
                projects.append((entry, st))
            except Exception:
                pass

    if not projects:
        click.echo("No projects found.")
        return

    click.echo(f"{'PROJECT':<20} {'PORT':<6} {'PENDING':>7} {'IN_PROG':>7} {'DONE':>6} {'FAILED':>7}  STATUS")
    click.echo("-" * 70)
    for name, st in projects:
        port = st.get("port", 0)
        db_file = st.get("db", "")
        alive = False
        pending = in_prog = done = failed = 0
        # Try live server first
        try:
            if port and _port_listening(port, timeout=1.0):
                alive = True
                for api_status, disp in [("pending", "p"), ("in_progress", "ip"), ("completed", "c"), ("failed", "f")]:
                    tasks = _fetch_tasks_by_status(port, api_status, project=name)
                    if disp == "p":
                        pending = len(tasks)
                    elif disp == "ip":
                        in_prog = len(tasks)
                    elif disp == "c":
                        done = len(tasks)
                    else:
                        failed = len(tasks)
        except Exception:
            alive = False
        # Fall back to DB
        if not alive and db_file and os.path.exists(db_file):
            try:
                from agent_crew.queue import TaskQueue as _TQ
                rows = _TQ(db_file).list_all_with_status()
                pending = sum(1 for r in rows if r.get("status") == "pending")
                in_prog = sum(1 for r in rows if r.get("status") == "in_progress")
                done = sum(1 for r in rows if r.get("status") == "completed")
                failed = sum(1 for r in rows if r.get("status") == "failed")
            except Exception:
                pass
        server_status = "up" if alive else "down"
        click.echo(f"{name:<20} {port:<6} {pending:>7} {in_prog:>7} {done:>6} {failed:>7}  {server_status}")


def _resolve_tmux_window(proj_dir: str) -> tuple[str, str]:
    """Return (session_name, window_index) of the tmux window that should host agent panes.

    Strategy:
    0. AGENT_CREW_TMUX_SESSION, if set, wins outright (#207). Without this,
       every path below always resolves to whatever real tmux session
       happens to be ambient for the calling process — correct for a human
       running `crew setup` interactively, but it means e2e tests exercising
       `crew setup`/`recover` from inside a live operational session (e.g. a
       bot's own tmux pane) split panes and spawn a crew-log-viewer watch
       loop straight into that live session instead of a disposable one.
       Tests set this var to force isolation; production callers never set
       it, so real interactive behaviour is unchanged.
    1. Walk the process tree upward from the current PID to find a process whose
       PID matches a tmux pane_pid. This correctly resolves the session even when
       TMUX_PANE was inherited from a parent session (e.g. alfred spawning crew-work).
    2. Fall back to TMUX_PANE env var (legacy behaviour) if the PID walk fails.
    """
    # Step 0: explicit override (tests only — see docstring)
    _forced_session = os.environ.get("AGENT_CREW_TMUX_SESSION", "")
    if _forced_session:
        _crew_log(proj_dir, f"tmux session forced via AGENT_CREW_TMUX_SESSION: {_forced_session}:0")
        return _forced_session, "0"

    # Step 1: build pid→(session, window) map from tmux
    try:
        panes_result = subprocess.run(
            ["tmux", "list-panes", "-a", "-F", "#{pane_pid}\t#{session_name}\t#{window_index}"],
            capture_output=True, text=True,
        )
        if panes_result.returncode == 0:
            pane_map: dict[int, tuple[str, str]] = {}
            for line in panes_result.stdout.strip().splitlines():
                parts = line.split("\t")
                if len(parts) == 3:
                    try:
                        pane_map[int(parts[0])] = (parts[1], parts[2])
                    except ValueError:
                        pass

            # Walk process tree upward until we hit a pane PID
            pid = os.getpid()
            seen: set[int] = set()
            while pid and pid not in seen:
                seen.add(pid)
                if pid in pane_map:
                    session_name, window_index = pane_map[pid]
                    _crew_log(proj_dir, f"tmux PID walk resolved pid={pid} → {session_name}:{window_index}")
                    return session_name, window_index
                try:
                    with open(f"/proc/{pid}/status") as fh:
                        for line in fh:
                            if line.startswith("PPid:"):
                                pid = int(line.split()[1])
                                break
                        else:
                            break
                except OSError:
                    break
    except Exception as exc:
        _crew_log(proj_dir, f"tmux PID walk failed: {exc}")

    # Step 2: fall back to TMUX_PANE
    tmux_pane_env = os.environ.get("TMUX_PANE", "")
    if not tmux_pane_env:
        raise click.ClickException(
            "crew setup must run inside a tmux session. Start tmux first, then re-run."
        )
    current = subprocess.run(
        ["tmux", "display-message", "-p", "-t", tmux_pane_env, "#S:#I"],
        capture_output=True, text=True,
    )
    if current.returncode != 0 or not current.stdout.strip():
        raise click.ClickException(
            f"failed to read caller tmux session: {current.stderr.strip() or current.stdout.strip()}"
        )
    session_name, _, window_index = current.stdout.strip().partition(":")
    _crew_log(proj_dir, f"tmux TMUX_PANE fallback: {session_name}:{window_index or '0'}")
    return session_name, window_index or "0"


#: Every tmux probe is bounded (#231 review-0ca0219f). These run inside the
#: `crew run` wait loop, so a wedged tmux without a timeout could outlive the
#: `wait_timeout` the watchdog exists to enforce.
PANE_PROBE_TIMEOUT_S = 5.0


def _pane_alive(pane_id: str) -> bool:
    """Return True if the tmux pane still exists."""
    r = subprocess.run(
        ["tmux", "display-message", "-t", pane_id, "-p", "#{pane_id}"],
        capture_output=True, text=True,
    )
    return r.returncode == 0 and r.stdout.strip() == pane_id


def _pane_in_window(pane_id: str, session: str, window: str) -> bool:
    """A reused global pane id is not evidence that this crew owns the pane."""
    r = subprocess.run(
        ["tmux", "display-message", "-t", pane_id, "-p",
         "#{session_name}:#{window_index}"],
        capture_output=True, text=True,
    )
    return r.returncode == 0 and r.stdout.strip() == f"{session}:{window}"


def _pane_cwd(pane_id: str) -> str | None:
    """Get the current working directory of a tmux pane."""
    r = subprocess.run(
        ["tmux", "display-message", "-t", pane_id, "-p", "#{pane_current_path}"],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        return r.stdout.strip()
    return None


def _pane_current_command(pane_id: str) -> str:
    """Return the name of the foreground command in a tmux pane (empty
    string if the pane is gone). Used by the agent-liveness check (#195).

    ⛔Bounded and guarded: "gone" has to cover a missing or wedged tmux too,
      or `agent_liveness` cannot keep the unknown-on-failure promise it makes
      to the wait loop (review-0ca0219f).
    """
    try:
        r = subprocess.run(
            ["tmux", "display-message", "-t", pane_id, "-p",
             "#{pane_current_command}"],
            capture_output=True, text=True, timeout=PANE_PROBE_TIMEOUT_S,
        )
    except Exception:  # noqa: BLE001 — a probe must never break the caller
        return ""
    if r.returncode != 0:
        return ""
    return r.stdout.strip()


# Foreground commands we consider "healthy" for a given agent's pane.
# Legacy mode: agent CLI runs interactively (claude / codex / gemini / agy /
# node/python wrappers thereof). Dispatcher mode: pane just tails a log via
# `crew-log-viewer` (a python3 process). A bash/sh prompt means the prior
# process exited — the canonical crash signature from #195.
_HEALTHY_PANE_COMMANDS_LEGACY = {
    "claude": {"claude", "node"},
    "codex":  {"codex", "node"},
    "gemini": {"gemini", "agy", "node"},
    "agy-claude": {"agy", "node"},
}
_HEALTHY_PANE_COMMAND_DISPATCHER = {"python", "python3"}
_DEAD_PANE_COMMANDS = {"bash", "sh", "zsh", "fish", "dash"}


def _detect_dead_agent_panes(
    agents: list[str],
    pane_ids: list[str],
    dispatcher_mode: bool,
) -> list[tuple[str, str, str]]:
    """Find panes whose agent process has crashed (dropped to a shell).

    Returns a list of ``(agent, pane_id, current_command)`` tuples for every
    pane whose foreground command no longer matches the expected agent CLI
    (legacy mode) or log viewer (dispatcher mode). Empty list if everything
    looks healthy.

    Powers the agent-liveness check in `crew recover` (#195). Deliberately
    conservative: an unrecognized command (something we don't know about
    that's also not a shell) is NOT flagged as dead — we'd rather miss a
    crash than restart a healthy custom process.
    """
    dead: list[tuple[str, str, str]] = []
    for agent, pane_id in zip(agents, pane_ids):
        if not pane_id or not _pane_alive(pane_id):
            dead.append((agent, pane_id, "(missing)"))
            continue
        cmd = _pane_current_command(pane_id)
        if cmd in _DEAD_PANE_COMMANDS:
            dead.append((agent, pane_id, cmd))
            continue
        if dispatcher_mode:
            if cmd and cmd not in _HEALTHY_PANE_COMMAND_DISPATCHER:
                # Could still be healthy (custom viewer); only flag the
                # canonical shell-prompt case above.
                pass
        else:
            healthy = (_HEALTHY_PANE_COMMANDS_LEGACY.get(agent)
                       or _HEALTHY_PANE_COMMANDS_LEGACY.get(pane_provider(agent), set()))
            if cmd and healthy and cmd not in healthy:
                # Same conservative rule — only the explicit shell case
                # above counts as "dead". An unknown command may be a
                # legitimate wrapper.
                pass
    return dead


def _tmux_target_valid(target: str) -> bool:
    """Validate that a tmux target (session:window.pane) actually exists.

    Args:
        target: tmux target in format 'session:window.pane' or 'session:window'

    Returns:
        True if the target exists and is accessible, False otherwise
    """
    r = subprocess.run(
        ["tmux", "display-message", "-t", target, "-p", "#{session_name}"],
        capture_output=True, text=True,
    )
    return r.returncode == 0


def _validate_pane_map(session: str, pane_ids: list[str], worktrees: dict[str, str], agent_list: list[str]) -> dict[str, str]:
    """Validate that pane_ids exist and match expected worktrees.

    Returns a dict of validation results with keys:
    - 'valid': bool - all panes exist and match
    - 'mismatches': list[tuple(agent, pane_id, issue)] - panes with issues
    - 'suggestions': list[str] - remediation suggestions
    """
    mismatches = []

    for agent, pane_id, expected_wt in zip(agent_list, pane_ids, [worktrees.get(a, "") for a in agent_list]):
        if not _pane_alive(pane_id):
            mismatches.append((agent, pane_id, "pane does not exist"))
            continue

        # Check working directory matches expected worktree
        actual_cwd = _pane_cwd(pane_id)
        if actual_cwd and expected_wt:
            # Normalize paths for comparison
            actual_normalized = os.path.normpath(actual_cwd)
            expected_normalized = os.path.normpath(expected_wt)
            if not actual_normalized.startswith(expected_normalized):
                mismatches.append((agent, pane_id, f"cwd mismatch: {actual_cwd} != {expected_wt}"))

    suggestions = []
    if mismatches:
        suggestions.append("Option 1: Run `crew recover` to recreate dead panes")
        suggestions.append("Option 2: Manually fix state.json pane_ids and restart server")
        suggestions.append("Option 3: Run `crew teardown` and `crew setup` to reinitialize")

    return {
        "valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "suggestions": suggestions,
    }


def _verify_delivery(port: int, task_id: str, timeout: float = 15.0,
                     project: str = "") -> bool:
    """Poll task status until it transitions out of 'pending' (i.e. pane received it).
    Returns True if delivered, False if still pending after timeout."""
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tasks/{task_id}",
                headers={"X-Agent-Crew-Project": project} if project else {})
            with urllib.request.urlopen(req, timeout=2) as resp:
                task = json.loads(resp.read())
            if task.get("status") != "pending":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


_STATUS_ALIASES = (
    ("pending", "pending"),
    ("in_progress", "in_progress"),
    ("completed", "completed"),
    ("failed", "failed"),
    ("needs_human", "needs_human"),
    ("cancelled", "cancelled"),
    ("orphaned", "orphaned"),
)
# Reverse map: DB status → display label (used in DB fallback)
_DB_STATUS_TO_DISPLAY = {api: disp for disp, api in _STATUS_ALIASES}

def _fetch_tasks_by_status(port: int, status: str, project: str = "",
                           timeout: float = 2) -> list[dict]:
    import urllib.request

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tasks?status={status}",
        headers={"X-Agent-Crew-Project": project} if project else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


@click.group()
def crew():
    """agent_crew — multi-agent development crew CLI."""


@crew.group("intent")
@click.option("--project", required=True, help="Project whose server owns the intent")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.pass_context
def intent_group(ctx, project: str, base: str):
    """Admit, bind and inspect durable work intents through the project server."""
    state = _read_state(base, project)
    if not state or not state.get("port"):
        raise click.ClickException(f"running server for project {project!r} not found")
    ctx.obj = (project, int(state["port"]))


def _intent_http(project: str, port: int, path: str, body: dict | None = None):
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{port}/work-intents/{path}"
    request = urllib.request.Request(
        url, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "X-Agent-Crew-Project": project},
        method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise click.ClickException(f"work intent request failed ({exc.code}): "
                                   f"{exc.read().decode()}") from exc
    except urllib.error.URLError as exc:
        raise click.ClickException(f"work intent server unavailable: {exc}") from exc


@intent_group.command("admit")
@click.argument("body_json")
@click.pass_obj
def intent_admit(connection, body_json: str):
    """Admit a JSON work intent, optionally with its first task."""
    try:
        body = json.loads(body_json)
    except ValueError as exc:
        raise click.ClickException(f"invalid JSON: {exc}") from exc
    click.echo(json.dumps(_intent_http(*connection, "admit", body), sort_keys=True))


@intent_group.command("bind")
@click.argument("external_operation_id")
@click.argument("task_id")
@click.pass_obj
def intent_bind(connection, external_operation_id: str, task_id: str):
    """Bind an existing Crew task to a work intent."""
    from urllib.parse import quote
    path = quote(external_operation_id, safe="") + "/bind"
    click.echo(json.dumps(_intent_http(*connection, path, {"task_id": task_id}), sort_keys=True))


def _intent_decision(connection, external_operation_id: str, action: str, body_json: str):
    from urllib.parse import quote
    try:
        body = json.loads(body_json)
    except ValueError as exc:
        raise click.ClickException(f"invalid JSON: {exc}") from exc
    path = quote(external_operation_id, safe="") + "/" + action
    click.echo(json.dumps(_intent_http(*connection, path, body), sort_keys=True))


@intent_group.command("block")
@click.argument("external_operation_id")
@click.argument("blocker_json")
@click.pass_obj
def intent_block(connection, external_operation_id: str, blocker_json: str):
    """Record blocker_type, reason, unblock_action, owner and next_check_at."""
    _intent_decision(connection, external_operation_id, "block", blocker_json)


@intent_group.command("supersede")
@click.argument("external_operation_id")
@click.argument("decision_json")
@click.pass_obj
def intent_supersede(connection, external_operation_id: str, decision_json: str):
    """Supersede an intent with reason and authority JSON."""
    _intent_decision(connection, external_operation_id, "supersede", decision_json)


@intent_group.command("reject")
@click.argument("external_operation_id")
@click.argument("decision_json")
@click.pass_obj
def intent_reject(connection, external_operation_id: str, decision_json: str):
    """Reject an intent with reason and authority JSON."""
    _intent_decision(connection, external_operation_id, "reject", decision_json)


@intent_group.command("get")
@click.argument("external_operation_id")
@click.pass_obj
def intent_get(connection, external_operation_id: str):
    """Read one durable work intent."""
    from urllib.parse import quote
    click.echo(json.dumps(_intent_http(*connection, quote(external_operation_id, safe="")),
                          sort_keys=True))


@intent_group.command("list")
@click.option("--state", default="")
@click.pass_obj
def intent_list(connection, state: str):
    """List work intents, optionally filtered by state."""
    from urllib.parse import quote
    path = "?state=" + quote(state) if state else ""
    # The collection route has no trailing operation id.
    click.echo(json.dumps(_intent_http(*connection, "" + path), sort_keys=True))


@crew.group()
def roles():
    """Inspect or explicitly configure a project's role-to-provider mapping."""


@roles.command("set")
@click.argument("project")
@click.argument("assignments", nargs=-1)
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
def roles_set(project: str, assignments: tuple[str, ...], base: str):
    """Persist complete ROLE=AGENT assignments for PROJECT."""
    state = _read_state(base, project)
    if state is None:
        raise click.ClickException(f"project {project!r} not found. Run setup first.")
    mapping: dict[str, str] = {}
    for assignment in assignments:
        role, separator, agent = assignment.partition("=")
        if not separator or not role.strip() or not agent.strip() or role.strip() in mapping:
            raise click.ClickException(
                "use exactly: implementer=AGENT reviewer=AGENT tester=AGENT"
            )
        mapping[role.strip()] = agent.strip()
    try:
        mapping = validate_explicit_role_agents(mapping)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if state.get("role_agents") != mapping:
        state["role_agents"] = mapping
        _write_state(base, project, state)
    click.echo(f"Updated explicit role mapping for {project}:")
    for role, agent in mapping.items():
        click.echo(f"  {role}: {agent}")
    click.echo(f"Restart the server (crew recover {project}) for this to take effect.")


@roles.command("show")
@click.argument("project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
def roles_show(project: str, base: str):
    """Show PROJECT's effective role mapping and its configuration source."""
    state = _read_state(base, project)
    if state is None:
        raise click.ClickException(f"project {project!r} not found. Run setup first.")
    mapping, source = effective_role_mapping(state, project=project)
    click.echo(f"Project: {project}")
    click.echo(f"Source: {source}")
    for role in ROLE_ORDER:
        click.echo(f"{role}: {mapping[role]}")


@crew.command()
@click.argument("project")
@click.option("--agents", default=_DEFAULT_AGENTS,
              help="Comma-separated agent names. e.g. --agents codex  (single-agent mode)")
@click.option("--base", default=_DEFAULT_BASE, show_default=True, help="Base directory for state/worktrees")
@click.option("--allow-no-cea", is_flag=True, help="Explicitly start without a CEA env file")
def setup(project: str, agents: str, base: str, allow_no_cea: bool):
    """Configure environment for PROJECT.

    Examples:

      crew setup myproj                        # default: codex,claude; script tester

      crew setup myproj --agents codex         # single-agent task

      crew setup myproj --agents claude,codex  # two agents
    """
    cwd = os.getcwd()
    if not setup_module.validate_git_repo(cwd):
        raise click.ClickException("not a git repository")

    existing_state = _read_state(base, project)
    if existing_state is not None:
        try:
            setup_module.require_exclusive_port(existing_state["port"], project, base)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    existing_pane_ids = []
    if existing_state is not None:
        existing_pane_ids = existing_state.get("pane_ids", [])
        alive_panes = [p for p in existing_pane_ids if _pane_alive(p)]
        server_alive = _port_listening(existing_state.get("port", 0), timeout=1.0)
        if alive_panes and server_alive:
            click.echo(
                f"Project {project!r} is already set up with {len(alive_panes)} live pane(s) "
                f"and server on port {existing_state['port']}. Reusing."
            )
            return
        if server_alive:
            # Server alive but panes dead (session was restarted). Check if we're in
            # the original coordinator session — if so, safely recreate panes here.
            # If we're in a different session (e.g. ScheduleWakeup fired in 'trader'),
            # block immediately to prevent panes in the wrong session.
            _forced_session = os.environ.get("AGENT_CREW_TMUX_SESSION", "")
            if _forced_session:
                current_session = _forced_session
            else:
                current_session_r = subprocess.run(
                    ["tmux", "display-message", "-p", "#S"],
                    capture_output=True, text=True,
                )
                current_session = current_session_r.stdout.strip()
            expected_session = existing_state.get("session", "")
            if current_session != expected_session:
                click.echo(
                    f"Project {project!r} server alive on port {existing_state['port']}. "
                    f"Panes belong to session '{expected_session}', but current session is "
                    f"'{current_session}'. Run setup from '{expected_session}' to recreate panes."
                )
                return
            # Same session: panes are dead because session was recreated. Recreate panes only —
            # reuse the existing server and port (no teardown needed).
            click.echo(
                f"Project {project!r} server alive on port {existing_state['port']}. "
                "Recreating panes in the same session..."
            )
            _reuse_server = True
        else:
            click.echo(f"Project {project!r} has stale state (server down). Re-initializing...")

    _reuse_server = locals().get("_reuse_server", False)

    # Validate CEA before creating worktrees, panes, or state. A project that
    # previously ran with CEA may only omit the file by explicit operator flag.
    proj_dir = _proj_dir(base, project)
    cea_env = _load_server_cea_env(
        proj_dir, allow_no_cea, _server_had_cea(existing_state))
    # Kill old (dead) panes only after the launch preflight succeeds.
    for pane_id in existing_pane_ids:
        subprocess.run(
            ["tmux", "kill-pane", "-t", pane_id],
            capture_output=True, text=True,
        )

    # proj_dir needed early for logging in _resolve_tmux_window
    os.makedirs(proj_dir, exist_ok=True)

    # Warn if other project panes exist in the SAME SESSION (skip on pane-recreation path)
    if not _reuse_server:
        try:
            cur_sess, _ = _resolve_tmux_window(proj_dir)
        except click.ClickException:
            cur_sess = ""
        other_states = []
        for entry in os.listdir(base) if os.path.isdir(base) else []:
            if entry == project:
                continue
            st = _read_state(base, entry)
            if st and st.get("session") == cur_sess and any(_pane_alive(p) for p in st.get("pane_ids", [])):
                other_states.append(entry)
        if other_states:
            click.echo(
                f"Warning: live panes from other project(s) in this session: {other_states}. "
                "These will share the same tmux window."
            )
            if not click.confirm("Continue?", default=False):
                raise click.ClickException("Aborted.")

    agent_list = [a.strip() for a in agents.split(",") if a.strip()]
    # role_based mode is triggered by duplicate agent names (e.g.
    # ``--agents claude,claude,gemini``). Positions map 1:1 to roles
    # (implementer/reviewer/tester), so the same agent can hold multiple roles
    # with distinct worktrees instead of colliding on a single per-agent dir.
    _role_based = len(set(agent_list)) != len(agent_list) and len(agent_list) >= 2
    _crew_log(proj_dir, f"setup START agents={agent_list} role_based={_role_based} reuse_server={_reuse_server}")

    # Worktrees
    worktrees = setup_module.create_worktrees(
        project, base, agent_list, role_based=_role_based
    )
    _crew_log(proj_dir, f"worktrees created: {list(worktrees.values())}")

    # Build authoritative role list. In role_based mode positions map to
    # roles; in legacy mode roles come from the default agent→role table.
    _ROLES = ("implementer", "reviewer", "tester")
    roles_meta: list[dict] = []
    if _role_based:
        for i, _a in enumerate(agent_list):
            if i >= len(_ROLES):
                break
            _r = _ROLES[i]
            roles_meta.append({"role": _r, "agent": _a, "worktree": worktrees[_r]})
    else:
        for _a in agent_list:
            _r = resolve_agent_role(_a)
            if _a in worktrees:
                roles_meta.append({"role": _r, "agent": _a, "worktree": worktrees[_a]})

    # Port + port file — reuse existing when server is already running
    port_file = os.path.join(proj_dir, "port")
    if _reuse_server and existing_state is not None:
        port = existing_state["port"]
        server_pid = existing_state["server_pid"]
    else:
        port = setup_module.find_free_port(base=base, project=project)
        setup_module.write_port_file(port_file, port, project=project)

    # Instruction files (into each worktree)
    setup_module.write_instruction_files(worktrees, project, port_file, roles=roles_meta)

    # MCP config (Issue #106) — register agent_crew MCP server in each
    # worktree so agents pull tasks via MCP instead of receiving via tmux.
    db_file = os.path.join(proj_dir, "tasks.db")
    setup_module.write_mcp_configs(worktrees, db_file, roles=roles_meta)

    # sessions.json
    sessions_file = os.path.join(proj_dir, "sessions.json")
    agent_dicts = [{"name": a, "pane": i} for i, a in enumerate(agent_list)]
    setup_module.write_sessions_json(
        sessions_file, agent_dicts, worktrees=worktrees, roles=roles_meta
    )

    _dispatcher_mode = True

    # Dispatcher owns delivery; panes display logs only.
    # Dispatcher mode: create panes for log visibility but run tail -f instead
    # of interactive CLIs. Agents spawn as headless subprocesses per task.
    session_name, window_index = _resolve_tmux_window(proj_dir)
    window_target = f"{session_name}:{window_index}"
    _crew_log(proj_dir, f"dispatcher mode: creating log-viewer panes in {window_target}")

    pane_ids = []
    for agent, wt_path in worktrees.items():
        result = subprocess.run(
            ["tmux", "split-window", "-h", "-c", wt_path, "-t", window_target,
             "-P", "-F", "#{pane_id}"],
            capture_output=True, text=True,
        )
        pane_id = result.stdout.strip()
        rc = result.returncode
        _crew_log(proj_dir, f"split-window agent={agent} rc={rc} pane_id={pane_id!r}")
        if pane_id:
            pane_ids.append(pane_id)

    subprocess.run(
        ["tmux", "select-layout", "-t", window_target, "main-vertical"],
        capture_output=True, text=True,
    )

    pane_map = {}
    if _role_based:
        for i, (a, pid) in enumerate(zip(agent_list, pane_ids)):
            role = _ROLES[i] if i < len(_ROLES) else "implementer"
            pane_map[role] = pid
            pane_map[a] = pid
    else:
        for a, pid in zip(agent_list, pane_ids):
            role = resolve_agent_role(a)
            pane_map[role] = pid
            pane_map[a] = pid
    if len(agent_list) == 1:
        sole_pid = pane_ids[0] if pane_ids else ""
        for role in ("implementer", "reviewer", "tester"):
            pane_map.setdefault(role, sole_pid)

    pane_map_file = os.path.join(proj_dir, "pane_map.json")
    # In dispatcher mode the server spawns subprocesses — pane_map must be
    # empty so the push path is never used. Pane IDs are kept in state.json
    # only for `crew status` display.
    server_pane_map = {}
    with open(pane_map_file, "w") as f:
        json.dump(server_pane_map, f)
    _crew_log(proj_dir, f"pane_map written: {server_pane_map}")

    # Write state.json BEFORE starting the server so the server reads correct
    # worktrees from state.json on startup. server_pid is backfilled below.
    db_file = os.path.join(proj_dir, "tasks.db")
    policy_path = _tokenomics_policy_path(proj_dir, existing_state)
    context_pack_enabled = _context_pack_enabled(existing_state)
    if "AGENT_CREW_CONTEXT_PACK" in os.environ:
        context_pack_enabled = os.environ["AGENT_CREW_CONTEXT_PACK"].strip().lower() in (
            "1", "true", "yes", "on",
        )
    state_to_write = {
        "project": project,
        "repo_path": _git_repo_identity(cwd)[0],
        "port": port,
        "port_file": port_file,
        "session": session_name,
        "window": window_index,
        "pane_ids": pane_ids,
        "pane_map": pane_map,
        "agents": agent_list,
        "worktrees": worktrees,
        "roles": roles_meta,
        "role_based": _role_based,
        "db": db_file,
        "server_pid": 0,
        "sessions_file": sessions_file,
        "dispatcher_mode": _dispatcher_mode,
        "tokenomics_policy_path": policy_path,
        "context_pack_enabled": context_pack_enabled,
        "cea_env_expected": bool(cea_env) or _server_had_cea(existing_state),
    }
    if existing_state and "codex_session_mode" in existing_state:
        state_to_write["codex_session_mode"] = existing_state["codex_session_mode"]
    state_to_write.update({key: value for key, value in
                           _codex_context_cap_state(project, existing_state).items()
                           if key == "codex_context_max_mb"})
    # #337's explicit mapping records the default for new projects. Existing
    # state keeps its current role configuration during setup/recovery.
    if existing_state is None:
        new_role_agents = {
            entry["role"]: entry["agent"] for entry in roles_meta
        }
        if len(agent_list) == 1:
            new_role_agents = {role: agent_list[0] for role in _ROLES}
        new_role_agents["tester"] = "script"
        if set(new_role_agents) == set(_ROLES):
            state_to_write["role_agents"] = new_role_agents
    elif "role_agents" in existing_state:
        state_to_write["role_agents"] = existing_state["role_agents"]
    _write_state(base, project, state_to_write)

    # Start server — skip if reusing existing server (pane-only recreation path).
    if not _reuse_server:
        state_file = _state_path(base, project)
        pythonpath = os.pathsep.join(p for p in sys.path if p)
        context_pack_value, context_pack_source = _context_pack_launch_value(
            {"context_pack_enabled": context_pack_enabled})
        codex_cap_value, _ = _codex_context_cap_launch_value(state_to_write)
        server_env = {
            **os.environ,
            "AGENT_CREW_DB": db_file,
            "AGENT_CREW_PROJECT": project,
            "AGENT_CREW_PANE_MAP": pane_map_file,
            "AGENT_CREW_STATE": state_file,
            "AGENT_CREW_PORT": str(port),
            "PYTHONPATH": pythonpath,
            "AGENT_CREW_TOKENOMICS_POLICY_PATH": policy_path,
            "AGENT_CREW_CONTEXT_PACK": context_pack_value,
            "AGENT_CREW_CODEX_CONTEXT_MAX_MB": codex_cap_value,
            "AGENT_CREW_DISPATCHER": "1",
        }
        server_command, server_env = _server_spawn_args(port, server_env, cea_env)
        _crew_log(proj_dir, f"context pack effective={context_pack_value!r} source={context_pack_source}")
        log_file = open(os.path.join(proj_dir, "server.log"), "w")
        server_proc = subprocess.Popen(
            server_command,
            env=server_env,
            stdout=log_file,
            stderr=log_file,
            start_new_session=server_command[0] == "sg",
        )
        if server_command[0] != "sg":
            # A direct launch can persist its real PID immediately (#210).
            _pid_state = _read_state(base, project) or {}
            _pid_state["server_pid"] = server_proc.pid
            _write_state(base, project, _pid_state)

        # Wait until server is ready (up to 15 s) before returning
        if not _port_listening(port, timeout=15.0):
            _stop_server_launch(server_proc, server_command)
            log_file.close()
            _crew_log(proj_dir, f"server failed to start on port {port}")
            raise click.ClickException(
                f"server failed to start on port {port}. "
                f"Check {os.path.join(proj_dir, 'server.log')}"
            )
        try:
            server_pid = _server_pid(server_proc, server_command, port)
        except click.ClickException:
            _stop_server_launch(server_proc, server_command)
            log_file.close()
            raise
        if server_command[0] == "sg":
            _pid_state = _read_state(base, project) or {}
            _pid_state["server_pid"] = server_pid
            _write_state(base, project, _pid_state)
        _crew_log(proj_dir, f"server started pid={server_pid} port={port}")
    else:
        # Pane-recreation path: kill old server and restart on the same port so it
        # picks up the new pane_map.json. The DB is preserved — no tasks are lost.
        state_file = _state_path(base, project)
        pythonpath = os.pathsep.join(p for p in sys.path if p)
        context_pack_value, context_pack_source = _context_pack_launch_value(
            {"context_pack_enabled": context_pack_enabled})
        codex_cap_value, _ = _codex_context_cap_launch_value(state_to_write)
        server_env = {
            **os.environ,
            "AGENT_CREW_DB": db_file,
            "AGENT_CREW_PROJECT": project,
            "AGENT_CREW_PANE_MAP": pane_map_file,
            "AGENT_CREW_STATE": state_file,
            "AGENT_CREW_PORT": str(port),
            "PYTHONPATH": pythonpath,
            "AGENT_CREW_TOKENOMICS_POLICY_PATH": policy_path,
            "AGENT_CREW_CONTEXT_PACK": context_pack_value,
            "AGENT_CREW_CODEX_CONTEXT_MAX_MB": codex_cap_value,
            "AGENT_CREW_DISPATCHER": "1",
        }
        server_command, server_env = _server_spawn_args(port, server_env, cea_env)
        old_pid = existing_state.get("server_pid") if existing_state else None
        if old_pid:
            try:
                os.kill(old_pid, signal.SIGTERM)
                _crew_log(proj_dir, f"old server SIGTERM pid={old_pid}")
                time.sleep(1)
            except (ProcessLookupError, OSError):
                pass
        _crew_log(proj_dir, f"context pack effective={context_pack_value!r} source={context_pack_source}")
        log_file = open(os.path.join(proj_dir, "server.log"), "a")
        server_proc = subprocess.Popen(
            server_command,
            env=server_env,
            stdout=log_file,
            stderr=log_file,
            start_new_session=server_command[0] == "sg",
        )
        if server_command[0] != "sg":
            _pid_state = _read_state(base, project) or {}
            _pid_state["server_pid"] = server_proc.pid
            _write_state(base, project, _pid_state)

        if not _port_listening(port, timeout=15.0):
            _stop_server_launch(server_proc, server_command)
            log_file.close()
            raise click.ClickException(
                f"server failed to restart on port {port}. "
                f"Check {os.path.join(proj_dir, 'server.log')}"
            )
        try:
            server_pid = _server_pid(server_proc, server_command, port)
        except click.ClickException:
            _stop_server_launch(server_proc, server_command)
            log_file.close()
            raise
        if server_command[0] == "sg":
            _pid_state = _read_state(base, project) or {}
            _pid_state["server_pid"] = server_pid
            _write_state(base, project, _pid_state)
        _crew_log(proj_dir, f"server restarted pid={server_pid} port={port}")

    # Pre-accept Claude's workspace-trust dialog for the claude worktree path
    # so --dangerously-skip-permissions doesn't get blocked on an interactive
    # "Trust this folder?" prompt at first launch.
    setup_module.pretrust_claude_worktree(worktrees)

    if pane_ids:
        setup_module.start_log_viewers_in_panes(
            agent_list, pane_ids, proj_dir, role_based=_role_based
        )
        _crew_log(proj_dir, f"log viewers started pane_ids={pane_ids}")
    click.echo("Dispatcher mode: panes show tail -f logs. Agents spawn per task.")

    # Direct launch PIDs are persisted immediately; sg launch PIDs are the
    # verified listeners, persisted once the port is ready.

    click.echo(f"Setup complete: {project} on port {port}")
    click.echo("Tip: use --agents <name> to spawn only specific agents (e.g. --agents claude)")


def _known_projects(base: str) -> list:
    """Every project under `base` that has a state.json with a port."""
    root = os.path.expanduser(base)
    out = []
    if not os.path.isdir(root):
        return out
    for entry in sorted(os.listdir(root)):
        st = _read_state(base, entry)
        if st and st.get("port"):
            out.append((entry, int(st["port"])))
    return out


def _fetch_provenance(port: int, expect: str, timeout: float = 5.0) -> dict:
    """GET /provenance from a live server.

    Returns the snapshot, or a marker dict describing why there isn't one.

    ⛔A 404 is NOT "unreachable". A server that answers but has no
      `/provenance` is running a build from before #248 — which is a definite,
      reportable staleness verdict, and the single most likely thing this tool
      meets on its first run. Folding that into "unreachable" would understate
      exactly the condition it was built to surface.
    """
    import urllib.error
    import urllib.parse
    import urllib.request

    url = f"http://127.0.0.1:{port}/provenance"
    if expect:
        url += f"?expect={urllib.parse.quote(expect)}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"_unavailable": "pre-provenance",
                    "_reason": "server is up but has no /provenance — it predates #248"}
        return {"_unavailable": "http_error", "_reason": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"_unavailable": "unreachable",
                "_reason": f"unreachable on port {port}: {str(e)[:70]}"}


@crew.command()
@click.argument("project", default="", required=False)
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--expect", default="", help="Ref/SHA the live build must contain, e.g. a merge commit or 'origin/main'")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@click.option("--allow-unreachable", is_flag=True,
              help="Do not fail the gate for servers that are down (they are still listed)")
def provenance(project: str, base: str, expect: str, as_json: bool, allow_unreachable: bool):
    """Report the build each live dispatcher is actually running (#248).

    \b
      crew provenance                      # every project
      crew provenance --expect 98d869d     # ...and grade it against a ref
      crew provenance alpha_engine --json

    Exits non-zero when any target cannot be confirmed current — STALE, UNKNOWN
    or unreachable alike — so it works as a hard gate in front of a production
    measurement or a deploy check.

    \b
    ⛔A server that cannot be ASKED fails the gate. "I could not reach it" is
      not evidence that it is running the right build; treating it as a pass
      would let a validation claim a build boundary for a target that might be
      on any build, or absent. This mirrors `provenance.compare`, where
      `unknown` is never folded into `current`. Use --allow-unreachable when a
      down project is expected (e.g. listing a host where old projects linger);
      it is deliberately explicit rather than the default.

    #247 lost a week of tester economics to a build gap that was invisible
    without SSHing to the host and reading `git HEAD`. This asks the running
    process instead — and the answer describes the code it LOADED, so a later
    `git pull` cannot make a stale server look current.

    \b
    ⛔Read-only. It never pulls, restarts or repairs anything; deploying stays
      an operator action with its own safe boundary.
    """
    targets = ([(project, (_read_state(base, project) or {}).get("port"))]
               if project else _known_projects(base))
    if project and not targets[0][1]:
        raise click.ClickException(f"project {project!r} has no state.json/port — run setup first.")

    rows, failures = [], []
    for name, port in targets:
        snap = _fetch_provenance(int(port), expect)
        if snap.get("_unavailable"):
            kind = snap["_unavailable"]
            # Both are gate failures, for different reasons, and the output
            # keeps them apart: "up but too old to answer" is a staleness
            # VERDICT, while "down" is the absence of one. Neither is evidence
            # that the target is running the expected build (review of PR #249).
            if kind != "unreachable" or not allow_unreachable:
                failures.append(f"{name}: {snap.get('_reason', kind)}")
            rows.append({"project": name, "port": port, "reachable": False,
                         "status": kind, "reason": snap.get("_reason", "")})
            continue
        cmp = snap.get("expected") or {}
        status = cmp.get("status", "" if not expect else "unknown")
        drifted = bool(snap.get("source_changed_since_start")
                       or snap.get("checkout_moved_since_start"))
        if expect and status != "current":
            failures.append(f"{name}: {cmp.get('reason') or status}")
        elif drifted:
            failures.append(f"{name}: the checkout moved or the loaded source "
                            f"changed since this process started")
        rows.append({
            "project": name, "port": port, "reachable": True,
            "commit": snap.get("commit", ""), "commit_short": snap.get("commit_short", ""),
            "ref": snap.get("ref", ""), "dirty": snap.get("dirty"),
            "code_fingerprint": snap.get("code_fingerprint", ""),
            "source_root": snap.get("source_root", ""),
            "started_at": snap.get("started_at"), "uptime_s": snap.get("uptime_s"),
            "pid": snap.get("pid"),
            "checkout_commit": snap.get("checkout_commit", ""),
            "checkout_moved_since_start": snap.get("checkout_moved_since_start"),
            "source_changed_since_start": snap.get("source_changed_since_start"),
            "status": status, "reason": cmp.get("reason", ""),
        })

    if as_json:
        click.echo(json.dumps(rows, indent=2))
    else:
        click.echo(f"{'project':16} {'port':>5} {'commit':10} {'ref':14} {'up(s)':>9}  state")
        for r in rows:
            if not r["reachable"]:
                label = ("STALE (pre-#248 build: no /provenance)"
                         if r["status"] == "pre-provenance" else r["status"].upper())
                click.echo(f"{r['project']:16} {str(r['port']):>5} {'-':10} {'-':14} {'-':>9}  {label}")
                continue
            flags = []
            if r["dirty"]:
                flags.append("dirty")
            if r["checkout_moved_since_start"]:
                flags.append("CHECKOUT-MOVED")
            if r["source_changed_since_start"]:
                flags.append("SOURCE-CHANGED")
            if r["status"]:
                flags.append(r["status"].upper())
            click.echo(f"{r['project']:16} {str(r['port']):>5} {r['commit_short']:10} "
                       f"{(r['ref'] or '?'):14} {str(r['uptime_s']):>9}  {' '.join(flags) or 'ok'}")
            if r["status"] and r["status"] != "current" and r["reason"]:
                click.echo(f"{'':16} ↳ {r['reason']}")
            if r["source_changed_since_start"]:
                click.echo(f"{'':16} ↳ the .py files this process loaded are no longer the "
                           f"files on disk — restart it to adopt the checkout")
    if failures:
        if not as_json:
            click.echo("")
            click.echo(f"NOT CONFIRMED CURRENT ({len(failures)}):")
            for f in failures:
                click.echo(f"  - {f}")
        raise SystemExit(1)


@crew.command()
@click.argument("project", default="", required=False)
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--preview", default=200, type=int, show_default=True,
              help="Chars of result summary to preview for completed tasks (0 to disable)")
def status(project: str, base: str, preview: int):
    """Show status of PROJECT. Omit PROJECT to list all known projects (#170)."""
    # #170: no project → enumerate all projects under base
    if not project:
        _status_all_projects(base)
        return

    state = _read_state(base, project)
    if state is None:
        raise click.ClickException(f"project {project!r} not found. Run setup first.")

    session_name = state["session"]
    port = state["port"]
    agent_list = state["agents"]
    db_file = state.get("db", "")
    click.echo(f"Project: {project}")
    click.echo(f"Port: {port}")
    try:
        from agent_crew import pause as _pausemod
        _pstate = _pausemod.pause_state(os.path.join(base, project))
        if _pstate["paused"]:
            click.echo(f"⏸  PAUSED (#311): {_pausemod.blocked_reason(os.path.join(base, project))}")
        else:
            click.echo("Pause: none (running)")
    except Exception:
        pass

    # Result cache for completed-task preview. Loaded from DB directly — the
    # list_tasks API only returns TaskRequest shape (no summary/verdict).
    result_cache: dict = {}
    _queue_for_preview = None
    if db_file and os.path.exists(db_file):
        try:
            from agent_crew.queue import TaskQueue
            _queue_for_preview = TaskQueue(db_file, read_only=True)
        except Exception:
            _queue_for_preview = None

    def _load_result(task_id: str):
        if _queue_for_preview is None:
            return None
        if task_id in result_cache:
            return result_cache[task_id]
        try:
            r = _queue_for_preview.get_result(task_id)
        except Exception:
            r = None
        result_cache[task_id] = r
        return r

    task_groups = None
    try:
        task_groups = {
            display_status: _fetch_tasks_by_status(port, api_status, project=project)
            for display_status, api_status in _STATUS_ALIASES
        }
    except Exception:
        click.echo("\nTASKS: (server unreachable — showing DB state, may be stale)")
        if db_file and os.path.exists(db_file):
            try:
                from agent_crew.queue import TaskQueue as _TQ
                _tq_all = _TQ(db_file, read_only=True)
                _all_tasks = _tq_all.list_all_with_status()
                task_groups = {}
                for _t in _all_tasks:
                    _st = _t.get("status", "unknown")
                    _disp = _DB_STATUS_TO_DISPLAY.get(_st, _st)
                    task_groups.setdefault(_disp, []).append(_t)
            except Exception:
                task_groups = None

    if task_groups is not None:
        pending_count = len(task_groups.get("pending", []))
        in_progress_count = len(task_groups.get("in_progress", []))
        completed_count = len(task_groups.get("completed", []))
        failed_count = len(task_groups.get("failed", []))
        total = sum(len(tasks) for tasks in task_groups.values())
        click.echo(f"\nTasks: {total} total  |  "
                   f"Queue: {pending_count}  |  "
                   f"In Progress: {in_progress_count}  |  "
                   f"Completed: {completed_count}"
                   + (f"  |  Failed: {failed_count}" if failed_count else ""))
        for display_status, tasks in task_groups.items():
            if not tasks:
                continue
            click.echo(f"\n{display_status.upper()} ({len(tasks)}):")
            _now = time.time()
            for t in tasks:
                def _get(key, default=None):
                    if isinstance(t, dict):
                        return t.get(key, default)
                    return getattr(t, key, default)
                tid = _get("task_id") or "?"
                ttype = _get("task_type") or "?"
                prio = _get("priority")
                desc = str(_get("description") or "")[:50]
                ctx = _get("context") or {}
                branch = _get("branch") or ""
                created_at = _get("created_at")
                agent_tag = ""
                if isinstance(ctx, dict):
                    agent_tag = f" @{ctx['agent_override']}" if ctx.get("agent_override") else (f" @{ctx['agent']}" if ctx.get("agent") else "")
                age_tag = ""
                if created_at:
                    age_s = int(_now - float(created_at))
                    if age_s >= 3600:
                        age_tag = f" [{age_s // 3600}h{(age_s % 3600) // 60}m]"
                    elif age_s >= 60:
                        age_tag = f" [{age_s // 60}m{age_s % 60}s]"
                    else:
                        age_tag = f" [{age_s}s]"
                branch_tag = f" ({branch})" if branch else ""
                click.echo(f"  [{tid}] p{prio} {ttype}{agent_tag}{age_tag}{branch_tag} — {desc}")
                # Preview result summary/verdict for completed tasks so you can
                # peek at discuss outputs without re-running the whole panel.
                if display_status == "completed" and preview > 0 and tid != "?":
                    r = _load_result(tid)
                    if r is not None:
                        verdict = getattr(r, "verdict", None)
                        summary = getattr(r, "summary", "") or ""
                        if verdict:
                            click.echo(f"      verdict: {verdict}")
                        if summary:
                            snippet = summary.replace("\n", " ").strip()
                            if len(snippet) > preview:
                                snippet = snippet[:preview] + "…"
                            click.echo(f"      summary: {snippet}")

    if _queue_for_preview is not None:
        try:
            costs = _queue_for_preview.token_cost_summary()
            click.echo("\nToken cost (observed task_attribution): "
                       f"{costs['total_tokens']} tokens across {costs['observed_tasks']} observed "
                       f"tasks; {costs['unobserved_tasks']} unobserved")
            for issue, value in sorted(costs["by_issue"].items()):
                click.echo(f"  issue #{issue}: {value['total_tokens']} tokens, "
                           f"{value['observed_tasks']} observed / {value['unobserved_tasks']} unobserved")
        except Exception:
            logger.exception("status token-cost summary failed")

    click.echo("\nAgents:")
    pane_targets = state.get("pane_ids") or [
        f"{session_name}:0.{i}" for i in range(len(agent_list))
    ]

    # Validate pane_ids match actual tmux state
    worktrees = state.get("worktrees", {})
    validation = _validate_pane_map(session_name, pane_targets, worktrees, agent_list)
    if not validation["valid"]:
        click.echo("\n⚠️  PANE VALIDATION ERROR:")
        for agent, pane_id, issue in validation["mismatches"]:
            click.echo(f"  {agent} ({pane_id}): {issue}")
        click.echo("\nSuggestions:")
        for suggestion in validation["suggestions"]:
            click.echo(f"  {suggestion}")

    agent_status = {}
    for agent, target in zip(agent_list, pane_targets):
        result = subprocess.run(
            ["tmux", "capture-pane", "-t", target, "-p"],
            capture_output=True,
            text=True,
        )
        alive = result.returncode == 0
        status_str = "alive" if alive else "dead"

        # Extract last line of pane output for current activity
        current_task = ""
        if alive and result.stdout:
            lines = result.stdout.strip().split("\n")
            # Find a line that looks like it shows task/activity
            for line in lines[-5:]:
                if "task" in line.lower() or "processing" in line.lower() or "review" in line.lower():
                    current_task = f" — {line.strip()[:60]}"
                    break

        click.echo(f"  {agent} ({target}): {status_str}{current_task}")
        agent_status[agent] = alive

    # Performance metrics
    if _queue_for_preview is not None and task_groups:
        click.echo("\nMetrics:")
        all_done = task_groups.get("completed", [])
        all_running = task_groups.get("in_progress", [])

        # Count tasks by type in done list
        type_counts = {}
        for t in all_done:
            ttype = t.get("task_type") if isinstance(t, dict) else getattr(t, "task_type", "?")
            type_counts[ttype] = type_counts.get(ttype, 0) + 1

        for ttype, count in sorted(type_counts.items()):
            click.echo(f"  {ttype}: {count} done")

        # Running by role
        if all_running:
            role_running = {}
            for t in all_running:
                ttype = t.get("task_type") if isinstance(t, dict) else getattr(t, "task_type", "?")
                role_running[ttype] = role_running.get(ttype, 0) + 1
            click.echo(f"  In progress: {role_running}")


@crew.command()
@click.argument("project", default="", required=False)
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--reason", default="", help="Why paused (provenance)")
@click.option("--source", default="cli", help="Who requested the pause")
@click.option("--incident", default="", help="Incident/reference id, e.g. alfred#39")
@click.option("--scope", type=click.Choice(["project", "global"]), default="project", show_default=True)
def pause(project: str, base: str, reason: str, source: str, incident: str, scope: str):
    """#311/#314 STOP: 런타임 pause 활성화. paused 동안 큐 드레인/claim/dispatch/retry/review 시작이 막힌다.
    (in-flight task는 현재 원자단위까지만; 완료로 조작하지 않음.)

    #314 §1: project scope는 **DB(runtime_stop)에서 epoch를 먼저 할당·commit**한 뒤 그 epoch로
    pause.json을 미러링한다 — 원자 STOP 판단의 linearization point는 DB 행이다. global scope는
    per-project DB가 없으므로 pause.json(GLOBAL_PAUSE)만 기록하고, 각 프로젝트가 부팅 reconcile로 흡수한다."""
    from agent_crew import pause as pausemod
    state_dir = os.path.join(base, project) if scope == "project" else ""
    db_epoch = None
    if scope == "project" and state_dir:
        db_path = os.path.join(state_dir, "tasks.db")
        # (1) DB에서 epoch 먼저 할당·commit (권위)
        db_epoch = _writable_queue(db_path, base=base, project=project).set_stop_epoch(
            True, incident=(incident or None), note=f"pause via cli: {reason}")
    # (2) pause.json은 DB epoch를 미러링(generation=db_epoch). global은 기존 monotonic +1.
    rec = pausemod.set_pause(state_dir, True, scope=scope, reason=reason,
                             source=source, incident=(incident or None),
                             generation=db_epoch)
    click.echo(json.dumps({"paused": True, "scope": scope, "generation": rec["generation"],
                           "db_epoch": db_epoch, "incident": rec["incident"], "reason": reason},
                          ensure_ascii=False))


def _replay_outbox_on_server(base: str, project: str) -> dict:
    """Ask the running server to drain its existing outbox after a valid resume.

    A stopped server is handled by its startup drain. Failure here must be
    visible to the caller while preserving the successful runtime transition.
    """
    import urllib.request

    state = _read_state(base, project)
    port = (state or {}).get("port")
    if not port:
        logger.warning("outbox replay deferred for %s: server port unavailable", project)
        return {"status": "deferred", "reason": "server_port_unavailable"}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/admin/replay-suppressed", data=b"{}",
        headers={"Content-Type": "application/json",
                 "X-Agent-Crew-Project": project}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        logger.warning("outbox replay deferred for %s: %s", project, exc)
        return {"status": "deferred", "reason": str(exc)}


@crew.command()
@click.argument("project", default="", required=False)
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--generation", type=int, required=True,
              help="Must be > current pause generation; stale resume is rejected")
@click.option("--source", default="cli")
@click.option("--decision-id", default="", metavar="T0-ID",
              help="The owner (T0) decision authorising this resume. Required for project "
                   "scope: P6 makes loosening owner-only and the requester does not self-attest.")
@click.option("--scope", type=click.Choice(["project", "global"]), default="project", show_default=True)
def resume(project: str, base: str, generation: int, source: str, decision_id: str, scope: str):
    """#311/#314 generation-aware resume. 오래된(stale) generation resume은 최신 STOP을 덮지 못한다.

    #314 §1: project scope는 **DB(runtime_stop) CAS가 권위**다 — `--generation`이 현재 DB epoch보다
    커야 unpause되고(그 사이 새 STOP이 epoch를 올렸으면 거부), 성공 시 그 epoch로 pause.json을 미러링한다.
    DB가 거부하면 pause.json도 건드리지 않는다(fail-closed). global scope는 기존 pause.json 경로."""
    from agent_crew import pause as pausemod
    state_dir = os.path.join(base, project) if scope == "project" else ""
    if scope == "project" and state_dir:
        from agent_crew.queue import RuntimeTransitionRefused
        db_path = os.path.join(state_dir, "tasks.db")
        # (1) DB CAS resume (권위). 거부되면 pause.json 미변경.
        # P6: resume is a loosening — owner principal + T0 decision_id, or the queue
        # refuses. `crew resume` is the owner's own terminal, so it presents
        # `owner:<source>`; the decision id is what makes that claim auditable.
        if not decision_id.strip():
            click.echo(json.dumps(
                {"resumed": False, "reason": "P6: resume requires --decision-id naming the "
                                             "owner (T0) decision that authorises it"},
                ensure_ascii=False))
            raise SystemExit(1)
        from agent_crew.cea.wiring import install_from_env
        install_from_env(db_path=db_path, project=project)
        try:
            res = _writable_queue(db_path, base=base, project=project).resume_stop(
                generation=generation, who=f"owner:{source}", decision_id=decision_id.strip())
        except RuntimeTransitionRefused as exc:
            click.echo(json.dumps({"resumed": False, "reason": str(exc)}, ensure_ascii=False))
            raise SystemExit(1)
        if res.get("resumed"):
            # (2) pause.json 미러 — DB가 unpause를 승인한 epoch로만. #canary#1 fix: DB가 보존한
            # incident를 pause.json에도 명시적으로 mirror한다(None으로 만들지 않음). 그래야 부팅
            # reconcile이 같은 epoch에서 incident mismatch를 보지 않는다.
            pausemod.set_pause(state_dir, False, scope=scope, reason="resumed",
                               source=source, generation=res["epoch"],
                               incident=res.get("incident"))
            res["outbox_replay"] = _replay_outbox_on_server(base, project)
        click.echo(json.dumps(res, ensure_ascii=False))
        if not res.get("resumed"):
            raise SystemExit(1)
        return
    # global scope: DB 없음 → 기존 pause.json 경로
    res = pausemod.resume(state_dir, scope=scope, generation=generation, source=source)
    click.echo(json.dumps(res, ensure_ascii=False))
    if not res.get("resumed"):
        raise SystemExit(1)


@crew.group("task")
def task_group():
    """Manage individual tasks in the queue."""


def _cancel_via_server(port: int, project: str, task_id: str, reason: str):
    """DELETE /tasks/<id> on the project server.  None means the server is down
    (connection failed) and the caller may fall back to DB-direct; any answer
    from the server — including a refusal — is returned as ``(code, body)``."""
    import urllib.error
    import urllib.parse
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/tasks/{urllib.parse.quote(task_id, safe='')}"
        f"?reason={urllib.parse.quote(reason, safe='')}",
        headers={"X-Agent-Crew-Project": project}, method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read() or b"{}")
        except ValueError:
            body = {}
        return exc.code, body
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return None


def _report_server_cancel(task_id: str, served) -> None:
    code, body = served
    if code == 409:
        click.echo(f"Not cancelled: {task_id} is already {body.get('status')} (NOT_ACTIVE)")
        return
    if code != 200:
        raise click.ClickException(
            f"server cancel of {task_id} failed ({code}): {body.get('detail', body)}")
    if body.get("reason") == "NO_SUCH_TASK":
        raise click.ClickException(f"Task not found: {task_id!r}")
    signal_outcome = body.get("cancel_signal_outcome")
    termination = body.get("worker_termination")
    if (signal_outcome in ("not_running", "pane_exited")
            or termination in ("sigterm_sent", "already_exited")):
        click.echo(f"Cancelled via server: {task_id} "
                   f"(signal={signal_outcome}, worker_termination={termination})")
        return
    click.echo(
        f"Cancelled via server: {task_id}; worker stop unconfirmed "
        f"(signal={signal_outcome}, worker_termination={termination})", err=True,
    )
    raise SystemExit(1)


@task_group.command("cancel")
@click.argument("task_id")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--allow-cross-project", is_flag=True, help="Allow targeting a different cwd project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--reason", default=CANCEL_REASON_ATTEMPT, show_default=True,
              help="Reason recorded in the cancellation audit")
def task_cancel(task_id: str, project: str, allow_cross_project: bool, base: str,
                db: str, reason: str):
    """Cancel TASK_ID and attempt to interrupt its bound worker pane.

    #1044: with a project whose server answers, the cancel goes through the
    server's DELETE — the server owns ``pid:`` dispatch workers and is the only
    process that can signal them.  DB-direct is the fallback when it is down.
    """
    from agent_crew.server import cancel_task_with_signal
    port = None
    if not db:
        project = _select_project(base, project, allow_cross_project)
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]
        port = state.get("port")
    if port:
        served = _cancel_via_server(int(port), project, task_id, reason)
        if served is not None:
            _report_server_cancel(task_id, served)
            return
        click.echo(f"Server for {project!r} unreachable on port {port}; "
                   "cancelling DB-direct (server-owned workers are not signalled)",
                   err=True)
    state_path = os.path.join(os.path.dirname(os.path.abspath(db)), "state.json")
    try:
        result = cancel_task_with_signal(
            _writable_queue(db, base=base, project=project), task_id,
            state_path=state_path, pane_map=None,
            events_path=os.path.join(os.path.dirname(os.path.abspath(db)),
                                     "context_events.jsonl"),
            reason=reason, out_of_process=True,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if not result["cancelled"]:
        # G12: a terminal row is refused as a no-op; nothing was signalled.
        click.echo(f"Not cancelled: {task_id} is already {result['status']} (NOT_ACTIVE)")
        return
    if result["cancel_signal_outcome"] in ("not_running", "pane_exited"):
        click.echo(f"Cancelled: {task_id} ({result['cancel_signal_outcome']})")
        return
    click.echo(
        f"Cancelled in DB: {task_id}; worker stop unconfirmed "
        f"({result['cancel_signal_outcome']})", err=True,
    )
    raise SystemExit(1)


@task_group.command("expire-stale")
@click.option("--project", default="", help="Project name")
@click.option("--allow-cross-project", is_flag=True, help="Allow targeting a different cwd project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--older-than", default=600, type=int, show_default=True,
              help="Cancel in_progress tasks idle longer than N seconds")
@click.option("--dry-run", is_flag=True, help="Print which tasks would be cancelled, but don't cancel")
def task_expire_stale(project: str, allow_cross_project: bool, base: str, db: str, older_than: int, dry_run: bool):
    """Cancel stale in_progress tasks (idle > --older-than seconds)."""
    import time as _t
    if not db:
        project = _select_project(base, project, allow_cross_project)
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]
    if dry_run:
        cutoff = _t.time() - older_than
        import sqlite3 as _sq
        conn = _sq.connect(db)
        conn.row_factory = _sq.Row
        rows = conn.execute(
            "SELECT task_id, task_type, last_activity_at FROM tasks "
            "WHERE status = 'in_progress' AND last_activity_at < ?", (cutoff,)
        ).fetchall()
        conn.close()
        if not rows:
            click.echo("No stale tasks found.")
        for r in rows:
            idle = int(_t.time() - (r["last_activity_at"] or 0))
            click.echo(f"  would cancel: {r['task_id']} ({r['task_type']}, idle {idle}s)")
        return
    q = _writable_queue(db, base=base, project=project)
    # Out of process, so there is no dispatch registry here: the cancel is
    # authoritative (status, receipt REVOKED, nonces spent, end event) but a
    # dispatcher child cannot be signalled from the CLI. The server's
    # POST /tasks/expire-stale does both halves; say so rather than letting an
    # operator assume the worker died with the row.
    cancelled = q.expire_stale(older_than_seconds=float(older_than))
    if cancelled:
        click.echo(f"Cancelled {len(cancelled)} stale task(s): {', '.join(cancelled)}")
        click.echo("Note: workers were not signalled from here — the dispatcher's "
                   "own re-check stops a child it spawned. Use "
                   "POST /tasks/expire-stale on the running server to terminate "
                   "children as part of the expiry.")
    else:
        click.echo("No stale tasks found.")


@crew.command()
@click.argument("project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--reset-stale", is_flag=True,
              help="Reset in_progress tasks idle > --stale-seconds back to pending so they can be retried")
@click.option("--stale-seconds", default=600, type=int, show_default=True,
              help="Idle threshold for --reset-stale")
@click.option("--allow-no-cea", is_flag=True, help="Explicitly start without a CEA env file")
def recover(project: str, base: str, reset_stale: bool, stale_seconds: int,
            allow_no_cea: bool):
    """Recover a crashed PROJECT: restart server and recreate tmux panes."""
    state = _read_state(base, project)
    if state is None:
        raise click.ClickException(f"project {project!r} not found. Run setup first.")
    proj_dir = _proj_dir(base, project)
    restart_server = not _port_listening(state["port"], timeout=1.0)
    cea_env = (_load_server_cea_env(
        proj_dir, allow_no_cea, _server_had_cea(state)) if restart_server else {})
    durable_state = _codex_context_cap_state(project, state)
    if durable_state != state:
        _write_state(base, project, durable_state)
        state = durable_state

    session_name = state["session"]
    port = state["port"]
    worktrees = state.get("worktrees", {})
    db_file = state["db"]
    port_file = os.path.join(proj_dir, "port")
    _dispatcher_mode = True
    state["dispatcher_mode"] = True
    recovered = []

    # Validate pane_ids match actual tmux state
    agent_list = state.get("agents", [])
    pane_ids = state.get("pane_ids", [])
    if agent_list and pane_ids:
        validation = _validate_pane_map(session_name, pane_ids, worktrees, agent_list)
        if not validation["valid"]:
            click.echo("⚠️  State validation: pane_ids don't match actual tmux state")
            click.echo("     This may happen if the tmux session was recreated or panes were moved")
            click.echo("     Recovery will recreate dead panes and update state.json")

    # Ensure instruction files exist in all worktrees before agents start
    setup_module.write_instruction_files(worktrees, project, port_file)

    # Refresh MCP config too — picks up any path changes on recover (#106).
    setup_module.write_mcp_configs(worktrees, db_file)

    # Restart server if not listening
    if restart_server:
        pythonpath = os.pathsep.join(p for p in sys.path if p)
        pane_map_file = os.path.join(proj_dir, "pane_map.json")
        state_file = _state_path(base, project)
        policy_path = _tokenomics_policy_path(proj_dir, state)
        context_pack_value, context_pack_source = _context_pack_launch_value(state)
        codex_cap_value, _ = _codex_context_cap_launch_value(state)
        server_env = {
            **os.environ,
            "AGENT_CREW_DB": db_file,
            "AGENT_CREW_PROJECT": project,
            "AGENT_CREW_PANE_MAP": pane_map_file,
            "AGENT_CREW_STATE": state_file,
            "AGENT_CREW_PORT": str(port),
            "PYTHONPATH": pythonpath,
            "AGENT_CREW_TOKENOMICS_POLICY_PATH": policy_path,
            "AGENT_CREW_CONTEXT_PACK": context_pack_value,
            "AGENT_CREW_CODEX_CONTEXT_MAX_MB": codex_cap_value,
            "AGENT_CREW_DISPATCHER": "1",
        }
        server_command, server_env = _server_spawn_args(port, server_env, cea_env)
        _crew_log(proj_dir, f"context pack effective={context_pack_value!r} source={context_pack_source}")
        log_path = os.path.join(proj_dir, "server.log")
        log_file = open(log_path, "a")
        server_proc = subprocess.Popen(
            server_command,
            env=server_env,
            stdout=log_file,
            stderr=log_file,
            start_new_session=server_command[0] == "sg",
        )
        if _port_listening(port, timeout=15.0):
            try:
                state["server_pid"] = _server_pid(server_proc, server_command, port)
            except click.ClickException:
                _stop_server_launch(server_proc, server_command)
                log_file.close()
                raise
            state["cea_env_expected"] = bool(cea_env) or _server_had_cea(state)
            _write_state(base, project, state)
            recovered.append("server")
        else:
            _stop_server_launch(server_proc, server_command)
            log_file.close()
            raise click.ClickException(
                f"Failed to restart server on port {port}. Check {log_path}"
            )

    # Recreate tmux session if gone
    has_session = subprocess.run(
        ["tmux", "has-session", "-t", session_name],
        capture_output=True,
    ).returncode == 0

    if not has_session:
        # Pane ids are global and may now belong to another crew after a tmux restart.
        agent_list = state.get("agents", [])
        state["pane_ids"] = []
        state["pane_map"] = {}
        _write_state(base, project, state)
        new_session = ["tmux", "new-session", "-d", "-s", session_name,
                       "-x", "240", "-y", "60", "-P", "-F", "#{pane_id}"]
        first_wt = worktrees.get(agent_list[0], "") if agent_list else ""
        if first_wt:
            new_session += ["-c", first_wt]
        created = subprocess.run(new_session, capture_output=True, text=True)
        if created.returncode != 0 or (agent_list and not created.stdout.strip()):
            raise click.ClickException(
                f"Failed to create tmux session {session_name}: {created.stderr.strip() or 'no pane id returned'}"
            )
        window_target = f"{session_name}:0"
        pane_ids = [created.stdout.strip()] if agent_list else []
        for agent in agent_list[1:]:
            wt_path = worktrees.get(agent, "")
            result = subprocess.run(
                ["tmux", "split-window", "-h", "-c", wt_path, "-t", window_target,
                 "-P", "-F", "#{pane_id}"],
                capture_output=True, text=True,
            )
            pane_id = result.stdout.strip()
            if result.returncode != 0 or not pane_id:
                subprocess.run(["tmux", "kill-session", "-t", session_name],
                               capture_output=True)
                state["pane_ids"] = []
                _write_state(base, project, state)
                raise click.ClickException(
                    f"Failed to create pane for {agent}: {result.stderr.strip() or 'no pane id returned'}"
                )
            pane_ids.append(pane_id)
        subprocess.run(
            ["tmux", "select-layout", "-t", window_target, "main-vertical"],
            capture_output=True,
        )
        if pane_ids:
            setup_module.start_log_viewers_in_panes(
                state.get("agents", []), pane_ids, proj_dir,
                role_based=bool(state.get("role_based")),
            )
            pane_map = {}
            for i, (agent, pane_id) in enumerate(zip(agent_list, pane_ids)):
                if state.get("role_based"):
                    role = _ROLES[i] if i < len(_ROLES) else "implementer"
                else:
                    role = resolve_agent_role(agent)
                pane_map[role] = pane_id
                pane_map[agent] = pane_id
            if len(agent_list) == 1:
                for role in ("implementer", "reviewer", "tester"):
                    pane_map.setdefault(role, pane_ids[0])
            state["window"] = "0"
            state["pane_ids"] = pane_ids
            state["pane_map"] = pane_map
            _write_state(base, project, state)
            if _dispatcher_mode:
                pane_map_file = os.path.join(proj_dir, "pane_map.json")
                try:
                    with open(pane_map_file, "w") as f:
                        json.dump({}, f)
                except OSError:
                    pass
            recovered.append("tmux")
    else:
        # Session exists — validate window before touching tmux to avoid killing wrong panes
        window = state.get("window", "0")
        window_target = f"{session_name}:{window}"

        # Validate the window exists before running any split-window commands
        if not _tmux_target_valid(window_target):
            raise click.ClickException(
                f"Window {window_target} not found. state.json may be stale.\n"
                f"Options:\n"
                f"  1. Run 'crew teardown' and 'crew setup' to rebuild\n"
                f"  2. Manually fix state.json window field\n"
                f"  3. Run 'tmux list-windows -t {session_name}' to see valid windows"
            )

        # Check each agent pane individually and recreate only the dead ones so alive
        # panes keep their running agent CLIs. Also handle missing panes.
        agent_list = state.get("agents", [])
        existing_pane_ids = state.get("pane_ids", [])
        if agent_list:
            new_pane_ids: list[str] = []
            dead_agents: list[str] = []
            dead_targets: list[str] = []

            # Match existing panes with agents; recreate dead ones or those without worktree
            for i, agent in enumerate(agent_list):
                pane_id = existing_pane_ids[i] if i < len(existing_pane_ids) else None
                wt_path = worktrees.get(agent, "")

                # Check if pane exists and is alive with valid worktree
                if (pane_id and _pane_alive(pane_id)
                        and _pane_in_window(pane_id, session_name, window)
                        and wt_path and os.path.isdir(wt_path)):
                    # Keep alive pane that has valid worktree context
                    new_pane_ids.append(pane_id)
                    continue

                # Pane is dead, missing worktree, or invalid — recreate it
                # Safety check: ensure window_target is still valid before split-window
                if not _tmux_target_valid(window_target):
                    raise click.ClickException(
                        f"Window {window_target} became invalid during recovery. "
                        f"This may indicate the session was modified. Aborting."
                    )

                split_cmd = ["tmux", "split-window", "-h"]
                if wt_path:
                    split_cmd += ["-c", wt_path]
                split_cmd += ["-t", window_target, "-P", "-F", "#{pane_id}"]
                r = subprocess.run(split_cmd, capture_output=True, text=True)
                new_id = r.stdout.strip()
                if r.returncode == 0 and new_id:
                    new_pane_ids.append(new_id)
                    dead_agents.append(agent)
                    dead_targets.append(new_id)
                else:
                    for created_id in dead_targets:
                        subprocess.run(["tmux", "kill-pane", "-t", created_id],
                                       capture_output=True)
                    kept_ids = ["" if pid in dead_targets else pid for pid in new_pane_ids]
                    state["pane_ids"] = kept_ids + [""] * (len(agent_list) - len(kept_ids))
                    state["pane_map"] = {
                        role: pid for role, pid in state.get("pane_map", {}).items()
                        if pid in kept_ids and pid
                    }
                    _write_state(base, project, state)
                    raise click.ClickException(
                        f"Failed to create pane for {agent}: {r.stderr.strip() or 'no pane id returned'}"
                    )

            if dead_agents:
                subprocess.run(
                    ["tmux", "select-layout", "-t", window_target, "main-vertical"],
                    capture_output=True,
                )
                setup_module.start_log_viewers_in_panes(
                    dead_agents, dead_targets, proj_dir
                )
                old_pane_map = state.get("pane_map", {})
                pane_map = {key: pid for key, pid in old_pane_map.items()
                            if pid in new_pane_ids}
                for i, (a, pid) in enumerate(zip(agent_list, new_pane_ids)):
                    old_pid = existing_pane_ids[i] if i < len(existing_pane_ids) else None
                    old_roles = [
                        role for role in ("implementer", "reviewer", "tester")
                        if old_pid and old_pane_map.get(role) == old_pid
                    ]
                    for role in old_roles or [resolve_agent_role(a)]:
                        pane_map[role] = pid
                    pane_map[a] = pid
                # Single-agent recovery mirrors setup behavior — fill missing
                # roles so the lone pane handles all task types (issue #72).
                if len(agent_list) == 1:
                    sole_pid = new_pane_ids[0]
                    for role in ("implementer", "reviewer", "tester"):
                        pane_map.setdefault(role, sole_pid)
                state["pane_ids"] = new_pane_ids
                state["pane_map"] = pane_map
                _write_state(base, project, state)
                pane_map_file = os.path.join(proj_dir, "pane_map.json")
                server_pane_map = {}
                try:
                    with open(pane_map_file, "w") as f:
                        json.dump(server_pane_map, f)
                except OSError:
                    pass
                recovered.append(f"panes({len(dead_agents)})")

    # Agent-liveness check (#195). Before today, recover only confirmed that
    # the server was up and tmux panes existed — it never inspected whether
    # the agent CLI inside each pane was still running. A crashed codex that
    # dropped its pane to a bash prompt looked identical to a healthy one.
    # Now we flag panes whose foreground command is a shell so operators see
    # which agents need attention.
    final_pane_ids = state.get("pane_ids", [])
    final_agents = state.get("agents", [])
    if final_agents and final_pane_ids:
        dead = _detect_dead_agent_panes(
            final_agents, final_pane_ids, dispatcher_mode=_dispatcher_mode,
        )
        if dead:
            click.echo("⚠️  Agent-liveness check: the following panes look crashed:")
            for agent, pid, cmd in dead:
                click.echo(f"     {agent:8s} pane={pid:8s} current_command={cmd}")
            click.echo("     (recover only restarts dead PANES, not crashed agent CLIs —")
            click.echo("      restart the agent inside each pane manually if needed.)")

    if recovered:
        click.echo(f"Recovered: {', '.join(recovered)}")
    else:
        click.echo("Nothing to recover: server and tmux already running.")

    if reset_stale:
        # #155: reset to pending (not cancel) so tasks can be retried
        reset = _writable_queue(db_file, base=base, project=project).reset_stale_to_pending(
            older_than_seconds=float(stale_seconds))
        if reset:
            click.echo(f"Reset stale: {len(reset)} task(s) → pending: {', '.join(reset)}")
        else:
            click.echo(f"Reset stale: no in_progress tasks older than {stale_seconds}s.")


@crew.command()
@click.argument("project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
def teardown(project: str, base: str):
    """Tear down PROJECT."""
    state = _read_state(base, project)
    if state is None:
        raise click.ClickException(f"project {project!r} not found. Run setup first.")

    session_name = state["session"]
    agent_list = state["agents"]
    worktrees = state.get("worktrees", {})
    server_pid = state.get("server_pid")
    proj_dir = _proj_dir(base, project)

    _crew_log(proj_dir, f"teardown START session={session_name} agents={agent_list} server_pid={server_pid}")
    _crew_log(proj_dir, f"tmux before teardown: {_tmux_snapshot(session_name)}")

    # Kill only the saved agent pane_ids — never kill the session.
    # Using saved IDs is reliable even if agents cd'd away from their worktree paths.
    pane_ids = state.get("pane_ids", [])
    for pane_id in pane_ids:
        r = subprocess.run(
            ["tmux", "kill-pane", "-t", pane_id],
            capture_output=True, text=True,
        )
        _crew_log(proj_dir, f"kill-pane {pane_id} rc={r.returncode} {r.stderr.strip()}")

    _crew_log(proj_dir, f"tmux after kill-panes: {_tmux_snapshot(session_name)}")

    # Kill server
    if server_pid:
        try:
            os.kill(server_pid, signal.SIGTERM)
            _crew_log(proj_dir, f"server SIGTERM pid={server_pid}")
        except (ProcessLookupError, OSError) as e:
            _crew_log(proj_dir, f"server kill skipped pid={server_pid}: {e}")

    # Remove worktrees
    for agent in agent_list:
        wt_path = worktrees.get(agent, "")
        if wt_path:
            r = subprocess.run(["git", "worktree", "remove", "--force", wt_path],
                               capture_output=True, text=True)
            _crew_log(proj_dir, f"worktree remove {agent} rc={r.returncode}")
    subprocess.run(["git", "worktree", "prune"], capture_output=True, text=True)

    _crew_log(proj_dir, f"teardown DONE — removing state dir {proj_dir}")
    # Remove state dir
    shutil.rmtree(proj_dir, ignore_errors=True)

    click.echo(f"Teardown complete: {project}")


def _busy_sync_worktrees(worktrees: dict, *, port: int, project: str,
                         role_to_agent: dict | None = None,
                         deadline: float | None = None) -> dict[str, str]:
    """Map claimed worktree paths to active task ids using the target server.

    ``deadline`` (a ``time.monotonic()`` instant, #893) bounds the whole lookup.
    Past it this raises ``subprocess.TimeoutExpired`` rather than returning
    ``{}``: an unfinished lookup must not read as "nothing is busy".
    """
    import urllib.request

    def request_timeout() -> float:
        if deadline is None:
            return 2
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired("busy worktree lookup", 0)
        return min(2, left)

    if not port:
        return {}
    try:
        tasks = _fetch_tasks_by_status(port, "in_progress", project=project,
                                       timeout=request_timeout())
        busy = {}
        for task in tasks:
            task_id = task.get("task_id")
            if not task_id:
                continue
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tasks/{task_id}",
                headers={"X-Agent-Crew-Project": project} if project else {},
            )
            with urllib.request.urlopen(req, timeout=request_timeout()) as resp:
                detail = json.loads(resp.read())
            if detail.get("status") != "in_progress":
                continue
            execution = detail.get("execution") or {}
            agent = execution.get("dispatch_agent")
            if not agent:
                context = detail.get("context") or {}
                agent = context.get("agent_override")
            if not agent:
                role = _TYPE_TO_ROLE.get(detail.get("task_type"))
                agent = (role_to_agent or default_role_mapping()).get(role)
            wt_path = worktrees.get(agent) if agent else None
            if wt_path:
                busy[os.path.realpath(wt_path)] = task_id
        return busy
    except subprocess.TimeoutExpired:
        raise
    except Exception as exc:
        if deadline is not None and deadline - time.monotonic() <= 0:
            # A request cut short by the deadline is a timeout, not "idle".
            raise subprocess.TimeoutExpired("busy worktree lookup", 0) from exc
        # The server is optional for standalone sync; preserve its old behavior.
        logger.debug("worktree sync: busy-task lookup unavailable: %s", exc)
        return {}


def _sync_worktrees_to_main(worktrees: dict, *, base_branch: str = "",
                            port: int = 0, project: str = "",
                            role_to_agent: dict | None = None) -> dict[str, dict]:
    """Reset all agent worktrees to their configured origin base branch.

    Used both before a crew run/discuss (so agents start from latest main)
    and after a run completes (so the next run isn't stale). Failures are
    logged but never propagated — a sync error must not block the task.

    #893: the whole sync is bounded by ``AGENT_CREW_SYNC_TIMEOUT`` seconds
    (default 120, under the 240 s callers give ``crew run``). An unbounded
    fetch held the client until its caller killed it before enqueue, losing
    the dispatch with no task and no error. On expiry the remaining
    worktrees are recorded as ``timeout`` and the caller proceeds.
    """
    main_branch = base_branch or os.environ.get("AGENT_CREW_MAIN_BRANCH", "main")
    try:
        budget = float(os.environ.get("AGENT_CREW_SYNC_TIMEOUT", "120"))
    except ValueError:
        budget = 120.0
    deadline = time.monotonic() + budget

    def _remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired("worktree sync", budget)
        return left

    landed_bases: dict[str, dict] = {}
    timed_out = False
    for agent, wt_path in worktrees.items():
        if not wt_path or not os.path.isdir(wt_path):
            continue
        requested_ref = f"origin/{main_branch}"
        if timed_out or deadline - time.monotonic() <= 0:
            timed_out = True
            landed_bases[agent] = {"requested_ref": requested_ref, "actual_ref": None,
                                   "sha": None, "status": "timeout"}
            continue
        try:
            # Recheck immediately before this worktree's first mutating git call.
            busy = _busy_sync_worktrees({agent: wt_path}, port=port, project=project,
                                        role_to_agent=role_to_agent, deadline=deadline)
            task_id = busy.get(os.path.realpath(wt_path))
            if task_id:
                landed_bases[agent] = {"requested_ref": requested_ref, "actual_ref": None,
                                       "sha": None, "status": "skipped_busy",
                                       "task_id": task_id}
                click.echo(f"Skipping busy worktree {agent!r} (task {task_id}).")
                continue
            subprocess.run(
                ["git", "-C", wt_path, "stash", "push", "-u", "-m", "agent_crew sync", "--", ".",
                 ":(exclude).claude/CLAUDE.md", ":(exclude)AGENTS.md", ":(exclude)GEMINI.md",
                 ":(exclude).gemini/settings.json"],
                capture_output=True, text=True, timeout=_remaining(),
            )
            subprocess.run(
                ["git", "-C", wt_path, "fetch", "origin", "--quiet"],
                capture_output=True, text=True, timeout=_remaining(),
            )
            # #280: detach rather than `checkout -B <main_branch>`. This
            # worktree shares `refs/heads/*` with the caller's clone and every
            # sibling worktree, so force-moving `main` here would move it for
            # all of them — discarding any local-only commits the developer had
            # on it. Detaching leaves the worktree at the same commit and owns
            # no ref; the next dispatch gives it a proper branch anyway.
            actual_ref = requested_ref
            status = "known"
            checkout = subprocess.run(
                ["git", "-C", wt_path, "checkout", "--detach", requested_ref],
                capture_output=True, text=True, timeout=_remaining(),
            )
            if checkout.returncode != 0:
                # A new task base is often not on origin yet.  Do not leave
                # the prior (unknown/stale) checkout in place: resolve the
                # remote's advertised default branch and land there instead.
                default_branch = remote_default_branch(wt_path, deadline=deadline)
                fallback = (f"origin/{default_branch}" if default_branch else
                            f"origin/{os.environ.get('AGENT_CREW_MAIN_BRANCH', 'main')}")
                actual_ref = fallback
                status = "fallback"
                fallback_checkout = subprocess.run(
                    ["git", "-C", wt_path, "checkout", "--detach", fallback],
                    capture_output=True, text=True, timeout=_remaining(),
                )
                if fallback_checkout.returncode != 0:
                    click.echo(
                        f"Warning: worktree {agent!r} could not checkout origin/{main_branch} "
                        f"or fallback {fallback}: {fallback_checkout.stderr.strip()}"
                    )
                    landed_bases[agent] = {"requested_ref": requested_ref, "actual_ref": None,
                                           "sha": None, "status": "unknown"}
                    continue
                click.echo(
                    f"Warning: worktree {agent!r} could not checkout origin/{main_branch}; "
                    f"fell back to {fallback}"
                )
            head = subprocess.run(
                ["git", "-C", wt_path, "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=_remaining(),
            )
            landed_bases[agent] = {"requested_ref": requested_ref, "actual_ref": actual_ref,
                                   "sha": head.stdout.strip() if head.returncode == 0 else None,
                                   "status": status if head.returncode == 0 else "unknown"}
        except subprocess.TimeoutExpired:
            timed_out = True
            landed_bases[agent] = {"requested_ref": requested_ref, "actual_ref": None,
                                   "sha": None, "status": "timeout"}
        except Exception as exc:
            click.echo(f"Warning: could not sync worktree {agent!r} to {main_branch}: {exc}")
            landed_bases[agent] = {"requested_ref": f"origin/{main_branch}", "actual_ref": None,
                                   "sha": None, "status": "unknown"}
    if timed_out:
        click.echo(f"Warning: worktree sync timed out after {budget:g}s; continuing "
                   "without it (AGENT_CREW_SYNC_TIMEOUT).")
    return landed_bases


def _await_review_fix(queue, review_id: str, *, repo: str = "", repo_cwd: str = "",
                      timeout: float = 300.0, poll_interval: float = 1.0) -> list:
    """Return the fix tasks whose ``prev_task_id`` is ``review_id`` (#582).

    Wait for a server-created fix, or an expired cascade outbox, before falling
    back to local ``auto_enqueue_fix``. An ACTIVE result writes ``applied``
    before its live cascade runs, so that state cannot end the wait. Legacy
    queues without an outbox use the same bounded poll. The fallback names
    the repo and a checkout so ``pr_is_actionable`` can resolve the PR.
    """
    def _fixes():
        return [t for t in queue.list_tasks()
                if t.task_type == "implement"
                and isinstance(t.context, dict)
                and t.context.get("prev_task_id") == review_id]

    deadline = time.monotonic() + timeout
    fixes = _fixes()
    while not fixes:
        outbox = queue.outbox_get(review_id) if hasattr(queue, "outbox_get") else None
        if outbox and outbox["state"] == "expired":
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval, remaining))
        fixes = _fixes()
    if not fixes:
        from agent_crew.pipeline import auto_enqueue_fix
        auto_enqueue_fix(queue, review_id, repo=repo, repo_cwd=repo_cwd)
        fixes = _fixes()
    return fixes


def _load_admission_trigger():
    """Load alfred's #44 priority trigger from a file; never import alfred (#1006).

    The path is installation config (``AGENT_CREW_ADMISSION_TRIGGER``), not a
    portable-core default (#310). Returns the module, or None when the variable
    is unset or the file is missing or fails to import.
    """
    import importlib.util

    raw = os.environ.get("AGENT_CREW_ADMISSION_TRIGGER", "").strip()
    if not raw:
        return None
    path = os.path.expanduser(raw)
    if not os.path.isfile(path):
        return None
    tools_dir = os.path.dirname(os.path.abspath(path))
    added = tools_dir not in sys.path
    if added:
        sys.path.insert(0, tools_dir)  # the trigger imports its sibling modules
    try:
        spec = importlib.util.spec_from_file_location("_crew_admission_trigger", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception:  # noqa: BLE001 — any import failure fails closed
        return None
    finally:
        if added:
            try:
                sys.path.remove(tools_dir)
            except ValueError:
                pass


def _require_run_admission(repo: str, issue) -> dict:
    """Re-read #44 authority before crew run's first implement POST (#1006).

    Mirrors alfred ``crew_enqueue._require_current_priority``; fail-closed.
    """
    def refuse(decision: str, reason: str):
        raise click.ClickException(f"ADMIT_{decision}: {reason}")

    if issue is None:
        refuse("REFRESH_REQUIRED", "crew run needs --issue for the priority admission check")
    if not repo:
        refuse("REFRESH_REQUIRED", "crew run needs --repo for the priority admission check")
    trigger = _load_admission_trigger()
    check = getattr(trigger, "priority_check", None)
    if not callable(check):
        refuse("REFRESH_REQUIRED", "priority trigger unavailable (AGENT_CREW_ADMISSION_TRIGGER)")
    candidate = {"repo": repo, "issue": int(issue), "scoped_target": True,
                 "new_implementation": True, "task_type": "implement"}
    try:
        verdict = check(candidate)
    except Exception as exc:  # noqa: BLE001
        refuse("REFRESH_REQUIRED", f"priority guard raised: {exc}")
    if not isinstance(verdict, dict):
        refuse("REFRESH_REQUIRED", "priority guard returned no verdict")
    decision = verdict.get("decision")
    evidence = verdict.get("evidence")
    if not isinstance(evidence, dict):
        refuse("REFRESH_REQUIRED", "priority guard evidence missing or malformed")
    if decision in {"DENY", "PARK", "REFRESH_REQUIRED"}:
        refuse(decision, str(evidence.get("reason") or "current issue authority gate refused"))
    if (decision != "ALLOW" or not evidence.get("ssot_revision")
            or not evidence.get("authority_revision")
            or evidence.get("ssot_age_s") is None):
        refuse("REFRESH_REQUIRED",
               "explicit current implementation authority not verified before task POST")
    return verdict


def _open_run_queue(db: str, project: str, allow_cross_project: bool, base: str, *,
                    require_panes: bool):
    """Resolve the same project and verify server identity for both run modes."""
    if not db:
        project = _select_project(base, project, allow_cross_project)
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found in {os.path.expanduser(base)}/")
        db = state["db"]

    # Pane liveness check — if any required pane is dead, refuse to run.
    # A dead pane means tasks will be pushed but silently lost; the user must
    # run 'crew recover' first to restore the panes.
    if project and require_panes:
        _st = _read_state(base, project)
        if _st:
            _pane_ids = _st.get("pane_ids") or []
            _dead = [p for p in _pane_ids if not _pane_alive(p)]
            if _dead:
                raise click.ClickException(
                    f"Dead panes detected — run crew recover first "
                    f"(dead: {', '.join(_dead)})"
                )

    # A live port can have been recycled for another project. Verify before
    # opening the queue or enqueuing work into the wrong server (#362).
    if project:
        _identity_state = _read_state(base, project)
        _identity_port = (_identity_state or {}).get("port")
        if _identity_port:
            _verify_project_server(_identity_port, project)

    queue = _writable_queue(db, base=base, project=project)
    return queue, db, project


def _merge_existing_review(queue, db: str, review_id: str, repo: str) -> None:
    """Use the stored review's PR binding without creating or adopting tasks."""
    from agent_crew import github

    review = queue.get_eligible_task(review_id)
    if review is None or review.task_type != "review":
        raise click.ClickException(f"No eligible review with ID {review_id!r}")
    pr_number = normalize_pr_number(review.pr_number or review.context.get("pr_number"))
    if not pr_number:
        raise click.ClickException(f"Review {review_id} has no valid PR number")
    target = repo or review.context.get("repo")
    slug = github._repo_slug(target) if isinstance(target, str) else ""
    if not slug:
        raise click.ClickException(f"Review {review_id} needs a valid repository (owner/repo or --repo)")
    if not _auto_merge_pr(pr_number, slug, queue=queue, review_id=review_id,
                          review_only=True, db=db):
        raise click.exceptions.Exit(1)


@crew.command("run")
@click.argument("task", required=False)
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--allow-cross-project", is_flag=True, help="Allow targeting a different cwd project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--max-iter", default=0, type=int, help="Max review iterations (0 = default)")
@click.option("--no-tester", is_flag=True, help="Skip test phase after approval")
@click.option("--branch", default="main", show_default=True)
@click.option("--risk-tier", type=click.IntRange(0, 3), default=None,
              help="Explicit risk tier 0-3 (default: AGENT_CREW_DEFAULT_RISK_TIER if set)")
@click.option("--issue", type=click.IntRange(min=1), default=None,
              help="Issue number to attach to the implement task lineage.")
@click.option("--artifact-kind", type=click.Choice(ARTIFACT_KINDS), default=None,
              help="Declare artifact contract; report keeps the server's existing post-verification cascade.")
@click.option("--timeout", default=600, type=int, show_default=True, help="Task wait timeout in seconds")
@click.option("--create-issue", is_flag=True, help="Create GitHub issue for task")
@click.option("--create-pr", is_flag=True, help="Create GitHub PR after implementation")
@click.option("--repo", default="", help="GitHub repo (owner/repo format)")
@click.option("--implementer", default="", help="Agent for implementation (claude/codex/gemini)")
@click.option("--reviewer", default="", help="Agent for review (claude/codex/gemini)")
@click.option("--auto-merge", is_flag=True, help="Auto-merge PR via gh after review and test gates pass")
@click.option("--review-id", metavar="ID",
              help="With --auto-merge, use an existing external PR review and its test evidence. Omit TASK.")
def run_cmd(task: str | None, db: str, project: str, allow_cross_project: bool, base: str,
            max_iter: int, no_tester: bool, branch: str, risk_tier: int | None,
            issue: int | None, artifact_kind: str | None, timeout: int,
            create_issue: bool, create_pr: bool, repo: str,
            implementer: str, reviewer: str, auto_merge: bool, review_id: str | None):
    """Run TASK through the code-review loop or merge an existing external review."""
    import urllib.error
    if review_id is not None:
        if not review_id.strip() or not auto_merge or task is not None:
            raise click.UsageError("Use --review-id ID with --auto-merge and without TASK")
        ctx = click.get_current_context()
        for option in ("create_issue", "create_pr", "issue", "artifact_kind", "branch",
                       "max_iter", "no_tester", "implementer", "reviewer", "timeout", "risk_tier"):
            if ctx.get_parameter_source(option) == ParameterSource.COMMANDLINE:
                raise click.UsageError(f"--{option.replace('_', '-')} cannot be used with --review-id")
        queue, db, project = _open_run_queue(db, project, allow_cross_project, base, require_panes=False)
        return _merge_existing_review(queue, db, review_id, repo)

    if task is None:
        raise click.MissingParameter(param_hint="TASK", param_type="argument")
    try:
        return _run_loop(task, db, project, allow_cross_project, base, max_iter, no_tester,
                         branch, risk_tier, issue, artifact_kind, timeout, create_issue,
                         create_pr, repo, implementer, reviewer, auto_merge)
    except urllib.error.HTTPError as exc:
        # #772: a 409 from enqueue_* means the server already owns (or refused)
        # that successor. Stop the loop with a message, not a traceback.
        if exc.code != 409:
            raise
        try:
            detail = exc.read().decode(errors="replace")[:300]
        except Exception:  # noqa: BLE001
            detail = ""
        click.echo(f"❌ Server answered 409 Conflict to a task enqueue ({exc.url}): "
                   f"{detail or exc.reason}. Stopping the run loop; the server "
                   "owns the existing task.")


def _run_loop(task: str, db: str, project: str, allow_cross_project: bool, base: str,
              max_iter: int, no_tester: bool, branch: str, risk_tier: int | None,
              issue: int | None, artifact_kind: str | None, timeout: int,
              create_issue: bool, create_pr: bool, repo: str,
              implementer: str, reviewer: str, auto_merge: bool):
    if not task.strip():
        raise click.UsageError("task must not be empty")

    if risk_tier is None and "AGENT_CREW_DEFAULT_RISK_TIER" in os.environ:
        raw_tier = os.environ["AGENT_CREW_DEFAULT_RISK_TIER"].strip()
        if raw_tier not in {"0", "1", "2", "3"}:
            raise click.UsageError(
                "AGENT_CREW_DEFAULT_RISK_TIER must be an integer 0-3; pass --risk-tier 0-3"
            )
        risk_tier = int(raw_tier)
    if risk_tier is None:
        raise click.UsageError(
            "pass --risk-tier 0-3 or set AGENT_CREW_DEFAULT_RISK_TIER"
        )
    risk_context = {"risk_tier": risk_tier}
    issue_context = {"issue": issue} if issue is not None else {}
    artifact_context = {"artifact_kind": artifact_kind} if artifact_kind is not None else {}
    # #762: the server cwd is another repo; carry --repo on the task itself.
    repo_context = {"repo": repo} if repo else {}

    queue, db, project = _open_run_queue(db, project, allow_cross_project, base, require_panes=True)

    from agent_crew.loop import (
        DEFAULT_MAX_ITER,
        _adapter_project,
        build_feedback,
        enqueue_implement,
        wait_for_pipeline_successor,
        handle_review_result,
        INVALID_REVIEW_RESULT,
        handle_test_result,
    )
    from agent_crew import github
    import time

    if max_iter <= 0:
        max_iter = DEFAULT_MAX_ITER

    wait_timeout = float(timeout)

    # Resolve pane info for pane capture fallback
    first_pane_target = ""
    if project:
        st = _read_state(base, project)
        if st:
            pane_ids = st.get("pane_ids") or []
            session_name_st = st.get("session", "")
            if pane_ids:
                first_pane_target = pane_ids[0]
            elif session_name_st:
                first_pane_target = f"{session_name_st}:0.0"

    import urllib.request as _urllib_req

    def _auto_submit_failed(task_id: str, reason: str) -> None:
        """POST a failed result so the queue unblocks when the agent misses it."""
        if not _run_port:
            return
        payload = json.dumps({
            "task_id": task_id,
            "status": "failed",
            "summary": reason,
            "error_info": {"kind": "timeout", "reason": "wrapper_timeout"},
            "findings": [],
            "verdict": None,
            "pr_number": None,
        }).encode()
        req = _urllib_req.Request(
            f"http://127.0.0.1:{_run_port}/tasks/{task_id}/result",
            data=payload,
            headers={"Content-Type": "application/json", "X-Agent-Crew-Project": project},
            method="POST",
        )
        try:
            with _urllib_req.urlopen(req, timeout=5):
                pass
            click.echo(f"  Auto-submitted failed result for {task_id!r} to unblock queue.")
        except Exception as e:
            click.echo(f"  Auto-submit failed: {e}")

    def _wait(task_id: str):
        start_time = time.time()
        deadline = start_time + wait_timeout
        last_progress_print = start_time
        while time.time() < deadline:
            result = _retry_locked_queue_read(queue.get_result, task_id)
            if result is not None:
                return result
            now = time.time()
            if now - last_progress_print >= 10:
                click.echo(f"  Waiting... ({int(now - start_time)}s elapsed)")
                last_progress_print = now
            time.sleep(0.5)
        # #159: if the task was never picked up (still pending), stop waiting
        # without auto-failing. The task stays in queue and will be dispatched
        # when an agent becomes free. This prevents a crew run that launched
        # while all agents were busy from permanently killing the queued task.
        task_status_now = _retry_locked_queue_read(queue.get_task_status, task_id)
        if task_status_now == "pending":
            proj_hint = repr(project) if project else "(project)"
            click.echo(
                f"Task queued (ID={task_id!r}) but not picked up within "
                f"{wait_timeout:.0f}s. "
                f"Check: crew status {proj_hint}"
            )
            raise click.exceptions.Exit(0)

        # #1050: a pool-parked row never ran, so this deadline says nothing
        # about it. Leave it queued for the next open; posting a failure here
        # would spend a retry attempt and log a false wrapper_timeout.
        if task_status_now == "waiting_pool":
            click.echo(f"Task {task_id!r} parked waiting_pool; still queued. "
                       f"Check: crew status {project or '(project)'}")
            raise click.exceptions.Exit(3)

        # The dispatcher owns a running task and enforces its own hard and
        # output-idle limits. A pane-less provider has no tmux activity for
        # this wrapper to inspect, so its deadline cannot decide failure.
        if task_status_now == "in_progress":
            click.echo(
                f"  Wrapper deadline reached for {task_id!r}; server still running. "
                "Waiting for its result or terminal status."
            )
            last_progress_print = time.time()
            while True:
                result = _retry_locked_queue_read(queue.get_result, task_id)
                if result is not None:
                    return result
                task_status_now = _retry_locked_queue_read(queue.get_task_status, task_id)
                if task_status_now != "in_progress":
                    # A timeout or cancellation may have no TaskResult row.
                    result = _retry_locked_queue_read(queue.get_result, task_id)
                    if result is not None:
                        return result
                    raise click.ClickException(
                        f"task {task_id!r} ended {task_status_now or 'unknown'} "
                        "without a result; server owns the terminal state."
                    )
                now = time.time()
                if now - last_progress_print >= 60:
                    click.echo(
                        f"  Waiting for server-owned task {task_id!r} "
                        f"({int(now - start_time)}s elapsed; still in_progress)."
                    )
                    last_progress_print = now
                time.sleep(2)

        # Either the pane never showed activity again or we exhausted the
        # extension budget. Auto-submit a failure with a watchdog-shaped
        # summary so the rate-limit fallback policy reroutes to the next
        # agent in the chain instead of stranding the loop (#87).
        reason = (
            f"watchdog timeout: crew run wrapper exited after {wait_timeout}s "
            f"without a result POST for task {task_id!r}. "
            f"Auto-failed for queue cleanup."
        )
        click.echo(f"Warning: {reason}")
        _auto_submit_failed(task_id, reason)
        raise click.ClickException(
            f"task {task_id!r} timed out after {wait_timeout}s "
            f"— auto-failed for queue cleanup. "
            f"Inspect with `crew status {project}` and re-dispatch if needed."
        )

    def _run_auto_merge_pr(pr_number: int | None, repo_url: str) -> None:
        if not pr_number:
            click.echo("  Note: no PR number in results — skipping auto-merge")
            return
        if not github.check_gh_installed():
            click.echo("Warning: gh CLI not installed, skipping auto-merge")
            return
        resolved_repo = repo_url or github.get_repo()
        if not resolved_repo:
            click.echo("Warning: cannot auto-merge — repo not determined")
            return
        # Implementation runs need the targeted receipt inputs below. Delegate
        # other lineages to the shared gate for head and conformance checks.
        if (hasattr(queue, "get_eligible_task") and review_id
                and resolve_merge_lineage(queue, review_id, pr_number).kind != "implement"):
            _auto_merge_pr(
                pr_number, repo_url, queue=queue, review_id=review_id,
                impl_id=impl_id, project=project, task=task, issue=issue, db=db,
            )
            return
        decision = _conformance_gate_allows_merge(
            queue, impl_id, project=_adapter_project(queue, project),
            pr_number=pr_number, title=task.split('\n')[0][:72], task_desc=task,
            issue=issue, repo=resolved_repo, receipt_dir=os.path.join(
                os.path.dirname(os.path.abspath(db)), "conformance_receipts"))
        if isinstance(decision, ConformancePersistenceFailure):
            click.echo(f"Warning: could not record conformance gate receipt: {decision.error} "
                       f"— not merging PR #{pr_number}.")
            return
        if not decision:
            click.echo(f"  Conformance gate BLOCK — not merging PR #{pr_number}; "
                       f"task {impl_id} needs_human.")
            return
        head, reviewer_agent, approved_review_id, reason = github.independent_review_for_head(
            queue, pr_number, resolved_repo, review_id)
        if not head:
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — {reason}")
            return
        from agent_crew import script_tester
        expected, refusal, head_only = None, {}, True
        if os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) != "1":
            destination = github.receipt_destination(resolved_repo, pr_number)
            head_only = github.receipt_destination_head_only(destination)
            if destination["reason"] and not head_only:
                queue.patch_context(impl_id, {"receipt_destination": destination})
                click.echo(f"Warning: cannot auto-merge PR #{pr_number} — {destination['reason']}")
                return
            if head_only:
                # Proven outside-scope destination: pre-receipt path.
                queue.patch_context(impl_id, {"receipt_destination": destination})
                click.echo(f"  Receipt path not used for PR #{pr_number} — "
                           f"{destination['reason']}")
        if not head_only:
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(db)),
                                       "state.json")) as stream:
                    receipt_state = json.load(stream)
                receipt_base_branch = script_tester.pr_base_branch(pr_number, resolved_repo)
                if not receipt_base_branch:
                    raise ValueError("base branch unavailable")
                receipt_base, current_head = script_tester.resolve_refs(
                    os.getcwd(), base_branch=receipt_base_branch, pr_number=pr_number)
                if current_head != head:
                    raise ValueError("head_changed")
                expected = script_tester.expected_receipt(
                    os.getcwd(), receipt_base, head, receipt_state,
                    os.path.join(os.path.dirname(os.path.abspath(db)), "script_test_cache"),
                    pr_number, _adapter_project(queue, project))
            except Exception as exc:
                click.echo(f"Warning: cannot auto-merge PR #{pr_number} — receipt_inputs_unavailable: {exc}")
                return
        if not test_pass_for_head(queue, review_id, pr_number, head,
                                  expected=expected, refusal=refusal,
                                  head_only=head_only):
            reason = ("structured test PASS for reviewed head missing" if head_only
                      else refusal.get("reason") or "receipt_missing")
            if expected is not None:
                invalidation = github.defer_receipt_publication(resolved_repo, pr_number, expected)
                queue.patch_context(impl_id, {"receipt_status_invalidation": invalidation})
            queue.mark_needs_human(impl_id, reason,
                                   {"merge_test_gate": {"error": reason,
                                                         "pr_number": pr_number,
                                                         "head_sha": head}})
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — "
                       f"{reason}")
            return
        if expected is not None:
            boundary = github.receipt_boundary(resolved_repo, pr_number, expected)
            if boundary["reason"]:
                github.defer_receipt_publication(resolved_repo, pr_number, expected)
                queue.mark_needs_human(impl_id, boundary["reason"],
                                       {"merge_test_gate": {"error": boundary["reason"],
                                                            "pr_number": pr_number, **boundary}})
                click.echo(f"Warning: cannot publish or merge PR #{pr_number} — {boundary['reason']}")
                return
        if not github.publish_independent_review_status(
                resolved_repo, head, approved_review_id, reviewer_agent,
                pr_number=pr_number, expected=expected, refusal=refusal):
            click.echo(f"Warning: cannot auto-merge PR #{pr_number} — "
                       f"{refusal.get('reason') or 'independent-review status failed'}")
            return
        if _merge_held(pr_number, resolved_repo):  # #1082: re-read last
            return
        if github.merge_pr(pr_number, repo=resolved_repo, delete_branch=True,
                           **({"expected": expected, "refusal": refusal}
                              if expected is not None else {})):
            click.echo(f"  Auto-merged PR #{pr_number}.")
        else:
            click.echo(f"Warning: auto-merge failed: {refusal.get('reason') or 'gh pr merge failed'}")

    def _create_and_report_pr(branch_name: str, repo_url: str, task_desc: str) -> None:
        """Create a GitHub PR and report the result."""
        if not github.check_gh_installed():
            click.echo("Warning: gh CLI not installed, skipping PR creation")
            return
        resolved_repo = repo_url or github.get_repo()
        if not resolved_repo:
            click.echo("Warning: Could not determine repo, skipping PR creation")
            return
        existing_pr = github.pr_number_for_branch(branch_name, repo=resolved_repo)
        if existing_pr and github.pr_state(existing_pr, repo=resolved_repo) == "open":
            click.echo(f"Using existing PR #{existing_pr}: "
                       f"{github.get_pr_url(resolved_repo, existing_pr)}")
            return
        pr_number = github.create_pr(
            title=task_desc.split('\n')[0][:72],
            body=task_desc,
            branch=branch_name,
            base="main",
            repo=resolved_repo
        )
        if pr_number:
            pr_url = github.get_pr_url(resolved_repo, pr_number)
            click.echo(f"Created PR #{pr_number}: {pr_url}")
        else:
            # A parallel server/client may have opened the same branch's PR.
            existing_pr = github.pr_number_for_branch(branch_name, repo=resolved_repo)
            if existing_pr and github.pr_state(existing_pr, repo=resolved_repo) == "open":
                click.echo(f"Using existing PR #{existing_pr}: "
                           f"{github.get_pr_url(resolved_repo, existing_pr)}")
            else:
                click.echo("Warning: Failed to create GitHub PR")

    # Determine port and worktrees (available when --project is set)
    _run_port = 0
    _run_worktrees: dict = {}
    _run_role_to_agent = default_role_mapping()
    if project:
        _pstate = _read_state(base, project)
        if _pstate:
            _run_port = _pstate.get("port", 0)
            _run_worktrees = _pstate.get("worktrees", {})
            _run_role_to_agent, _ = effective_role_mapping(_pstate, project=project)
    for option, chosen in (("--implementer", implementer), ("--reviewer", reviewer)):
        pane_key = pane_provider(chosen)
        if chosen and chosen not in _run_role_to_agent.values() and not (
            chosen in _run_worktrees or (pane_key and pane_key in _run_worktrees)
        ):
            raise click.ClickException(
                f"{option} {chosen!r} has no claimable role on this server; "
                f"role map: {_run_role_to_agent}")
    if implementer and reviewer and provider_family(implementer) == provider_family(reviewer):
        raise click.ClickException("--reviewer must differ from --implementer")

    # Fast server liveness check — avoid the 70+ second task-wait timeout when
    # the server is simply not running (crashed or not yet started).
    if _run_port and not _port_listening(_run_port, timeout=5.0):
        raise click.ClickException(
            f"Server at port {_run_port} unreachable — "
            f"check crew status or run crew recover"
        )

    # Create GitHub issue if requested
    issue_number = None
    if create_issue:
        if not github.check_gh_installed():
            raise click.ClickException("gh CLI is not installed. Install it to use --create-issue.")
        repo_url = repo or github.get_repo()
        if not repo_url:
            raise click.ClickException("Could not determine repo. Use --repo to specify owner/repo.")
        issue_number = github.create_issue(
            title=task.split('\n')[0][:72],  # First line, max 72 chars
            body=task,
            repo=repo_url
        )
        if issue_number:
            click.echo(f"Created GitHub issue #{issue_number}")
        else:
            raise click.ClickException("Failed to create GitHub issue")
    if issue is None and issue_number is not None:
        issue_context = {"issue": issue_number}
    if not issue_context:
        click.echo("Warning: crew run without --issue; the task will not be linked to an issue.")

    # coordinator_managed is provenance only (§7.2). The loop adopts the
    # server's persisted successors below; this flag never decides a transition.
    # A rerun may find the first implement task still queued or executing.
    # Adopt before syncing worktrees: an in-progress worker's checkout must
    # stay intact, while a pending worker still needs the fresh base sync.
    _adopted_impl_id = None
    _adopted_impl_status = None
    if hasattr(queue, "list_tasks"):
        _run_project = _adapter_project(queue, project)
        _matches = [
            existing for existing in queue.list_tasks()
            if existing.task_type == "implement"
            and (existing.project or "") == _run_project
            and existing.status in ("pending", "in_progress")
            and existing.description == task and existing.branch == branch
            and not (isinstance(existing.context, dict)
                     and existing.context.get("prev_task_id"))
        ]
        if len(_matches) > 1:
            click.echo("Multiple in-flight implement tasks match; stopping without "
                       "enqueue: " + ", ".join(t.task_id for t in _matches))
            return
        if _matches:
            _adopted_impl_id = _matches[0].task_id
            _adopted_impl_status = _matches[0].status
            click.echo(f"(task already in flight, adopted {_adopted_impl_id})")

    # #1006: a new lineage needs current #44 authority; adopted ones already had it.
    if _adopted_impl_id is None:
        _require_run_admission(repo, issue_context.get("issue"))

    # Sync all worktrees to the task's actual base before starting (#175, #176).
    # Agents may be on stale branches from the previous run; reset them so the
    # implementer always branches off the most recent merged state.
    _sync_landed_bases: dict = {}
    if _run_worktrees and _adopted_impl_status != "in_progress":
        click.echo(f"Syncing worktrees to origin/{branch}...")
        _sync_landed_bases = _sync_worktrees_to_main(
            _run_worktrees, base_branch=branch, port=_run_port, project=project,
            role_to_agent=_run_role_to_agent)

    _CM: dict = {"coordinator_managed": True}

    declared_base = os.environ.get("AGENT_CREW_MAIN_BRANCH", "main")
    if "AGENT_CREW_MAIN_BRANCH" not in os.environ:
        for wt_path in _run_worktrees.values():
            if wt_path and os.path.isdir(wt_path):
                try:
                    resolved_base = remote_default_branch(wt_path)
                except (OSError, subprocess.TimeoutExpired):
                    resolved_base = ""
                if resolved_base:
                    declared_base = resolved_base
                    break
    implicit_main = ("AGENT_CREW_MAIN_BRANCH" not in os.environ and branch == "main" and
                     click.get_current_context().get_parameter_source("branch") == ParameterSource.DEFAULT)
    run_branch_context = {"base_branch": declared_base,
                          "crew_run_branch": branch != declared_base and not implicit_main}
    impl_context = {**_CM, **run_branch_context, **risk_context, **issue_context,
                    **artifact_context, **repo_context,
                    "sync_landed_bases": _sync_landed_bases}
    if repo:
        impl_context["repo"] = repo
    if implementer:
        impl_context["agent_override"] = implementer
        impl_context["implementer_agent"] = implementer
    if reviewer:
        impl_context["reviewer_agent"] = reviewer
    if no_tester:
        impl_context["no_tester"] = True

    impl_id = _adopted_impl_id or enqueue_implement(
        queue, task, branch, context=impl_context, port=_run_port)
    lineage_root_id = impl_id
    try:
        lineage_root_id = queue.get_task_context(impl_id).get("lineage_root_task_id") or impl_id
    except (AttributeError, KeyError):
        pass
    click.echo(f"[1/{max_iter}] Implementing... ({impl_id})")
    if _run_port and not _verify_delivery(_run_port, impl_id, timeout=15.0,
                                          project=project):
        click.echo(f"Warning: task {impl_id!r} still pending after 15s — agent pane may not have received it.")

    _loop_pr_number: int | None = None  # first PR number seen across all results
    _previous_reviewed_head = ("", "")
    _last_impl_branch = ""

    for iteration in range(1, max_iter + 1):
        impl_start = time.time()
        impl_result = _wait(impl_id)
        impl_elapsed = int(time.time() - impl_start)
        if impl_result.status != "completed":
            click.echo(
                f"[{iteration}/{max_iter}] Implement task {impl_id} ended {impl_result.status}; "
                "server owns retry/fallback/cascade. Stopping loop."
            )
            return
        _loop_pr_number = _loop_pr_number or getattr(impl_result, "pr_number", None)
        reported_branch = getattr(impl_result, "branch", "") or ""
        if run_branch_context["crew_run_branch"] and reported_branch and reported_branch != branch:
            click.echo(
                f"[{iteration}/{max_iter}] ❌ implementer reported branch {reported_branch!r} "
                f"instead of requested {branch!r}; refusing to review the wrong branch."
            )
            return
        if reported_branch:
            _last_impl_branch = reported_branch
        impl_branch = branch if run_branch_context["crew_run_branch"] else _last_impl_branch
        impl_commit = getattr(impl_result, "commit", "") or ""
        if impl_commit and (impl_branch or branch, impl_commit) == _previous_reviewed_head:
            click.echo(
                f"[{iteration}/{max_iter}] ❌ implementer changes not persisting "
                "(same commit reported twice)"
            )
            return
        click.echo(f"[{iteration}/{max_iter}] ✅ Implementation done ({impl_elapsed}s)")

        review_id = wait_for_pipeline_successor(
            queue, "review", impl_id, min(wait_timeout, 60))
        click.echo(f"[{iteration}/{max_iter}] Reviewing... ({review_id})")
        review_start = time.time()
        review_result = _wait(review_id)
        review_elapsed = int(time.time() - review_start)
        # Compare the next implementation with the branch head this review
        # was pinned to, rather than an unreviewed implementer report.
        reviewed_head = impl_commit
        try:
            reviewed_head = queue.get_task_context(review_id).get("reviewed_sha") or reviewed_head
        except (AttributeError, KeyError):
            pass
        if reviewed_head:
            _previous_reviewed_head = (impl_branch or branch, reviewed_head)

        outcome = handle_review_result(
            review_result, iteration=iteration, max_iter=max_iter,
            no_tester=True, queue=queue,
        )

        if outcome == "escalate":
            click.echo(f"[{iteration}/{max_iter}] ❌ Escalated after {max_iter} iterations.")
            return

        if outcome == "review_failed":
            click.echo(
                f"[{iteration}/{max_iter}] ❌ Review task did not run "
                f"(status={getattr(review_result, 'status', '?')}); "
                "server owns retry/fallback/cascade. Stopping loop."
            )
            return

        if outcome == INVALID_REVIEW_RESULT:
            click.echo(
                f"[{iteration}/{max_iter}] ❌ Invalid review result: explicit verdict "
                "and consistent findings required. Stopping without a fix round."
            )
            return

        if outcome == "approved":
            click.echo(f"[{iteration}/{max_iter}] ✅ Review approved ({review_elapsed}s)")
            if not no_tester:
                test_id = wait_for_pipeline_successor(
                    queue, "test", review_id, min(wait_timeout, 60))
                click.echo(f"[{iteration}/{max_iter}] Testing... ({test_id})")
                test_start = time.time()
                test_result = _wait(test_id)
                test_elapsed = int(time.time() - test_start)
                test_outcome = handle_test_result(test_result)
                _script = ((getattr(test_result, "error_info", None) or {}).get("script_test")
                           if isinstance(getattr(test_result, "error_info", None), dict) else None)
                if test_outcome in {"needs_human", "not_run"}:
                    # A provider exit or an aborted script suite did not judge
                    # the PR. Leave its test result for the coordinator gate.
                    recorded_outcome = (_script.get("outcome") if isinstance(_script, dict)
                                        else test_result.status)
                    click.echo(
                        f"[{iteration}/{max_iter}] ⏸ test stage not_run "
                        f"({recorded_outcome}): "
                        f"{test_result.summary}; PR #{_loop_pr_number or '?'} left for the "
                        "coordinator gate.")
                    return
                if test_outcome == "passed":
                    _loop_pr_number = _loop_pr_number or getattr(test_result, "pr_number", None)
                    click.echo(f"[{iteration}/{max_iter}] ✅ Tests passed ({test_elapsed}s). Loop complete.")
                    # Create PR if requested
                    if create_pr:
                        _create_and_report_pr(branch, repo, task)
                    if auto_merge:
                        _run_auto_merge_pr(_loop_pr_number, repo)
                    if _run_worktrees:
                        _sync_worktrees_to_main(
                            _run_worktrees, base_branch=branch,
                            port=_run_port, project=project,
                            role_to_agent=_run_role_to_agent)  # #166
                    return
                else:
                    click.echo(f"[{iteration}/{max_iter}] ❌ Tests {test_outcome} ({test_elapsed}s). Re-implementing.")
                    retry_bases = _sync_worktrees_to_main(
                        _run_worktrees, base_branch=impl_branch or branch,
                        port=_run_port, project=project,
                        role_to_agent=_run_role_to_agent) if _run_worktrees else {}
                    retry_context = {**impl_context, **risk_context,
                                     "retry": True, "sync_landed_bases": retry_bases,
                                     "prev_task_id": test_id,
                                     "lineage_root_task_id": lineage_root_id}
                    try:
                        retry_context["fix_round"] = (queue.get_task_context(test_id)
                                                      .get("fix_round") or 0)
                    except (AttributeError, KeyError):
                        pass
                    impl_id = enqueue_implement(queue, task, impl_branch or branch,
                                                context=retry_context, port=_run_port)
                    continue
            else:
                click.echo(f"[{iteration}/{max_iter}] ✅ Loop complete ({review_elapsed}s, no tester).")
                # Create PR if requested
                if create_pr:
                    _create_and_report_pr(branch, repo, task)
                if auto_merge:
                    _run_auto_merge_pr(_loop_pr_number, repo)
                if _run_worktrees:
                    _sync_worktrees_to_main(
                        _run_worktrees, base_branch=branch,
                        port=_run_port, project=project,
                        role_to_agent=_run_role_to_agent)  # #166
            return

        # request_changes: re-implement with feedback
        click.echo(f"[{iteration}/{max_iter}] 🔄 Changes requested ({review_elapsed}s). Re-implementing.")
        # The result POST has completed the server cascade before _wait returns.
        # Reuse its fix by lineage, including when it has already started. In
        # standalone DB mode the same bounded cascade creates it here. Never
        # mint an unrelated implement id for the same review verdict.
        if not hasattr(queue, "list_tasks"):
            # Legacy in-memory queue adapters used by the CLI loop tests have
            # no persisted lineage to adopt. The production TaskQueue does.
            feedback = build_feedback(review_result)
            retry_bases = _sync_worktrees_to_main(
                _run_worktrees, base_branch=impl_branch or branch,
                port=_run_port, project=project,
                role_to_agent=_run_role_to_agent) if _run_worktrees else {}
            retry_context = {**_CM, **run_branch_context, **risk_context, **issue_context,
                             **artifact_context, **repo_context,
                             "feedback": feedback,
                             "sync_landed_bases": retry_bases}
            if implementer:
                retry_context["agent_override"] = implementer
            impl_id = enqueue_implement(queue, task, impl_branch or branch,
                                        context=retry_context, port=_run_port)
            continue
        _impl_agent = implementer or _run_role_to_agent.get("implementer", "")
        fixes = _await_review_fix(
            queue, review_id, repo=repo,
            repo_cwd=_run_worktrees.get(_impl_agent, "") if _run_worktrees else "")
        if len(fixes) != 1:
            click.echo(f"[{iteration}/{max_iter}] ❌ Expected one actionable fix for {review_id}; found {len(fixes)}. Stopping.")
            return
        impl_id = fixes[0].task_id

    click.echo(f"❌ Max iterations ({max_iter}) reached without approval.")


# ---------------------------------------------------------------------------
# GitHub Discussion helpers (used by `discuss --github-discussion`)
# ---------------------------------------------------------------------------

def _parse_gh_discussion_url(url: str) -> tuple[str, str, int]:
    """Parse https://github.com/OWNER/REPO/discussions/NNN → (owner, repo, number)."""
    import re
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/discussions/(\d+)", url.strip())
    if not m:
        raise click.UsageError(f"Invalid GitHub discussion URL: {url!r}")
    return m.group(1), m.group(2), int(m.group(3))


def _gh_discussion_node_id(owner: str, repo: str, number: int) -> str:
    """Return the GraphQL node ID of a GitHub Discussion."""
    import subprocess, json
    query = (
        f'query {{ repository(owner:"{owner}", name:"{repo}") '
        f'{{ discussion(number:{number}) {{ id }} }} }}'
    )
    r = subprocess.run(
        ["gh", "api", "graphql", "-f", f"query={query}"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(r.stdout)
    return data["data"]["repository"]["discussion"]["id"]


def _post_gh_discussion_comment(node_id: str, body: str) -> str:
    """Post a comment to a GitHub Discussion and return the new comment ID."""
    import subprocess, json
    mutation = (
        f'mutation {{ addDiscussionComment(input:{{discussionId:"{node_id}", '
        f"body:{json.dumps(body)}}}) {{ comment {{ id }} }} }}"
    )
    r = subprocess.run(
        ["gh", "api", "graphql", "-f", f"query={mutation}"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(r.stdout)
    return data["data"]["addDiscussionComment"]["comment"]["id"]



_POST_TO_RE = re.compile(r"^(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#)?(?P<num>[1-9][0-9]*)$")


def _parse_post_to(value: str) -> tuple[str, int]:
    """Parse `--post-to` as `N` or `OWNER/REPO#N` (#997) -> (repo, issue).

    Empty input means "do not post" and returns ("", 0). A bare number leaves
    `repo` empty so the caller resolves it from the project's own checkout.
    """
    raw = (value or "").strip()
    if not raw:
        return "", 0
    match = _POST_TO_RE.match(raw)
    if match is None:
        raise click.UsageError(
            f"--post-to must be an issue number or OWNER/REPO#N, got {raw!r}")
    return match.group("repo") or "", int(match.group("num"))


def _discuss_post_repo(project: str, project_state: dict | None) -> str:
    """Resolve the GitHub repo `--post-to` should target from PROJECT's own
    registered checkouts (#997).

    `get_repo()` without `cwd` reads the caller's working directory, which for
    a cross-project `crew discuss` is a different repository: on 2026-11-05
    an apify-forge synthesis landed on alfred#150. So the repo comes from the
    project's `state.json` worktrees (then `repo_path`), and never from cwd.
    Raises ClickException when nothing resolves, so the caller aborts before
    spending any provider call on a discussion it cannot deliver.
    """
    from agent_crew.github import get_repo

    state = project_state if isinstance(project_state, dict) else {}
    candidates: list[str] = []
    worktrees = state.get("worktrees")
    if isinstance(worktrees, dict):
        candidates.extend(path for path in worktrees.values() if isinstance(path, str) and path)
    repo_path = state.get("repo_path")
    if isinstance(repo_path, str) and repo_path:
        candidates.append(repo_path)
    for path in candidates:
        if not os.path.isdir(path):
            continue
        repo = get_repo(cwd=path)
        if repo:
            return repo
    raise click.ClickException(
        f"--post-to: cannot resolve the GitHub repo for project {project!r} from its "
        f"registered worktrees ({', '.join(candidates) or 'none registered'}). "
        "Refusing to fall back to the current directory's repo; run `crew setup` "
        "for the project or pass --post-to OWNER/REPO#N."
    )

@crew.command()
@click.argument("topic")
@click.option("--agents", default="",
              help="Comma-separated agent names (claude/codex/gemini). "
                   "Defaults to the project's installed agents, or "
                   f"{_DEFAULT_AGENTS!r} if --db is used standalone.")
@click.option("--perspectives", default="",
              help="Comma-separated panel perspectives (analyst/critic/advocate/risk). "
                   "Assigned to agents by position; cycles if fewer than agents. "
                   "Defaults to analyst,critic,advocate,risk.")
@click.option("--rounds", default=1, type=int, show_default=True, help="Number of discussion rounds")
@click.option("--then-run", is_flag=True, help="Trigger code-review loop after synthesis")
@click.option("--risk-tier", type=click.IntRange(0, 3), default=None,
              help="Root risk tier 0-3 (or AGENT_CREW_DEFAULT_RISK_TIER)")
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--allow-cross-project", is_flag=True, help="Allow targeting a different cwd project")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--output", default="synthesis.md", show_default=True, help="Path to write synthesis")
@click.option("--branch", default="main", show_default=True)
@click.option("--timeout", default=300, type=int, show_default=True, help="Task wait timeout in seconds")
@click.option("--nowait", is_flag=True,
              help="Enqueue panel tasks and return immediately. Track progress via `crew status`.")
@click.option("--github-discussion", default="",
              help="Post each agent opinion as a GitHub Discussion comment "
                   "(https://github.com/OWNER/REPO/discussions/NNN). "
                   "Each comment is prefixed with [agent: NAME].")
@click.option("--post-to", default="", metavar="ISSUE",
              help="Post the final synthesis as a comment on this GitHub issue "
                   "once the discussion completes (#219). Either a bare number, "
                   "resolved against the --project's registered worktree repo "
                   "(never the caller's cwd, #997), or OWNER/REPO#N. No effect with "
                   "--nowait, since there's no synthesis yet when that returns.")
def discuss(topic: str, agents: str, perspectives: str, rounds: int, risk_tier: int | None,
            then_run: bool,
            db: str, project: str, allow_cross_project: bool, base: str, output: str, branch: str,
            timeout: int, nowait: bool, github_discussion: str, post_to: str):
    """Start a panel discussion on TOPIC. TOPIC must not be empty."""
    if not topic.strip():
        raise click.UsageError("topic must not be empty")
    post_to_repo, post_to_issue = _parse_post_to(post_to)
    if risk_tier is None:
        raw_tier = os.getenv("AGENT_CREW_DEFAULT_RISK_TIER", "").strip()
        if raw_tier not in {"0", "1", "2", "3"}:
            raise click.UsageError("pass --risk-tier 0-3 or set AGENT_CREW_DEFAULT_RISK_TIER")
        risk_tier = int(raw_tier)

    project_state = None
    if not db:
        project = _select_project(base, project, allow_cross_project)
        project_state = _read_state(base, project)
        if project_state is None:
            raise click.ClickException(f"project {project!r} not found in {os.path.expanduser(base)}/")
        db = project_state["db"]

    from agent_crew.discussion import (
        DEFAULT_PERSPECTIVES, DISCUSS_NO_DECISION, assign_perspectives, build_synthesis,
        enqueue_panel_tasks,
    )
    from agent_crew.loop import enqueue_implement
    import time

    # Agents default: project's installed agents (from state) in project mode,
    # or the global default (codex,claude) in standalone mode.
    if agents.strip():
        agent_list = [a.strip() for a in agents.split(",") if a.strip()]
    elif project_state and project_state.get("agents"):
        agent_list = [a for a in project_state["agents"] if not is_gemini_family(a)]
    else:
        agent_list = [a.strip() for a in _DEFAULT_AGENTS.split(",") if a.strip()]

    # In project mode, refuse agent names that the server can't push to —
    # pane_map is the source of truth. Silent skip here previously left
    # tasks queued forever (the analyst/critic/advocate misfire).
    if project_state:
        pane_map = project_state.get("pane_map") or {}
        unknown = [a for a in agent_list if a not in pane_map and pane_provider(a) not in pane_map]
        if unknown:
            known = sorted(
                k for k in pane_map.keys()
                if k not in ("implementer", "reviewer", "tester")
            )
            raise click.ClickException(
                f"agent(s) {unknown} not found in project pane_map. "
                f"Known agents: {known}. "
                f"Note: analyst/critic/advocate are *perspectives* — pass them via "
                f"--perspectives, not --agents."
            )

    if perspectives.strip():
        perspective_pool = [p.strip() for p in perspectives.split(",") if p.strip()]
    else:
        perspective_pool = DEFAULT_PERSPECTIVES

    # Auto-detect branch from CWD when the user didn't specify one explicitly.
    # This prevents discuss tasks from always syncing to origin/main when the
    # relevant files live on a feature branch that's checked out in the caller's
    # working directory.
    if branch == "main":
        try:
            _detected = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            if _detected and _detected not in ("", "HEAD", "main"):
                branch = _detected
        except Exception:
            pass

    if project:
        _identity_state = project_state or _read_state(base, project)
        _identity_port = (_identity_state or {}).get("port")
        if _identity_port:
            _verify_project_server(_identity_port, project)

    queue = _writable_queue(db, base=base, project=project)
    perspectives_map = assign_perspectives(agent_list, perspectives=perspective_pool)

    _run_port = 0
    _pane_map = {}
    _session_name = ""
    if project:
        _pstate = _read_state(base, project)
        if _pstate:
            _run_port = _pstate.get("port", 0)
            _pane_map = _pstate.get("pane_map", {})
            _session_name = _pstate.get("session", "")

    wait_timeout = float(timeout)

    def _wait_all(task_ids: list[str], timeout: float = 0.0) -> tuple[dict, list[str]]:
        """Wait for all results and report the tasks still pending at the deadline."""
        effective_timeout = timeout if timeout > 0 else wait_timeout
        deadline = time.time() + effective_timeout
        done: dict = {}
        while time.time() < deadline:
            for tid in task_ids:
                if tid not in done:
                    result = queue.get_result(tid)
                    if result is not None:
                        done[tid] = result
            if len(done) == len(task_ids):
                return done, []
            time.sleep(0.1)
        return done, [tid for tid in task_ids if tid not in done]

    if nowait:
        # Fire-and-forget: enqueue round 1 only, emit task_ids, exit.
        context: dict = {"round": 1, "risk_tier": risk_tier}
        if github_discussion:
            context["github_discussion"] = github_discussion
        task_ids = enqueue_panel_tasks(
            queue, agent_list, topic, context,
            port=_run_port, perspectives=perspectives_map,
            branch=branch, project=project,
        )
        click.echo(f"Discussion queued ({len(task_ids)} tasks). Track via `crew status`:")
        for agent, tid in zip(agent_list, task_ids):
            click.echo(f"  {agent} ({perspectives_map[agent]}): {tid}")
        return

    # #997: pin the --post-to repo before any panel task is enqueued. With
    # --project this is the project's own checkout, never the caller's cwd;
    # an unresolvable repo aborts here, before a provider call is spent.
    if post_to_issue and not post_to_repo and project:
        post_to_repo = _discuss_post_repo(project, project_state or _read_state(base, project))

    # GitHub Discussion setup — resolve node ID once before the rounds loop.
    _gh_node_id: str = ""
    if github_discussion:
        try:
            _gh_owner, _gh_repo, _gh_num = _parse_gh_discussion_url(github_discussion)
            _gh_node_id = _gh_discussion_node_id(_gh_owner, _gh_repo, _gh_num)
            click.echo(f"GitHub Discussion: {github_discussion} (node={_gh_node_id})")
        except Exception as e:
            raise click.ClickException(f"Failed to resolve GitHub discussion: {e}") from e

    # Sync worktrees to latest origin/main before discussion (#175).
    # Agents may be on stale branches; reset them so analysis is based on
    # current code rather than a snapshot from crew setup time.
    _discuss_worktrees = project_state.get("worktrees", {}) if project_state else {}
    if _discuss_worktrees:
        click.echo("Syncing worktrees to origin/main...")
        _discuss_sync_bases = _sync_worktrees_to_main(
            _discuss_worktrees, port=_run_port, project=project,
            role_to_agent=effective_role_mapping(project_state, project=project)[0])

    prior_synthesis = ""
    final_synthesis = ""
    partial_hit = False
    missing_by_round: dict = {}

    for round_num in range(1, rounds + 1):
        context = {"round": round_num, "risk_tier": risk_tier,
                   "sync_landed_bases": _discuss_sync_bases if _discuss_worktrees else {}}
        if round_num > 1 and prior_synthesis:
            context["prior_synthesis"] = prior_synthesis
        if github_discussion:
            context["github_discussion"] = github_discussion

        task_ids = enqueue_panel_tasks(
            queue, agent_list, topic, context,
            port=_run_port, perspectives=perspectives_map,
            branch=branch, project=project,
        )
        results_map, missing = _wait_all(task_ids)

        if missing:
            partial_hit = True
            missing_by_round[round_num] = missing
        # Build synthesis from whoever completed. If nobody completed, skip
        # this round's synthesis entirely rather than writing an empty file.
        panel_results = []
        for agent, tid in zip(agent_list, task_ids):
            r = results_map.get(tid)
            if r is None:
                continue
            panel_results.append({
                "agent": agent,
                "perspective": perspectives_map[agent],
                "summary": r.summary,
            })

        if not panel_results:
            break

        # Post each agent's opinion as a GitHub Discussion comment.
        if _gh_node_id:
            for pr in panel_results:
                round_tag = f" (round {round_num})" if rounds > 1 else ""
                body = f"[agent: {pr['agent']}]{round_tag}\n\n{pr['summary']}"
                try:
                    comment_id = _post_gh_discussion_comment(_gh_node_id, body)
                    click.echo(f"  GitHub comment posted: {pr['agent']} → {comment_id}")
                except Exception as e:
                    click.echo(f"  WARNING: failed to post GitHub comment for {pr['agent']}: {e}", err=True)

        # #997: no synthesizer step exists yet, so say so. The sections below
        # hold panel opinions only; a decision nobody made must not be posted.
        synthesis_label = (
            f"Round {round_num} synthesis."
            if not missing
            else f"Round {round_num} PARTIAL synthesis ({len(panel_results)}/{len(task_ids)} agents; "
                 f"missing task_ids: {', '.join(missing)})."
        ) + " No synthesizer ran; the panel opinions above are the complete output."
        final_synthesis = build_synthesis(
            panel_results,
            topic=topic,
            synthesis=synthesis_label,
            decision=DISCUSS_NO_DECISION if not missing
            else DISCUSS_NO_DECISION + " Review the partial panel before deciding.",
        )
        prior_synthesis = final_synthesis

        # If round N timed out, don't enqueue round N+1 — the next round should
        # have the full prior synthesis as context, not a half-baked one.
        if missing:
            break

    if final_synthesis:
        with open(output, "w") as f:
            f.write(final_synthesis)

        if post_to_issue:
            from agent_crew.github import post_discussion_comment
            target = f"{post_to_repo}#{post_to_issue}" if post_to_repo else f"#{post_to_issue}"
            if post_discussion_comment(post_to_issue, topic, final_synthesis,
                                       repo=post_to_repo or None):
                click.echo(f"Synthesis posted to issue {target}")
            else:
                click.echo(
                    f"Warning: failed to post synthesis to issue {target} "
                    f"(gh not installed, no repo detected, or the gh call failed) "
                    f"— synthesis is still in {output}",
                    err=True,
                )

    if partial_hit:
        click.echo(
            f"Discussion TIMED OUT after {wait_timeout:.0f}s — partial synthesis written to {output}.",
            err=True,
        )
        for round_num, missing in missing_by_round.items():
            click.echo(f"  round {round_num} missing: {', '.join(missing)}", err=True)
        click.echo(
            "Agents may still be working. Check `crew status` and re-run discuss once they finish "
            "(or raise --timeout).",
            err=True,
        )
        # Non-zero exit signals partial success to scripts; synthesis file still usable.
        raise click.exceptions.Exit(2)

    click.echo(f"Discussion complete. Synthesis written to {output}")

    if then_run:
        from agent_crew.loop import (
            DEFAULT_MAX_ITER,
            build_feedback,
            wait_for_pipeline_successor,
            handle_review_result,
            INVALID_REVIEW_RESULT,
        )

        max_iter = DEFAULT_MAX_ITER
        impl_id = enqueue_implement(queue, topic, branch,
                                    context={"risk_tier": risk_tier}, port=_run_port)
        click.echo(f"Code-review loop started: {impl_id}")

        for iteration in range(1, max_iter + 1):
            _wait_result = None
            deadline = time.time() + wait_timeout
            while time.time() < deadline:
                _wait_result = queue.get_result(impl_id)
                if _wait_result is not None:
                    break
                time.sleep(0.1)
            if _wait_result is None:
                raise click.ClickException(f"task {impl_id!r} timed out after {wait_timeout}s")
            if _wait_result.status != "completed":
                click.echo(
                    f"Implement task {impl_id} ended {_wait_result.status}; "
                    "server owns retry/fallback/cascade. Stopping loop.")
                return

            review_id = wait_for_pipeline_successor(
                queue, "review", impl_id, min(wait_timeout, 60))
            review_result = None
            deadline = time.time() + wait_timeout
            while time.time() < deadline:
                review_result = queue.get_result(review_id)
                if review_result is not None:
                    break
                time.sleep(0.1)
            if review_result is None:
                raise click.ClickException(f"task {review_id!r} timed out after {wait_timeout}s")
            outcome = handle_review_result(
                review_result, iteration=iteration, max_iter=max_iter,
                no_tester=True, queue=queue,
            )
            if outcome == "escalate":
                click.echo(f"Escalated after {max_iter} iterations.")
                return
            if outcome == "approved":
                click.echo("Loop complete: approved.")
                return

            # #301/#302: retries exhausted and it still never ran.
            if outcome == "review_failed":
                click.echo(
                    "Review task did not run "
                    f"(status={getattr(review_result, 'status', '?')}); "
                    "server owns retry/fallback/cascade. Stopping loop."
                )
                return

            if outcome == INVALID_REVIEW_RESULT:
                click.echo(
                    "Invalid review result: explicit verdict and consistent findings "
                    "required. Stopping without a fix round."
                )
                return

            feedback = build_feedback(review_result)
            impl_id = enqueue_implement(queue, topic, branch,
                                        context={"feedback": feedback, "risk_tier": risk_tier},
                                        port=_run_port)

        click.echo(f"Max iterations ({max_iter}) reached without approval.")


@crew.command()
@click.option("--repo", required=True, help="GitHub repo (owner/name)")
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--branch", default="main", show_default=True)
@click.option("--no-confirm", is_flag=True, help="Skip approval gate, enqueue task immediately")
@click.option("--merge-history", default="none", show_default=True, help="Recent merge history text")
@click.option("--watch", is_flag=True,
              help="Run as an unattended manager: keep polling the repo, claim "
                   "actionable issues and enqueue them (#224).")
@click.option("--interval", default="5m", show_default=True,
              help="Watch poll interval (e.g. 30s, 5m, 1h). Bounded to 10s-1h.")
@click.option("--max-cycles", default=0, type=int,
              help="Watch: stop after N cycles (0 = run until interrupted)")
@click.option("--max-claims", default=1, type=int, show_default=True,
              help="Watch: max issues claimed per cycle")
@click.option("--max-attempts", default=3, type=int, show_default=True,
              help="Watch: give up on an issue after N failed claim attempts")
def triage(repo: str, db: str, project: str, base: str, branch: str,
           no_confirm: bool, merge_history: str, watch: bool, interval: str,
           max_cycles: int, max_claims: int, max_attempts: int):
    """Triage GitHub issues and select the next task.

    Without --watch this is the original one-shot behaviour, unchanged.
    With --watch it becomes the recommended unattended-manager mode (#224):
    poll the repo, atomically claim actionable issues, and enqueue them into
    the existing task queue. Workers stay push-driven either way.
    """
    if not db:
        if not project:
            raise click.ClickException("--db or --project is required")
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]

    from agent_crew import triage as triage_module

    # Validate --repo matches the project's git origin to prevent cross-project enqueue.
    if project:
        try:
            project_path = setup_module.resolve_project_path(project)
        except RuntimeError:
            project_path = ""
        if project_path:
            ok, err_msg = triage_module.validate_repo_origin(repo, project_path)
            if not ok:
                raise click.ClickException(err_msg)

    queue = _writable_queue(db, base=base, project=project)

    if watch:
        # #224: unattended manager mode. Distinct from the LLM-pick path below —
        # selection here is a deterministic policy, and every claim goes through
        # the ledger so restarts and a second manager cannot double-enqueue.
        from agent_crew import watch as watch_module

        seconds = _parse_interval(interval)
        ledger = watch_module.ClaimLedger(db)
        click.echo(
            f"Watching {repo} every {watch_module.clamp_interval(seconds):.0f}s "
            f"(max {max_claims} claim(s)/cycle). Ctrl-C to stop."
        )

        def _on_cycle(cycle: int, result: dict, delay: float) -> None:
            # Recovery is reported first and separately — an operator seeing
            # "recovered" repeatedly is looking at a watcher that keeps dying,
            # which the enqueue counts alone would hide.
            for number in result.get("reconciled_resumed", []):
                click.echo(f"[cycle {cycle}] recovered #{number} "
                           f"(task already existed, adopted)")
            for number in result.get("reconciled_released", []):
                click.echo(f"[cycle {cycle}] recovered #{number} "
                           f"(stale claim released for retry)")
            for number in result.get("reconciled_labels", []):
                click.echo(f"[cycle {cycle}] recovered #{number} "
                           f"(cleared stale claim label)")
            if result["error"]:
                click.echo(f"[cycle {cycle}] github error: {result['error']} "
                           f"- backing off {delay:.0f}s")
            elif result["enqueued"]:
                for number in result["enqueued"]:
                    click.echo(f"[cycle {cycle}] claimed + enqueued #{number}")
            elif result["released"]:
                for number in result["released"]:
                    click.echo(f"[cycle {cycle}] released #{number} (claim failed)")
            else:
                click.echo(f"[cycle {cycle}] no actionable issues")

        try:
            totals = watch_module.watch(
                queue=queue, ledger=ledger, repo=repo, branch=branch,
                project=project, interval=seconds, max_cycles=max_cycles,
                max_claims=max_claims, max_attempts=max_attempts,
                on_cycle=_on_cycle,
            )
        except KeyboardInterrupt:
            click.echo("Stopped.")
            return
        click.echo(
            f"Done: {totals['cycles']} cycle(s), "
            f"{len(totals['enqueued'])} enqueued, {totals['errors']} error(s)."
        )
        return

    def _agent_fn(prompt: str) -> str:
        import re
        # Pick the first issue listed in the prompt without re-fetching from GitHub.
        # build_prompt produces lines like: "- #42: Add OAuth login (labels: enhancement)"
        m = re.search(r"- #(\d+): (.+?) \(labels:", prompt)
        if not m:
            return ""
        return f"ISSUE: {m.group(1)}\nDESCRIPTION: {m.group(2).strip()}"

    if no_confirm:
        # Skip gate: fetch → filter → pick → enqueue directly
        raw = triage_module.fetch_issues_from_gh(repo)
        issues = triage_module.parse_issues(raw)
        filtered = triage_module.filter_processed(issues)
        for issue in filtered:
            if issue.get("dependency_unknown"):
                click.echo(f"Issue #{issue['number']}: dependency_unknown")
        filtered = triage_module.filter_blocked(
            filtered, triage_module.fetch_closed_issue_numbers(repo)
        )
        prompt = triage_module.build_prompt(filtered, merge_history)
        if prompt is None:
            click.echo("No issues to triage.")
            return
        response_text = _agent_fn(prompt)
        parsed = triage_module.parse_response(response_text)
        if parsed is None:
            click.echo("No issues to triage.")
            return
        pseudo_result = {"parsed": parsed, "branch": branch}
        task_id = triage_module.enqueue_task(queue, pseudo_result)
        click.echo(f"Task enqueued: {task_id}")
    else:
        result = triage_module.run(queue, repo, _agent_fn, branch=branch, merge_history=merge_history)
        if result is None:
            click.echo("No issues to triage.")
            return
        click.echo(f"Gate created: {result['gate_id']}")
        click.echo(f"Issue #{result['parsed']['issue']}: {result['parsed']['description']}")


@crew.command()
@click.option("--repo", default="", help="GitHub repo (owner/name); omit for all")
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--release", "release_issue", default=0, type=int,
              help="Hand issue N back to the pool (resets its attempt budget)")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON")
def claims(repo: str, db: str, project: str, base: str, release_issue: int,
           as_json: bool):
    """Inspect or release watch-mode issue claims (#224).

    A task that fails terminally leaves its claim in `enqueued`, and the
    watcher will not re-take it — that is what prevents an infinite re-run
    loop. This is where you see that and undo it deliberately.
    """
    if not db:
        if not project:
            raise click.ClickException("--db or --project is required")
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]

    from agent_crew import watch as watch_module

    ledger = watch_module.ClaimLedger(db)

    if release_issue:
        if not repo:
            raise click.ClickException("--repo is required with --release")
        if not ledger.force_release(repo, release_issue):
            click.echo(f"No claim found for {repo}#{release_issue}.")
            return
        click.echo(f"Released {repo}#{release_issue}.")
        # ⛔The ledger alone is not enough. `select_candidates` skips any issue
        #   still carrying the claim label, so releasing without clearing it
        #   leaves the issue retryable on paper and invisible in practice —
        #   exactly the state this command exists to undo.
        try:
            cleared = watch_module.GhCli().remove_label(
                repo, release_issue, watch_module.CLAIM_LABEL)
        except Exception as exc:  # noqa: BLE001
            cleared, exc_text = False, f" ({exc})"
        else:
            exc_text = ""
        if cleared:
            click.echo(f"Cleared the {watch_module.CLAIM_LABEL} label.")
        else:
            click.echo(
                f"WARNING: could not clear the {watch_module.CLAIM_LABEL} "
                f"label{exc_text} — the issue stays hidden from discovery "
                f"until it is gone. A watch cycle will retry automatically."
            )
        return

    rows = ledger.list_claims(repo)
    if as_json:
        click.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        click.echo("No claims.")
        return
    for row in rows:
        extra = f" ({row['reason']})" if row["reason"] else ""
        click.echo(
            f"{row['repo']}#{row['issue_number']:<6} {row['state']:<10} "
            f"attempts={row['attempts']} task={row['task_id'] or '-'}{extra}"
        )


@crew.command()
@click.option("--repo", required=True, help="GitHub repo (owner/name)")
@click.option("--db", default="", help="SQLite DB path (standalone)")
@click.option("--project", default="", help="Project name (reads DB from state)")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--branch", default="main", show_default=True)
@click.option("--interval", default="60s", show_default=True, help="Poll interval (e.g. 10s, 1m)")
@click.option("--cycles", default=0, type=int, help="Max cycles (0 = run forever)")
@click.option("--merge-history", default="none", show_default=True)
def poll(repo: str, db: str, project: str, base: str, branch: str,
         interval: str, cycles: int, merge_history: str):
    """Continuously triage issues on a schedule."""
    if not db:
        if not project:
            raise click.ClickException("--db or --project is required")
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]

    import re
    import time as _time

    m = re.fullmatch(r"(\d+)(s|m|h)?", interval.strip())
    if not m:
        raise click.ClickException(f"Invalid interval: {interval!r}. Use e.g. '30s', '2m'.")
    value = int(m.group(1))
    unit = m.group(2) or "s"
    seconds = value * {"s": 1, "m": 60, "h": 3600}[unit]

    from agent_crew import triage as triage_module

    queue = _writable_queue(db, base=base, project=project)

    def _agent_fn(prompt: str) -> str:
        import re
        m = re.search(r"- #(\d+): (.+?) \(labels:", prompt)
        if not m:
            return ""
        return f"ISSUE: {m.group(1)}\nDESCRIPTION: {m.group(2).strip()}"

    cycle = 0
    while True:
        cycle += 1
        result = triage_module.run(queue, repo, _agent_fn, branch=branch, merge_history=merge_history)
        if result is None:
            click.echo(f"[cycle {cycle}] No issues to triage.")
        else:
            click.echo(f"[cycle {cycle}] Gate created: {result['gate_id']}")

        if cycles and cycle >= cycles:
            break
        _time.sleep(seconds)


@crew.command()
@click.argument("task_type", type=click.Choice(["implement", "review", "test"]))
@click.argument("description")
@click.option("--project", default="", help="Project name (reads DB/port from state)")
@click.option("--db", default="", help="SQLite DB path (standalone, no project)")
@click.option("--base", default=_DEFAULT_BASE, show_default=True)
@click.option("--branch", default="main", show_default=True,
              help="Git branch the task targets")
@click.option("--pr", "pr_number", default=0, type=int,
              help="PR number for an operator-created review/test task")
@click.option("--reviewed-sha", default="",
              help="Full PR head SHA required for an operator-created review/test task")
@click.option("--artifact-kind", type=click.Choice(ARTIFACT_KINDS), default=None,
              help="Declare the task's completion artifact contract (for example, report).")
@click.option("--prev-task-id", default="",
              help="Task id this one depends on (typically the impl task id "
                   "for review, or the review id for test).")
@click.option("--risk-tier", type=click.IntRange(0, 3), default=None,
              help="Root risk tier 0-3 (or AGENT_CREW_DEFAULT_RISK_TIER)")
@click.option("--priority", type=int, help="Pin priority (defaults to inherited priority or 3).")
@click.option("--task-id", default="",
              help="Override task_id (default: <type>-<random8hex>)")
def enqueue(task_type: str, description: str, project: str, db: str, base: str,
            branch: str, pr_number: int, reviewed_sha: str,
            artifact_kind: str | None, risk_tier: int | None,
            prev_task_id: str, priority: int | None,
            task_id: str):
    """Enqueue a single TASK_TYPE task without entering the loop.

    Pipeline successors are created from worker results by the coordinator.
    Operators may create a review or test task only with a PR and full head SHA.

    Examples:

        crew enqueue review "Review PR #1666" --project alpha_engine \\
            --branch agent/claude-cli/1665-feature --pr 1666 \\
            --reviewed-sha <full-head-sha> \\
            --prev-task-id impl-abcd1234 --risk-tier 1

        crew enqueue test "Verify PR #1666" --project alpha_engine \\
            --branch agent/claude-cli/1665-feature --pr 1666 \\
            --reviewed-sha <full-head-sha> --prev-task-id review-... --risk-tier 1
    """
    import uuid as _uuid
    import urllib.error as _urllib_err
    import urllib.request as _urllib_req

    if not db:
        if not project:
            raise click.ClickException("--db or --project is required")
        state = _read_state(base, project)
        if state is None:
            raise click.ClickException(f"project {project!r} not found")
        db = state["db"]
        port = state.get("port", 0)
    else:
        port = 0

    if not task_id:
        task_id = f"{task_type[:9]}-{_uuid.uuid4().hex[:8]}"

    context: dict = {}
    if risk_tier is not None:
        context["risk_tier"] = risk_tier
    if prev_task_id:
        context["prev_task_id"] = prev_task_id
        from agent_crew.queue import TaskQueue
        lineage_queue = TaskQueue(db, read_only=True)
        parent = lineage_queue.get_task(prev_task_id)
        if parent is None:
            raise click.UsageError(f"parent task {prev_task_id!r} not found")
        seen = set()
        while parent and parent.task_id not in seen:
            seen.add(parent.task_id)
            parent_ctx = parent.context if isinstance(parent.context, dict) else {}
            previous = parent_ctx.get("prev_task_id")
            if not isinstance(previous, str) or not previous:
                break
            ancestor = lineage_queue.get_task(previous)
            if ancestor is None:
                break
            parent = ancestor
        root_ctx = parent.context if isinstance(parent.context, dict) else {}
        root_tier = root_ctx.get("risk_tier")
        if isinstance(root_tier, bool) or not isinstance(root_tier, int) or not 0 <= root_tier <= 3:
            raise click.UsageError(
                f"parent lineage lacks --risk-tier; provide a declared root before enqueueing {task_type}")
        if risk_tier is not None and risk_tier != root_tier:
            raise click.UsageError("successor --risk-tier must equal the root risk tier")
        risk_tier = root_tier
        context["risk_tier"] = root_tier
        if isinstance(root_ctx.get("risk_declaration"), dict):
            context["risk_declaration"] = root_ctx["risk_declaration"]
    else:
        if risk_tier is None:
            raw_tier = os.getenv("AGENT_CREW_DEFAULT_RISK_TIER", "").strip()
            if raw_tier not in {"0", "1", "2", "3"}:
                raise click.UsageError("pass --risk-tier 0-3 or set AGENT_CREW_DEFAULT_RISK_TIER")
            risk_tier = int(raw_tier)
    if risk_tier is not None:
        context["risk_tier"] = risk_tier
    if task_type in {"review", "test"}:
        if pr_number <= 0 or not re.fullmatch(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", reviewed_sha):
            raise click.UsageError("review/test requires --pr and --reviewed-sha (full head SHA)")
    elif reviewed_sha:
        raise click.UsageError("--reviewed-sha applies only to review/test tasks")
    if pr_number:
        context["pr_number"] = pr_number
    if reviewed_sha:
        context["reviewed_sha"] = reviewed_sha
    if artifact_kind is not None:
        context["artifact_kind"] = artifact_kind

    payload = {
        "task_id": task_id,
        "task_type": task_type,
        "description": description,
        "branch": branch,
        "context": context,
        "project": project,
    }
    if priority is not None:
        payload["priority"] = priority
    if task_type in {"review", "test"}:
        payload["pr_number"] = pr_number

    if port:
        if project:
            _verify_project_server(port, project)
        req = _urllib_req.Request(
            f"http://127.0.0.1:{port}/tasks",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "X-Agent-Crew-Project": project},
            method="POST",
        )
        try:
            with _urllib_req.urlopen(req, timeout=10) as resp:
                if resp.status >= 300:
                    raise click.ClickException(
                        f"POST /tasks failed: HTTP {resp.status}"
                    )
        except _urllib_err.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode()).get("detail", str(exc))
            except (ValueError, UnicodeDecodeError):
                detail = str(exc)
            raise click.ClickException(
                f"POST /tasks rejected (HTTP {exc.code}): {detail}") from exc
        except Exception as exc:
            raise click.ClickException(f"POST /tasks failed: {exc}") from exc
    else:
        from agent_crew.queue import TaskRequest
        _writable_queue(db, base=base, project=project).enqueue(
            TaskRequest(**payload), ingress="cli.enqueue")

    click.echo(task_id)
