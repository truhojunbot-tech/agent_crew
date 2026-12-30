"""Launch the crew CLI from the build the target project's server is running (#940).

The host ``crew`` wrapper calls :func:`main`. It finds the target project, asks
that project's server for ``build.source_root`` and imports ``agent_crew.cli``
from there, so the CLI and the server always share one queue schema. There is no
fallback: an unreadable build is a refusal, not a guess.

This checkout's own CLI is used only where no single server is involved: help and
usage errors, ``setup``, ``recover``, a fleet listing (``status`` or
``provenance`` without a project), ``--scope global``, and a standalone ``--db``.
``AGENT_CREW_CLI_SRC`` names a ``src`` directory to use instead of all of this.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from agent_crew.port_validation import require_project_port

OVERRIDE = "AGENT_CREW_CLI_SRC"
OWN_SRC = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
HEALTH_TIMEOUT_S = 10
_NO_SERVER = {"setup", "recover"}


class SourceRefused(Exception):
    """The CLI source for this command cannot be established."""


# Only these command families take a positional project. In other commands
# (including new subcommands) task names, descriptions and option values must
# never be interpreted as project names.
_POSITIONAL = {"status", "provenance", "roles", "pause", "resume", "teardown"}
_SELECTORS = {"--project", "--base", "--db", "--scope"}
# Skip positional-command option values and free-form strings that Click can
# consume even when they look like a selector, "--" or "--help".
_VALUE_OPTIONS = {
    "--preview", "--expect", "--reason", "--source", "--incident", "--generation",
    "--decision-id", "--branch", "--repo", "--implementer", "--reviewer", "--agents",
    "--perspectives", "--output", "--github-discussion", "--post-to", "--merge-history",
    "--interval", "--reviewed-sha", "--prev-task-id", "--task-id", "--state",
}


def _selectors(args: list[str], *, positional: bool) -> dict[str, str]:
    """Read routing options only. Leave command validation to the selected CLI."""
    found = {}
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            if positional:
                found["positional"] = next(tokens, "")
            break
        if token == "--help":
            return {"--help": "yes"}
        key, equals, value = token.partition("=")
        if key in _SELECTORS or key in _VALUE_OPTIONS:
            if not equals:
                value = next(tokens, "")
            if key in _SELECTORS:
                if not value or key in found:
                    raise SourceRefused(f"missing or ambiguous {key} selector")
                found[key] = value
        elif positional and not token.startswith("-"):
            found["positional"] = token
            positional = False
        elif positional and not equals and token not in {"--json", "--allow-unreachable"}:
            # Unknown option arity before PROJECT. Its value could itself
            # name a different valid project.
            raise SourceRefused(f"ambiguous project after {token!r}; put PROJECT first "
                                "or use --option=value")
    return found


def _target(argv: list[str]) -> tuple[str, Path, Path | None] | None:
    """Find the project, state directory and any explicitly selected DB."""
    # Click groups consume their own "--" before passing on the leaf argv.
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv or argv[0] in _NO_SERVER or argv[0] == "--help":
        return None
    command, *args = argv
    if command in {"roles", "task"} and args[:1] == ["--"]:
        args = args[1:]
    positional_project = command in _POSITIONAL
    if command == "roles":
        positional_project = bool(args) and args[0] in {"show", "set"}
        if positional_project:
            args = args[1:]
    params = _selectors(args, positional=positional_project)
    if "--help" in params:
        return None
    if command in {"pause", "resume"} and params.get("--scope") == "global":
        return None
    base = Path(params.get("--base", Path.home() / ".agent_crew"))
    project = params.get("--project", "")
    if positional := params.get("positional"):
        if project and project != positional:
            raise SourceRefused("conflicting positional project and --project")
        project = positional
    if "--db" in params:
        db = Path(params["--db"]).resolve()
        directory = db.parent
        if project and (base / project).resolve() != directory:
            raise SourceRefused(f"--project {project!r} conflicts with --db {db}")
        # A missing port or state file in a project is an error, never
        # permission to open its DB with the launcher's local schema.
        if (not project and directory.parent != base.resolve()
                and not (directory / "port").exists() and not (directory / "state.json").exists()):
            return None
        return project or directory.name, directory, db
    if not project:
        if command in {"pause", "resume"}:
            raise SourceRefused(f"{command} requires PROJECT or --scope global")
        if command in _POSITIONAL or command in {"intent", "claims", "poll", "triage", "enqueue"}:
            return None  # Fleet listing or missing required selector.
        from agent_crew.cli_project import _matching_projects
        matches = _matching_projects(str(base))
        if not matches and command not in {"run", "task", "discuss"}:
            return None  # No target for an unknown command. Let Click report usage.
        if len(matches) != 1:
            raise SourceRefused(f"current repository matches {len(matches)} projects; specify --project")
        project = matches[0]
    return project, base / project, None


def _check_state(project: str, directory: Path, port: int, db: Path | None) -> None:
    path = directory / "state.json"
    if db is None and not path.exists():
        return
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SourceRefused(f"project {project!r}: cannot read {path}: {exc}") from exc
    if (not isinstance(state, dict) or state.get("project") != project
            or type(state.get("port")) is not int or state["port"] != port):
        raise SourceRefused(f"project {project!r} on port {port} disagrees with {path}")
    registered = state.get("db")
    if db is not None or registered:
        if not isinstance(registered, str) or not registered:
            raise SourceRefused(f"project {project!r}: missing database in {path}")
        canonical = Path(registered).resolve()
        if canonical.parent != directory.resolve() or (db is not None and db != canonical):
            raise SourceRefused(f"project {project!r}: database conflicts with {path}")


def served_source(project: str, directory: str | Path, db: Path | None = None) -> str:
    """Return the ``src`` directory of the build serving PROJECT, or refuse."""
    port_file = os.path.join(directory, "port")
    try:
        with open(port_file) as stream:
            port = int(stream.read().strip())
        require_project_port(port, project)
    except (OSError, ValueError) as exc:
        raise SourceRefused(f"project {project!r}: cannot read server port from "
                            f"{port_file}: {exc}") from exc
    _check_state(project, Path(directory), port, db)
    where = f"project {project!r} on port {port}"
    # A proxy from the environment must not answer for a loopback server.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT_S) as reply:
            health = json.loads(reply.read())
    except Exception as exc:
        raise SourceRefused(f"{where}: /health is unreachable or unreadable: {exc}") from exc
    if not isinstance(health, dict) or health.get("project") != project:
        reported = health.get("project") if isinstance(health, dict) else None
        raise SourceRefused(f"{where}: /health answers for project {reported!r}")
    build = health.get("build")
    root = build.get("source_root") if isinstance(build, dict) else None
    if not isinstance(root, str) or not root:
        raise SourceRefused(f"{where}: /health reports no build.source_root")
    # source_root is the package directory itself, <checkout>/src/agent_crew
    # (provenance.source_root), so its parent is the import path.
    if (not os.path.isabs(root) or os.path.basename(root) != "agent_crew"
            or not os.path.isfile(os.path.join(root, "__init__.py"))
            or not os.path.isfile(os.path.join(root, "cli.py"))):
        raise SourceRefused(f"{where}: build.source_root is not an agent_crew "
                            f"package directory: {root}")
    return os.path.dirname(root)


def resolve_source(argv: list[str]) -> str:
    """Return the ``src`` directory whose CLI must run ARGV."""
    override = os.environ.get(OVERRIDE)
    if override:
        if not os.path.isfile(os.path.join(override, "agent_crew", "__init__.py")):
            raise SourceRefused(f"{OVERRIDE} has no agent_crew package: {override}")
        return override
    target = _target(argv)
    return served_source(*target) if target else OWN_SRC


# Pass paths and arguments as data. A fresh interpreter also discards imports
# made by the wrapper or by cwd resolution, including agent_crew itself.
_EXEC_CLI = """
import sys
sys.path = [sys.argv[1], *(p for p in sys.path if p)]
sys.argv = sys.argv[2:]
from agent_crew.cli import crew
sys.exit(crew(args=sys.argv[1:]))
"""


def main(argv: list[str] | None = None) -> int:
    import click

    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        source = resolve_source(argv)
    except SourceRefused as exc:
        print(f"crew: refusing to run: {exc}\n"
              f"Start the server (crew recover PROJECT) or set {OVERRIDE} to a src "
              "directory of the matching build.", file=sys.stderr)
        return 1
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    os.execv(sys.executable, [sys.executable, "-c", _EXEC_CLI, source, sys.argv[0], *argv])
