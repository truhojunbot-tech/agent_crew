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

import importlib
import json
import os
import sys
import urllib.request

OVERRIDE = "AGENT_CREW_CLI_SRC"
OWN_SRC = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
HEALTH_TIMEOUT_S = 10
_NO_SERVER = {"setup", "recover"}
_FLEET_WITHOUT_PROJECT = {"status", "provenance"}


class SourceRefused(Exception):
    """The CLI source for this command cannot be established."""


def _parse(argv: list[str]):
    """Return (leaf command name, params, required-missing) using crew's own parser.

    The name is None when argv names no runnable command. Parsing is lenient: the
    served CLI, not this one, validates options, and may know newer ones.
    """
    import click
    from agent_crew.cli import crew

    command, name, args, parent = crew, "crew", list(argv), None
    params: dict = {}
    while True:
        parent = command.make_context(name, args, parent=parent,
                                      resilient_parsing=True, ignore_unknown_options=True)
        params.update(parent.params)
        if not isinstance(command, click.Group):
            missing = any(p.required and params.get(p.name) is None
                          for p in command.params if p.name == "project")
            return name, params, missing
        # click 8.2 renamed protected_args; both hold the subcommand name.
        rest = [*(getattr(parent, "_protected_args", None)
                  or getattr(parent, "protected_args", [])), *parent.args]
        command = command.get_command(parent, rest[0]) if rest else None
        if command is None:
            return None, params, False
        name, args = rest[0], rest[1:]


def _target(argv: list[str]) -> tuple[str, str] | None:
    """Return (project, state directory), or None when no single server is involved."""
    options = argv[:argv.index("--")] if "--" in argv else argv
    if "--help" in options:
        return None
    name, params, missing = _parse(argv)
    if name is None or name in _NO_SERVER or missing or params.get("scope") == "global":
        return None
    project, base = params.get("project") or "", os.path.expanduser(params["base"])
    if not project and name in _FLEET_WITHOUT_PROJECT:
        return None
    if not project and params.get("db"):
        directory = os.path.dirname(os.path.realpath(params["db"]))
        if not os.path.exists(os.path.join(directory, "port")):
            return None
        return os.path.basename(directory), directory
    if not project:
        from agent_crew.cli import _select_project
        project = _select_project(base, "", False)
    return project, os.path.join(base, project)


def served_source(project: str, directory: str) -> str:
    """Return the ``src`` directory of the build serving PROJECT, or refuse."""
    port_file = os.path.join(directory, "port")
    try:
        with open(port_file) as stream:
            port = int(stream.read().strip())
        if not 0 < port <= 65535:
            raise ValueError(f"port {port} out of range")
    except (OSError, ValueError) as exc:
        raise SourceRefused(f"project {project!r}: cannot read server port from "
                            f"{port_file}: {exc}") from exc
    where = f"project {project!r} on port {port}"
    # A proxy from the environment must not answer for a loopback server.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT_S) as reply:
            health = json.loads(reply.read())
    except Exception as exc:  # noqa: BLE001 - every unreadable reply is the same refusal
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
            or not os.path.isfile(os.path.join(root, "cli.py"))):
        raise SourceRefused(f"{where}: build.source_root is not an agent_crew "
                            f"package directory: {root}")
    return os.path.dirname(root)


def resolve_source(argv: list[str]) -> str:
    """Return the ``src`` directory whose CLI must run ARGV."""
    override = os.environ.get(OVERRIDE)
    if override:
        if not os.path.isdir(os.path.join(override, "agent_crew")):
            raise SourceRefused(f"{OVERRIDE} has no agent_crew package: {override}")
        return override
    target = _target(argv)
    return served_source(*target) if target else OWN_SRC


def _load_cli(source: str):
    """Import agent_crew.cli from SOURCE, leaving no module of this checkout behind."""
    if os.path.realpath(source) != OWN_SRC:
        for name in [n for n in sys.modules if n.split(".")[0] == "agent_crew"]:
            del sys.modules[name]
        sys.path[:] = [p for p in sys.path if not p or os.path.realpath(p) != OWN_SRC]
    sys.path.insert(0, source)
    importlib.invalidate_caches()
    return importlib.import_module("agent_crew.cli").crew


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
    return _load_cli(source)(args=argv)
