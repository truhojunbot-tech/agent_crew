"""Repository and marker lookup shared by the launcher and the CLI."""

import json
import logging
import os
import subprocess

import click

logger = logging.getLogger(__name__)


def _state_path(base: str, project: str) -> str:
    return os.path.join(base, project, "state.json")


def _git_repo_identity(path: str) -> tuple[str, str] | None:
    """Return real top-level and common Git directory for a repository path."""
    if not os.path.isdir(path):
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
        if directory == top or directory == os.path.dirname(directory):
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
