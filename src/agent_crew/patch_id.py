"""#1439: stable git patch-id identity for carrying approvals across clean rebases.

Computes ``git patch-id --stable`` over ``git diff $(git merge-base <base> <head>)..<head>``.
Any missing input, empty diff, missing merge-base, git error, or disabled flag
fails closed (returns ``None`` / refuses carry).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)

#: Feature/rollback flag (default 1). ``0`` restores exact-head binding.
PATCH_ID_CARRY_ENV = "AGENT_CREW_PATCH_ID_CARRY"

#: Typed exec event emitted whenever a review approval carries across heads.
PATCH_ID_CARRIED_EVENT = "patch_id_carried"

_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_PATCH_ID_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/@{}\-]+$")


def patch_id_carry_enabled() -> bool:
    """``AGENT_CREW_PATCH_ID_CARRY`` (default 1); ``0`` restores exact-head binding."""
    raw = os.environ.get(PATCH_ID_CARRY_ENV)
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    logger.warning("invalid %s=%r; failing closed (patch-id carry disabled)",
                   PATCH_ID_CARRY_ENV, raw)
    return False


def valid_patch_id(value: object) -> Optional[str]:
    """Return canonical lowercase 40-hex patch-id, or ``None`` if absent/invalid."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if _PATCH_ID_RE.fullmatch(normalized) else None


def patch_ids_match(approved_patch_id: object, current_patch_id: object) -> bool:
    """True iff carry is enabled and both patch-ids are valid and identical."""
    if not patch_id_carry_enabled():
        return False
    approved = valid_patch_id(approved_patch_id)
    current = valid_patch_id(current_patch_id)
    return bool(approved and current and approved == current)


def _git_has_commit(repo_cwd: str, ref: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "cat-file", "-e", f"{ref}^{{commit}}"],
            capture_output=True, timeout=15,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _git_has_origin(repo_cwd: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "remote", "get-url", "origin"],
            capture_output=True, timeout=15,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_base_ref(repo_cwd: str, base_ref: str) -> Optional[str]:
    ref = (base_ref or "main").strip()
    if not ref or ref.startswith("-") or not _SAFE_REF_RE.fullmatch(ref):
        return None
    if _SHA_RE.fullmatch(ref):
        return ref.lower() if _git_has_commit(repo_cwd, ref) else None
    if ref.startswith(("origin/", "refs/")):
        return ref if _git_has_commit(repo_cwd, ref) else None
    remote_ref = f"origin/{ref}"
    if _git_has_commit(repo_cwd, remote_ref):
        return remote_ref
    if _git_has_commit(repo_cwd, ref):
        return ref
    return None


def _merge_parent_ahead_of_base(repo_cwd: str, head_sha: str, remote_base: str) -> bool:
    """True when ``head_sha`` is a merge commit whose 2nd parent is newer than ``remote_base``."""
    try:
        parents = subprocess.run(
            ["git", "-C", repo_cwd, "rev-list", "--parents", "-n", "1", head_sha],
            capture_output=True, text=True, timeout=15,
        )
        if parents.returncode != 0:
            return False
        parts = parents.stdout.strip().split()
        if len(parts) < 3:
            return False
        anc = subprocess.run(
            ["git", "-C", repo_cwd, "merge-base", "--is-ancestor", parts[2], remote_base],
            capture_output=True, timeout=15,
        )
        return anc.returncode != 0
    except (OSError, subprocess.SubprocessError):
        return False


def _maybe_fetch_refs(repo_cwd: str, head_sha: str, base_ref: str,
                      pr_number: Optional[int]) -> None:
    if not _git_has_origin(repo_cwd):
        return
    need_head = not _git_has_commit(repo_cwd, head_sha)
    ref = (base_ref or "main").strip()
    is_branch = bool(ref and not _SHA_RE.fullmatch(ref)
                     and not ref.startswith(("origin/", "refs/", "-"))
                     and _SAFE_REF_RE.fullmatch(ref))
    need_base = bool(
        is_branch and (
            need_head
            or not _git_has_commit(repo_cwd, f"origin/{ref}")
            or _merge_parent_ahead_of_base(repo_cwd, head_sha, f"origin/{ref}")
        )
    )
    if not need_head and not need_base:
        return
    fetch_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    base_cmd = ["git", "-C", repo_cwd, "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                "fetch", "--quiet", "origin"]
    try:
        if need_base:
            subprocess.run(
                [*base_cmd, ref],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=30, env=fetch_env,
            )
        if need_head:
            fetch_target = (f"refs/pull/{int(pr_number)}/head"
                            if isinstance(pr_number, int) and not isinstance(pr_number, bool)
                            else head_sha)
            subprocess.run(
                [*base_cmd, fetch_target],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=30, env=fetch_env,
            )
    except (OSError, subprocess.SubprocessError):
        pass


def compute_patch_id(
    repo_cwd: str,
    head_sha: str,
    base_ref: str = "main",
    *,
    pr_number: Optional[int] = None,
    allow_fetch: bool = False,
) -> Optional[str]:
    """Compute ``git patch-id --stable`` of ``git diff $(git merge-base base head)..head``.

    Returns lowercase 40-hex patch-id, or ``None`` on empty diff, missing
    merge-base, invalid input, missing repo, or any git error (fail closed).
    """
    if (not isinstance(repo_cwd, str) or not repo_cwd.strip()
            or not os.path.exists(repo_cwd)):
        return None
    if not isinstance(head_sha, str) or not _SHA_RE.fullmatch(head_sha.strip()):
        return None
    head = head_sha.strip().lower()
    if allow_fetch:
        _maybe_fetch_refs(repo_cwd, head, base_ref, pr_number)
    if not _git_has_commit(repo_cwd, head):
        return None
    resolved_base = _resolve_base_ref(repo_cwd, base_ref)
    if not resolved_base:
        return None
    try:
        mb = subprocess.run(
            ["git", "-C", repo_cwd, "merge-base", resolved_base, head],
            capture_output=True, text=True, timeout=30,
        )
        if mb.returncode != 0:
            return None
        merge_base = mb.stdout.strip().lower()
        if not _SHA_RE.fullmatch(merge_base):
            return None
        diff = subprocess.run(
            ["git", "-C", repo_cwd, "diff", "--no-ext-diff", "--no-color",
             f"{merge_base}..{head}"],
            capture_output=True, timeout=60,
        )
        if diff.returncode != 0 or not diff.stdout.strip():
            return None
        pid = subprocess.run(
            ["git", "-C", repo_cwd, "patch-id", "--stable"],
            input=diff.stdout, capture_output=True, timeout=30,
        )
        if pid.returncode != 0:
            return None
        parts = pid.stdout.decode("ascii", errors="ignore").split()
        return valid_patch_id(parts[0]) if parts else None
    except (OSError, subprocess.SubprocessError):
        return None


def record_patch_id_carried(
    queue,
    task_id: str,
    *,
    old_head: str,
    new_head: str,
    patch_id: str,
    **extra,
) -> None:
    """Emit a typed ``patch_id_carried`` exec event (best-effort, non-raising)."""
    recorder = getattr(queue, "record_exec_event", None)
    if not callable(recorder) or not task_id:
        return
    try:
        recorder(
            task_id,
            PATCH_ID_CARRIED_EVENT,
            old_head=old_head,
            new_head=new_head,
            patch_id=patch_id,
            **extra,
        )
    except Exception:
        logger.exception("failed to record %s event for %s", PATCH_ID_CARRIED_EVENT, task_id)
