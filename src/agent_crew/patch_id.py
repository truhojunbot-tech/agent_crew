"""#1439: whitespace-sensitive, provenance-verified clean-rebase carry proof.

``git patch-id --stable`` over ``git diff $(git merge-base <base> <head>)..<head>``
is retained strictly as a fast-path hint and observable identifier. Authorization
to carry a review approval across a moved PR head requires a server-owned,
bound provenance record and a byte-for-byte, whitespace-sensitive clean 3-way
replay proof in local Git objects:

1. ``AGENT_CREW_PATCH_ID_CARRY`` is enabled (default ``1``; ``0`` disables carry).
2. The approved review holds a valid, server-authored ``patch_id_provenance``
   bound to the exact repository, PR number, base branch, approved head SHA,
   merge-base SHA, trees, and non-merge commit count. Legacy or caller-supplied
   records without verified server provenance fail closed.
3. The approved objects exist in the repository with matching tree hashes, and
   the new head's merge-base strictly descends from the approved merge-base
   (``B_old != B_new`` and ``B_old`` is an ancestor of ``B_new``).
4. The non-merge commit count in ``B_new..H_new`` matches ``B_old..H_old`` and
   the diff is non-empty with matching ``patch_id`` hint.
5. Replaying ``(B_old -> H_old)`` onto ``B_new`` via a read-only 3-way tree/file
   merge (temporary ``GIT_INDEX_FILE`` + temporary ``GIT_OBJECT_DIRECTORY``)
   succeeds with ZERO conflicts and produces a tree SHA byte-for-byte identical
   to ``H_new^{tree}`` — rejecting indentation edits, literal whitespace changes,
   moved/repeated hunks, file mode/type/symlink/binary edits, and conflict
   resolutions.

Any missing input, empty diff, missing merge-base, git error, mismatch, or
disabled flag fails closed (returns ``None`` / refuses carry).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Feature/rollback flag (default 1). ``0`` restores exact-head binding.
PATCH_ID_CARRY_ENV = "AGENT_CREW_PATCH_ID_CARRY"

#: Typed exec event emitted whenever a review approval carries across heads.
PATCH_ID_CARRIED_EVENT = "patch_id_carried"

#: Current schema version and authority marker for server-owned provenance.
CARRY_PROVENANCE_VERSION = 1
CARRY_PROVENANCE_AUTHORITY = "server_git"

#: Context keys owned exclusively by the server; rejected/stripped at ingress.
SERVER_OWNED_CARRY_KEYS = frozenset({
    "patch_id",
    "patch_id_provenance",
    "duplicate_review_carried",
})

_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_LOWER_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/@{}\-]+$")
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REMOTE_URL_SLUG_RE = re.compile(
    r"(?:^git@[^:]+:|^ssh://[^/]+/|^https?://[^/]+/)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)


@dataclass(frozen=True)
class CarryProof:
    """Verified clean-rebase / clean-update-branch carry proof between two heads."""

    old_head: str
    new_head: str
    patch_id: str
    old_merge_base: str
    new_merge_base: str
    expected_tree: str
    repo: str
    pr_number: Optional[int]
    base_branch: str
    current_provenance: dict[str, Any]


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
    return normalized if _LOWER_SHA_RE.fullmatch(normalized) else None


def _valid_sha(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if _LOWER_SHA_RE.fullmatch(normalized) else None


def normalize_repo_slug(value: object) -> str:
    """Return canonical lowercase ``owner/repo`` slug, or ``''`` if absent/invalid."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if text.endswith(".git"):
        text = text[:-4]
    if _REPO_SLUG_RE.fullmatch(text):
        return text.lower()
    m = _REMOTE_URL_SLUG_RE.match(text)
    if m and _REPO_SLUG_RE.fullmatch(m.group(1)):
        return m.group(1).lower()
    return ""


def normalize_pr_number(value: object) -> Optional[int]:
    """Normalize a positive integer PR number (rejecting booleans)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if text.isdigit():
            num = int(text)
            return num if num > 0 else None
    return None


def normalize_base_branch(value: object) -> str:
    """Normalize a branch ref (stripping ``origin/`` / ``refs/heads/``); ``''`` for SHAs."""
    if not isinstance(value, str):
        return ""
    ref = value.strip()
    if not ref or ref.startswith("-") or _SHA_RE.fullmatch(ref):
        return ""
    for prefix in ("refs/remotes/origin/", "refs/heads/", "origin/"):
        if ref.startswith(prefix):
            ref = ref[len(prefix):]
            break
    if not ref or ref.startswith("-") or not _SAFE_REF_RE.fullmatch(ref):
        return ""
    return ref


def patch_ids_match(approved_patch_id: object, current_patch_id: object) -> bool:
    """True iff carry is enabled and both patch-ids are valid and identical.

    Note: this is an optimization hint ONLY and MUST NOT authorize carry on its
    own; callers must verify :func:`verify_clean_rebase_carry`.
    """
    if not patch_id_carry_enabled():
        return False
    approved = valid_patch_id(approved_patch_id)
    current = valid_patch_id(current_patch_id)
    return bool(approved and current and approved == current)


def valid_carry_provenance(value: object) -> Optional[dict[str, Any]]:
    """Validate a server-authored ``patch_id_provenance`` record; fail closed."""
    if not isinstance(value, Mapping):
        return None
    if value.get("version") != CARRY_PROVENANCE_VERSION:
        return None
    if value.get("authority") != CARRY_PROVENANCE_AUTHORITY:
        return None
    patch_id = valid_patch_id(value.get("patch_id"))
    head_sha = _valid_sha(value.get("head_sha"))
    merge_base_sha = _valid_sha(value.get("merge_base_sha"))
    head_tree_sha = _valid_sha(value.get("head_tree_sha"))
    merge_base_tree_sha = _valid_sha(value.get("merge_base_tree_sha"))
    if not (patch_id and head_sha and merge_base_sha and head_tree_sha and merge_base_tree_sha):
        return None
    if head_tree_sha == merge_base_tree_sha:
        return None
    non_merge = value.get("non_merge_commits")
    if isinstance(non_merge, bool) or not isinstance(non_merge, int) or non_merge < 1:
        return None
    diff_sha256 = value.get("diff_sha256")
    if not isinstance(diff_sha256, str) or not _SHA256_RE.fullmatch(diff_sha256.strip().lower()):
        return None
    raw_pr = value.get("pr_number")
    if raw_pr is not None:
        pr_number = normalize_pr_number(raw_pr)
        if pr_number is None:
            return None
    else:
        pr_number = None
    raw_repo = value.get("repo", "")
    if raw_repo:
        repo = normalize_repo_slug(raw_repo)
        if not repo:
            return None
    else:
        repo = ""
    raw_base_branch = value.get("base_branch", "")
    if raw_base_branch:
        base_branch = normalize_base_branch(raw_base_branch)
        if not base_branch:
            return None
    else:
        base_branch = ""
    return {
        "version": CARRY_PROVENANCE_VERSION,
        "authority": CARRY_PROVENANCE_AUTHORITY,
        "patch_id": patch_id,
        "head_sha": head_sha,
        "merge_base_sha": merge_base_sha,
        "head_tree_sha": head_tree_sha,
        "merge_base_tree_sha": merge_base_tree_sha,
        "non_merge_commits": non_merge,
        "diff_sha256": diff_sha256.strip().lower(),
        "repo": repo,
        "pr_number": pr_number,
        "base_branch": base_branch,
    }


def _git_has_commit(repo_cwd: str, ref: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "cat-file", "-e", f"{ref}^{{commit}}"],
            capture_output=True, timeout=15,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _git_rev_parse_tree(repo_cwd: str, commit_sha: str) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "rev-parse", f"{commit_sha}^{{tree}}"],
            capture_output=True, text=True, timeout=15,
        )
        if proc.returncode != 0:
            return None
        return _valid_sha(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _git_is_ancestor(repo_cwd: str, ancestor: str, descendant: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "merge-base", "--is-ancestor", ancestor, descendant],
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


def _git_origin_repo_slug(repo_cwd: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_cwd, "remote", "get-url", "origin"],
            capture_output=True, text=True, timeout=15,
        )
        if proc.returncode != 0:
            return ""
        return normalize_repo_slug(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return ""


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
    fetch_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""}
    base_cmd = ["git", "-C", repo_cwd, "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                "-c", "credential.helper=", "fetch", "--quiet", "origin"]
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


def compute_carry_provenance(
    repo_cwd: str,
    head_sha: str,
    base_ref: str = "main",
    *,
    repo: str = "",
    pr_number: Optional[int] = None,
    base_branch: str = "",
    allow_fetch: bool = False,
) -> Optional[dict[str, Any]]:
    """Derive server-owned carry provenance from local Git objects (fail closed)."""
    if (not isinstance(repo_cwd, str) or not repo_cwd.strip()
            or not os.path.exists(repo_cwd)):
        return None
    head = _valid_sha(head_sha)
    if not head:
        return None
    norm_pr = normalize_pr_number(pr_number)
    if pr_number is not None and norm_pr is None:
        return None
    norm_repo = normalize_repo_slug(repo)
    if repo and not norm_repo:
        return None
    origin_slug = _git_origin_repo_slug(repo_cwd)
    if norm_repo and origin_slug and norm_repo != origin_slug:
        return None
    effective_repo = norm_repo or origin_slug
    norm_base_branch = normalize_base_branch(base_branch) or normalize_base_branch(base_ref)
    if allow_fetch:
        _maybe_fetch_refs(repo_cwd, head, base_ref, norm_pr)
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
        merge_base = _valid_sha(mb.stdout.strip())
        if not merge_base:
            return None
        head_tree = _git_rev_parse_tree(repo_cwd, head)
        merge_base_tree = _git_rev_parse_tree(repo_cwd, merge_base)
        if not head_tree or not merge_base_tree or head_tree == merge_base_tree:
            return None
        cnt = subprocess.run(
            ["git", "-C", repo_cwd, "rev-list", "--no-merges", "--count",
             f"{merge_base}..{head}"],
            capture_output=True, text=True, timeout=30,
        )
        if cnt.returncode != 0 or not cnt.stdout.strip().isdigit():
            return None
        non_merge_commits = int(cnt.stdout.strip())
        if non_merge_commits < 1:
            return None
        raw_diff = subprocess.run(
            ["git", "-C", repo_cwd, "diff", "--no-ext-diff", "--no-color",
             f"{merge_base}..{head}"],
            capture_output=True, timeout=60,
        )
        if raw_diff.returncode != 0 or not raw_diff.stdout.strip():
            return None
        pid_proc = subprocess.run(
            ["git", "-C", repo_cwd, "patch-id", "--stable"],
            input=raw_diff.stdout, capture_output=True, timeout=30,
        )
        if pid_proc.returncode != 0:
            return None
        parts = pid_proc.stdout.decode("ascii", errors="ignore").split()
        pid = valid_patch_id(parts[0]) if parts else None
        if not pid:
            return None
        full_diff = subprocess.run(
            ["git", "-C", repo_cwd, "diff", "--binary", "--full-index",
             "--no-ext-diff", "--no-color", f"{merge_base}..{head}"],
            capture_output=True, timeout=60,
        )
        if full_diff.returncode != 0 or not full_diff.stdout:
            return None
        diff_sha256 = hashlib.sha256(full_diff.stdout).hexdigest()
        return {
            "version": CARRY_PROVENANCE_VERSION,
            "authority": CARRY_PROVENANCE_AUTHORITY,
            "patch_id": pid,
            "head_sha": head,
            "merge_base_sha": merge_base,
            "head_tree_sha": head_tree,
            "merge_base_tree_sha": merge_base_tree,
            "non_merge_commits": non_merge_commits,
            "diff_sha256": diff_sha256,
            "repo": effective_repo,
            "pr_number": norm_pr,
            "base_branch": norm_base_branch,
        }
    except (OSError, subprocess.SubprocessError):
        return None


def _compute_clean_replay_tree(
    repo_cwd: str,
    old_merge_base: str,
    new_merge_base: str,
    approved_head: str,
) -> Optional[str]:
    """Compute the exact tree of a conflict-free 3-way replay of
    ``(old_merge_base -> approved_head)`` onto ``new_merge_base``.

    Runs completely read-only with respect to ``repo_cwd`` using a temporary
    ``GIT_INDEX_FILE`` and ``GIT_OBJECT_DIRECTORY`` backed by the repo's real
    objects via ``GIT_ALTERNATE_OBJECT_DIRECTORIES``. Returns ``None`` on ANY
    conflict, mode/symlink/binary conflict, or git error (fail closed).
    """
    try:
        common = subprocess.run(
            ["git", "-C", repo_cwd, "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=15,
        )
        if common.returncode != 0:
            return None
        common_dir = common.stdout.strip()
        if not common_dir:
            return None
        if not os.path.isabs(common_dir):
            common_dir = os.path.normpath(os.path.join(repo_cwd, common_dir))
        real_objects = os.path.join(common_dir, "objects")
        if not os.path.isdir(real_objects):
            return None
        with tempfile.TemporaryDirectory(prefix="agent_crew_replay_") as td:
            tmp_index = os.path.join(td, "index")
            tmp_objects = os.path.join(td, "objects")
            os.makedirs(tmp_objects, exist_ok=True)
            env = {
                **os.environ,
                "GIT_INDEX_FILE": tmp_index,
                "GIT_OBJECT_DIRECTORY": tmp_objects,
                "GIT_ALTERNATE_OBJECT_DIRECTORIES": real_objects,
                "GIT_TERMINAL_PROMPT": "0",
            }
            read_proc = subprocess.run(
                ["git", "-C", repo_cwd, "read-tree", "-m",
                 old_merge_base, new_merge_base, approved_head],
                capture_output=True, timeout=60, env=env,
            )
            if read_proc.returncode != 0:
                return None
            unmerged = subprocess.run(
                ["git", "-C", repo_cwd, "ls-files", "-u", "-z"],
                capture_output=True, timeout=30, env=env,
            )
            if unmerged.returncode != 0:
                return None
            if unmerged.stdout:
                by_path: dict[bytes, dict[int, tuple[str, str]]] = {}
                for entry in unmerged.stdout.split(b"\0"):
                    if not entry:
                        continue
                    if b"\t" not in entry:
                        return None
                    meta, path_b = entry.split(b"\t", 1)
                    parts = meta.decode("ascii", errors="strict").split()
                    if len(parts) != 3:
                        return None
                    mode, oid, stage_s = parts
                    by_path.setdefault(path_b, {})[int(stage_s)] = (mode, oid)
                idx_updates: list[bytes] = []
                for i, (path_b, stages) in enumerate(by_path.items()):
                    if set(stages.keys()) != {1, 2, 3}:
                        return None
                    m1, o1 = stages[1]
                    m2, o2 = stages[2]
                    m3, o3 = stages[3]
                    if not (m1 == m2 == m3 and m1 in ("100644", "100755")):
                        return None
                    blobs: list[bytes] = []
                    for oid in (o1, o2, o3):
                        cat = subprocess.run(
                            ["git", "-C", repo_cwd, "cat-file", "blob", oid],
                            capture_output=True, timeout=30, env=env,
                        )
                        if cat.returncode != 0 or b"\x00" in cat.stdout:
                            return None
                        blobs.append(cat.stdout)
                    f_base = os.path.join(td, f"base_{i}")
                    f_ours = os.path.join(td, f"ours_{i}")
                    f_theirs = os.path.join(td, f"theirs_{i}")
                    for fpath, data in ((f_base, blobs[0]), (f_ours, blobs[1]), (f_theirs, blobs[2])):
                        with open(fpath, "wb") as fh:
                            fh.write(data)
                    mf = subprocess.run(
                        ["git", "-C", repo_cwd, "merge-file", "-p", f_ours, f_base, f_theirs],
                        capture_output=True, timeout=30, env=env,
                    )
                    if mf.returncode != 0:
                        return None
                    hashed = subprocess.run(
                        ["git", "-C", repo_cwd, "hash-object", "-w", "--stdin"],
                        input=mf.stdout, capture_output=True, timeout=30, env=env,
                    )
                    if hashed.returncode != 0:
                        return None
                    new_oid = _valid_sha(hashed.stdout.decode("ascii", errors="ignore").strip())
                    if not new_oid:
                        return None
                    idx_updates.append(b"0 " + (b"0" * 40) + b"\t" + path_b + b"\0")
                    idx_updates.append(f"{m1} {new_oid} 0\t".encode("ascii") + path_b + b"\0")
                upd = subprocess.run(
                    ["git", "-C", repo_cwd, "update-index", "-z", "--index-info"],
                    input=b"".join(idx_updates), capture_output=True, timeout=30, env=env,
                )
                if upd.returncode != 0:
                    return None
                recheck = subprocess.run(
                    ["git", "-C", repo_cwd, "ls-files", "-u", "-z"],
                    capture_output=True, timeout=30, env=env,
                )
                if recheck.returncode != 0 or recheck.stdout:
                    return None
            wt = subprocess.run(
                ["git", "-C", repo_cwd, "write-tree"],
                capture_output=True, text=True, timeout=30, env=env,
            )
            if wt.returncode != 0:
                return None
            return _valid_sha(wt.stdout.strip())
    except (OSError, ValueError, UnicodeDecodeError, subprocess.SubprocessError):
        return None


def _verify_clean_lineage(
    repo_cwd: str,
    old_merge_base: str,
    new_merge_base: str,
    approved_head: str,
    current_head: str,
    expected_non_merge_commits: int,
) -> bool:
    """Verify change lineage from ``approved_head`` to ``current_head`` across base advance."""
    try:
        # 1. Base must strictly advance along base history.
        if old_merge_base == new_merge_base:
            return False
        if not _git_is_ancestor(repo_cwd, old_merge_base, new_merge_base):
            return False
        # 2. Any merge commits introduced in new_merge_base..current_head must
        #    merge only from ancestors of new_merge_base (never an unrelated branch).
        merges = subprocess.run(
            ["git", "-C", repo_cwd, "rev-list", "--merges", "--parents",
             f"{new_merge_base}..{current_head}"],
            capture_output=True, text=True, timeout=30,
        )
        if merges.returncode != 0:
            return False
        for line in merges.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            extra_parents = parts[2:]
            # Allow standard update-branch (2nd+ parents descend from new_merge_base)
            # or reverse merge (1st parent descends from new_merge_base and 2nd is
            # approved_head / PR lineage).
            if not all(_git_is_ancestor(repo_cwd, p, new_merge_base) for p in extra_parents):
                if not (_git_is_ancestor(repo_cwd, parts[1], new_merge_base)
                        and len(extra_parents) == 1
                        and _git_is_ancestor(repo_cwd, extra_parents[0], approved_head)):
                    return False
        # 3. Non-merge commit count must match approved change lineage.
        cnt = subprocess.run(
            ["git", "-C", repo_cwd, "rev-list", "--no-merges", "--count",
             f"{new_merge_base}..{current_head}"],
            capture_output=True, text=True, timeout=30,
        )
        if cnt.returncode != 0 or not cnt.stdout.strip().isdigit():
            return False
        if int(cnt.stdout.strip()) != expected_non_merge_commits:
            return False
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def verify_clean_rebase_carry(
    repo_cwd: str,
    *,
    approved_provenance: object,
    approved_head: str,
    current_head: str,
    base_ref: str = "main",
    repo: str = "",
    pr_number: Optional[int] = None,
    base_branch: str = "",
    allow_fetch: bool = False,
) -> Optional[CarryProof]:
    """Prove that ``current_head`` is a whitespace-exact, conflict-free clean
    rebase or update-branch replay of ``approved_head`` onto an advanced base.

    Fails closed (returns ``None``) if the rollback flag is off, provenance is
    missing/legacy/unverified, repo/PR/base/head bindings mismatch, git objects
    are missing/corrupt, conflicts occurred, or even a single byte/whitespace/
    mode/location differs from the clean 3-way replay.
    """
    if not patch_id_carry_enabled():
        return None
    if (not isinstance(repo_cwd, str) or not repo_cwd.strip()
            or not os.path.exists(repo_cwd)):
        return None
    prov = valid_carry_provenance(approved_provenance)
    if prov is None:
        return None
    old_head = _valid_sha(approved_head)
    new_head = _valid_sha(current_head)
    if not old_head or not new_head or old_head != prov["head_sha"] or old_head == new_head:
        return None

    # Exact PR binding.
    norm_pr = normalize_pr_number(pr_number)
    if pr_number is not None and norm_pr is None:
        return None
    if prov["pr_number"] != norm_pr:
        return None

    # Exact repository binding.
    norm_repo = normalize_repo_slug(repo)
    if repo and not norm_repo:
        return None
    prov_repo = prov["repo"]
    if norm_repo and prov_repo and norm_repo != prov_repo:
        return None
    if norm_pr is not None and bool(norm_repo) != bool(prov_repo):
        return None
    origin_slug = _git_origin_repo_slug(repo_cwd)
    if origin_slug:
        if prov_repo and origin_slug != prov_repo:
            return None
        if norm_repo and origin_slug != norm_repo:
            return None

    # Exact base branch binding (when branch names are known).
    norm_base_branch = normalize_base_branch(base_branch) or normalize_base_branch(base_ref)
    prov_base_branch = prov["base_branch"]
    if norm_base_branch and prov_base_branch and norm_base_branch != prov_base_branch:
        return None

    if allow_fetch:
        _maybe_fetch_refs(repo_cwd, new_head, base_ref, norm_pr)

    # Verify approved git objects match the persisted provenance.
    old_merge_base = prov["merge_base_sha"]
    if (not _git_has_commit(repo_cwd, old_head)
            or not _git_has_commit(repo_cwd, old_merge_base)
            or not _git_has_commit(repo_cwd, new_head)):
        return None
    if (_git_rev_parse_tree(repo_cwd, old_head) != prov["head_tree_sha"]
            or _git_rev_parse_tree(repo_cwd, old_merge_base) != prov["merge_base_tree_sha"]):
        return None

    # Derive current head provenance from verified git objects.
    effective_repo = norm_repo or prov_repo
    effective_base_branch = norm_base_branch or prov_base_branch
    current_prov = compute_carry_provenance(
        repo_cwd, new_head, base_ref=base_ref,
        repo=effective_repo, pr_number=norm_pr,
        base_branch=effective_base_branch, allow_fetch=False,
    )
    if current_prov is None:
        return None

    # Optimization hint: patch-id must match before full replay verification.
    if current_prov["patch_id"] != prov["patch_id"]:
        return None

    # Strict base progression and change lineage verification.
    new_merge_base = current_prov["merge_base_sha"]
    if not _verify_clean_lineage(
        repo_cwd, old_merge_base, new_merge_base, old_head, new_head,
        prov["non_merge_commits"],
    ):
        return None

    # Whitespace-sensitive, mode/binary/location-exact clean 3-way replay proof.
    expected_tree = _compute_clean_replay_tree(
        repo_cwd, old_merge_base, new_merge_base, old_head,
    )
    if not expected_tree or expected_tree != current_prov["head_tree_sha"]:
        return None

    return CarryProof(
        old_head=old_head,
        new_head=new_head,
        patch_id=prov["patch_id"],
        old_merge_base=old_merge_base,
        new_merge_base=new_merge_base,
        expected_tree=expected_tree,
        repo=effective_repo,
        pr_number=norm_pr,
        base_branch=effective_base_branch,
        current_provenance=current_prov,
    )


def refresh_review_carry_provenance(
    queue,
    task_id: str,
    ctx: dict,
    *,
    pr_number: object = None,
    repo: str = "",
    repo_cwd: str = "",
) -> dict:
    """Recompute server-owned provenance on review result submission, invalidating
    stale/unknown values when git verification fails or no worktree is available.
    """
    updated = dict(ctx) if isinstance(ctx, dict) else {}
    rev_sha = _valid_sha(updated.get("reviewed_sha"))
    base_branch = str(updated.get("base_branch") or "main").strip() or "main"
    eff_repo = repo or str(updated.get("repo") or "").strip()
    eff_pr = normalize_pr_number(pr_number if pr_number is not None else updated.get("pr_number"))
    prov = (
        compute_carry_provenance(
            repo_cwd, rev_sha, base_ref=base_branch,
            repo=eff_repo, pr_number=eff_pr, base_branch=base_branch,
            allow_fetch=False,
        )
        if rev_sha and repo_cwd else None
    )
    if prov:
        patch = {"patch_id": prov["patch_id"], "patch_id_provenance": prov}
    else:
        patch = {"patch_id": None, "patch_id_provenance": None}
    try:
        from agent_crew.queue import retry_on_sqlite_lock
        retry_on_sqlite_lock(queue.patch_context, task_id, patch)
    except Exception:
        logger.exception("could not update carry provenance on review %s", task_id)
    updated.update(patch)
    return updated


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
