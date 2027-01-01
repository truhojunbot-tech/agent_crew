"""GitHub integration for crew run workflow."""

from datetime import datetime
import json
import logging
import math
import os
import re
import subprocess
import time
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

from agent_crew.role_mapping import provider_family


logger = logging.getLogger(__name__)

_MAX_GH_STDERR_LOG_CHARS = 300


def _extract_repo_from_url(url: str) -> Optional[str]:
    """Extract `owner/repo` from a GitHub remote URL (https or ssh)."""
    if not url:
        return None
    url = url.strip().rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    match = re.fullmatch(
        r"(?i)(?:https?://|ssh://git@)(?:www\.)?github\.com/([^?#]+)"
        r"|git@(?:www\.)?github\.com:([^?#]+)", url)
    return (match.group(1) or match.group(2)) if match else None


def _repo_slug(repo: Optional[str]) -> str:
    """Return a validated owner/name slug from a slug or GitHub remote URL."""
    if not repo:
        return ""
    slug = repo if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) else (
        _extract_repo_from_url(repo) or "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", slug):
        return ""
    return slug if all(part not in (".", "..") for part in slug.split("/")) else ""


def _log_gh_failure(op: str, repo: Optional[str], pr_number: Optional[int], result) -> None:
    """Safe, bounded failure record — never logs credentials/tokens (gh's own
    subprocess stderr for a resolution/API error contains neither)."""
    stderr = (getattr(result, "stderr", "") or "").strip().replace("\n", " ")
    stderr = stderr[:_MAX_GH_STDERR_LOG_CHARS]
    logger.warning(
        f"github.{op}: gh failed repo={repo!r} pr={pr_number!r} "
        f"exit_code={getattr(result, 'returncode', None)} stderr={stderr!r}"
    )


def check_gh_installed() -> bool:
    """Check if gh CLI is installed and accessible."""
    try:
        result = subprocess.run(
            ["gh", "--version"],
            capture_output=True,
            timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def get_repo(cwd: Optional[str] = None) -> Optional[str]:
    """Auto-detect repo from git remote origin, inside `cwd`.

    ⛔Pass `cwd` whenever the caller knows which checkout it means. Without it
      this reads the SERVER process's working directory, which is the instance
      directory — and that is not merely empty, it is a DIFFERENT repository:
      from a different instance checkout this returns that checkout's repo.
      A caller that then asks about a PR number is
      asking the wrong repo, which answers nothing, or worse answers about an
      unrelated PR of the same number (review of PR #255).
    """
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=cwd or None,
        )
        if result.returncode != 0:
            return None
        return _repo_slug(_extract_repo_from_url(result.stdout.strip())) or None
    except Exception:
        pass
    return None


def create_issue(title: str, body: str, repo: Optional[str] = None) -> Optional[str]:
    """Create a GitHub issue and return the issue number."""
    if not check_gh_installed():
        return None

    if not repo:
        repo = get_repo()
    if not repo:
        return None

    try:
        result = subprocess.run(
            ["gh", "issue", "create", "--repo", repo, "--title", title, "--body", body],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            # Extract issue number from output (https://github.com/owner/repo/issues/123)
            output = result.stdout.strip()
            if "/issues/" in output:
                return output.split("/issues/")[-1]
    except Exception:
        pass
    return None


def create_pr(
    title: str,
    body: str,
    branch: str,
    base: str = "main",
    repo: Optional[str] = None,
) -> Optional[str]:
    """Create a GitHub PR and return the PR number."""
    if not check_gh_installed():
        return None

    if not repo:
        repo = get_repo()
    if not repo:
        return None

    try:
        result = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--repo",
                repo,
                "--base",
                base,
                "--head",
                branch,
                "--title",
                title,
                "--body",
                body,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            # Extract PR number from output (https://github.com/owner/repo/pull/123)
            output = result.stdout.strip()
            if "/pull/" in output:
                return output.split("/pull/")[-1]
    except Exception:
        pass
    return None


def post_review_comment(
    pr_number: int,
    verdict: Optional[str],
    summary: str,
    findings: list,
    task_id: str,
    reviewer: str = "agent",
    repo: Optional[str] = None,
    files_reviewed: Optional[list[str]] = None,
    reviewed_head_sha: Optional[str] = None,
) -> bool:
    """Post a review result as a PR comment via gh CLI. Returns True on success."""
    if not check_gh_installed():
        return False
    if not repo:
        repo = get_repo()
    if not repo:
        return False

    # ⛔Only the two contract verdicts get a label. Anything else is a malformed
    #   review result and must not be published as if the reviewer had decided.
    if verdict == "approve":
        verdict_label = "✅ approve"
    elif verdict == "request_changes":
        verdict_label = "🔄 request_changes"
    else:
        return False
    lines = [f"[agent_crew review] verdict: {verdict_label}", ""]
    if findings:
        lines.append("**Findings:**")
        for f in findings:
            lines.append(f"- {f}")
        lines.append("")
    if summary:
        lines.append(f"**Summary:** {summary}")
        lines.append("")
    if files_reviewed is not None:
        lines.append("변경 파일 확인: " + ", ".join(
            path.replace("\r", " ").replace("\n", " ") for path in files_reviewed))
        lines.append("")
    if isinstance(reviewed_head_sha, str) and re.fullmatch(r"[0-9a-fA-F]{40}", reviewed_head_sha):
        lines.append(f"> reviewed head: {reviewed_head_sha}")
    lines.append(f"> reviewer: {reviewer} | task: {task_id}")
    body = "\n".join(lines)

    try:
        result = subprocess.run(
            ["gh", "pr", "comment", str(pr_number), "--repo", repo, "--body", body],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            _log_gh_failure("post_review_comment", repo, pr_number, result)
        return result.returncode == 0
    except Exception:
        return False


def pr_state(pr_number: int, repo: Optional[str] = None,
             timeout: float = 20.0, cwd: Optional[str] = None) -> str:
    """``"open" | "merged" | "closed" | "unknown"`` for a PR (#250).

    ``unknown`` is a real answer, not a failure to report: `gh` missing, no
    repo, a network blip or a malformed response all mean *we could not
    establish the PR's state*, which callers must not treat as "open".
    """
    if not pr_number or not check_gh_installed():
        return "unknown"
    if not repo:
        repo = get_repo(cwd=cwd)
    if not repo:
        return "unknown"
    try:
        r = subprocess.run(
            ["gh", "pr", "view", str(pr_number), "--repo", repo,
             "--json", "state,mergedAt,closedAt"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return "unknown"
        data = json.loads(r.stdout or "{}")
    except Exception:
        return "unknown"
    if data.get("mergedAt"):
        return "merged"
    state = (data.get("state") or "").upper()
    if state == "OPEN":
        return "open"
    if state in ("MERGED", "CLOSED"):
        return "merged" if state == "MERGED" else "closed"
    return "unknown"


def _parse_github_iso_timestamp(value) -> Optional[float]:
    """Parse an ISO-8601 timezone-aware GitHub timestamp to UTC epoch seconds."""
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    ts = dt.timestamp()
    return ts if math.isfinite(ts) and ts > 0 else None


def pr_landing_metadata(pr_number: int, repo: Optional[str] = None,
                        timeout: float = 20.0, cwd: Optional[str] = None,
                        open_pull: bool = False) -> dict:
    """Return ``{"state": ..., "head_sha": ..., "merged_at": ...}`` for a PR (#1092).

    Reads ``repos/{repo}/pulls/{pr_number}`` in one REST call (the same
    endpoint :func:`pr_head_sha` and :func:`receipt_boundary` use) so merge
    state, merge timestamp, and source ``head.sha`` come from a single
    snapshot. ``head_sha`` is the PR branch's source HEAD commit, never the
    squash/merge commit SHA on the base branch. Fails closed to
    ``{"state": "unknown", "head_sha": "", "merged_at": None}`` on any error
    or missing/contradictory payload. Closed snapshots include the REST pull
    for verification against the landing commit and target branch.
    ``open_pull`` includes it for an open PR too (#1329).
    """
    unknown = {"state": "unknown", "head_sha": "", "merged_at": None}
    if type(pr_number) is not int or pr_number <= 0 or not check_gh_installed():
        return unknown
    if not repo:
        repo = get_repo(cwd=cwd)
    slug = _repo_slug(repo)
    if not slug:
        return unknown
    try:
        r = subprocess.run(
            ["gh", "api", f"repos/{slug}/pulls/{pr_number}"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return unknown
        data = json.loads(r.stdout or "{}")
    except Exception:
        return unknown
    if not isinstance(data, dict):
        return unknown
    if data.get("number") is not None and data.get("number") != pr_number:
        return unknown
    head = data.get("head")
    raw_sha = head.get("sha") if isinstance(head, dict) else None
    head_sha = ""
    if isinstance(raw_sha, str):
        candidate = raw_sha.strip().lower()
        if re.fullmatch(r"[0-9a-f]{40}", candidate):
            head_sha = candidate
    raw_state = (data.get("state") or "").upper() if isinstance(data.get("state"), str) else ""
    merged_flag = data.get("merged")
    merged_at_raw = data.get("merged_at")
    merged_at = _parse_github_iso_timestamp(merged_at_raw) if merged_at_raw else None
    if merged_flag is True or merged_at_raw:
        if (merged_flag is not True or raw_state not in ("CLOSED", "MERGED")
                or merged_at is None or not head_sha):
            return unknown
        return {"state": "merged", "head_sha": head_sha, "merged_at": merged_at, "pull": data}
    if merged_flag not in (False, None):
        return unknown
    if raw_state == "OPEN":
        return {"state": "open", "head_sha": head_sha, "merged_at": None,
                **({"pull": data} if open_pull else {})}
    if raw_state == "CLOSED":
        return {"state": "closed", "head_sha": head_sha, "merged_at": None, "pull": data}
    return unknown


def _landing_api(path, timeout):
    try:
        result = subprocess.run(["gh", "api", path], capture_output=True, text=True,
                                timeout=timeout, check=True)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None


def merged_pr_times(repo, numbers, *, timeout=10.0):
    """Merge time of each PR in ``numbers`` that GitHub reports as merged (#1414).

    One GraphQL query per 100 PRs, all within ``timeout`` seconds. A PR that is
    open, closed, missing from the reply or not read in time is left out; this
    never raises. A missing PR makes ``gh`` exit nonzero next to valid data for
    the others, so the reply is read whatever the exit code.
    """
    slug = _repo_slug(repo)
    if not slug:
        return {}
    owner, name = slug.split("/")
    wanted = sorted(numbers)
    deadline = time.monotonic() + timeout
    merged = {}
    for start in range(0, len(wanted), 100):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        fields = " ".join(f"p{n}:pullRequest(number:{n}){{number state mergedAt}}"
                          for n in wanted[start:start + 100])
        try:
            result = subprocess.run(
                ["gh", "api", "graphql", "-f",
                 f'query={{repository(owner:"{owner}",name:"{name}"){{{fields}}}}}'],
                capture_output=True, text=True, timeout=remaining)
            nodes = json.loads(result.stdout)["data"]["repository"]
            for n in wanted[start:start + 100]:
                node = nodes.get(f"p{n}")
                if (isinstance(node, dict) and node.get("number") == n
                        and node.get("state") == "MERGED"):
                    at = _parse_github_iso_timestamp(node.get("mergedAt"))
                    if at is not None:
                        merged[n] = at
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError,
                AttributeError) as exc:
            logger.warning("merged PR lookup failed for %s: %s", slug, type(exc).__name__)
    return merged


def commit_contains(repo, head, ancestor, *, timeout=5.0):
    """Verify the direction of a comparison between two immutable GitHub commits."""
    slug = _repo_slug(repo)
    if not slug or not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{40}", s)
                           for s in (ancestor, head)):
        return False
    if head == ancestor:
        return True
    data = _landing_api(f"repos/{slug}/compare/{ancestor}...{head}?per_page=1", timeout)
    if not isinstance(data, dict) or data.get("status") != "ahead":
        return False
    return all(isinstance(data.get(key), dict) and data[key].get("sha") == ancestor
               for key in ("base_commit", "merge_base_commit"))


def integration_entries(body):
    """The ``(pr, sha)`` pairs of a body's ``Integration-of:`` line; ``None`` without one.

    Raises ``ValueError`` when the line is doubled, empty or malformed.
    """
    lines = [line for line in body.splitlines() if line.startswith("Integration-of:")]
    if not lines:
        return None
    if len(lines) != 1:
        raise ValueError("more than one Integration-of: line")
    entries = lines[0].removeprefix("Integration-of:").split()
    if not entries or not all(
            re.fullmatch(r"#[1-9][0-9]*@[0-9a-fA-F]{40}", token) for token in entries):
        raise ValueError("Integration-of: line must list #<pr>@<full head sha>")
    pairs = [token[1:].lower().split("@") for token in entries]
    return [(int(number), sha) for number, sha in pairs]


def _integration_entries(body):
    """The ``#number@sha`` tokens of the one auto_batch trailer; none if malformed."""
    try:
        entries = integration_entries(body) if isinstance(body, str) else None
    except ValueError:
        return []
    return [f"#{number}@{sha}" for number, sha in entries or ()]


def _integration_lists(body, number, sha):
    """Accept the auto_batch trailer only with a single, unambiguous leaf binding."""
    try:
        entries = integration_entries(body) if isinstance(body, str) else None
    except ValueError:
        return False
    return [head for pr, head in entries or () if pr == number] == [sha]


def pull_body(repo, number, *, timeout=5.0):
    """The PR's body text (``""`` when empty), or ``None`` when it was not read."""
    slug = _repo_slug(repo)
    data = _landing_api(f"repos/{slug}/pulls/{number}", timeout) if slug else None
    if not isinstance(data, dict) or data.get("number") != number or "body" not in data:
        return None
    body = data["body"]
    return "" if body is None else body if isinstance(body, str) else None


def landing_base_tip(repo, branch, *, timeout=5.0):
    """Pin the requested branch by name, including for non-default targets."""
    slug = _repo_slug(repo)
    if not slug or not isinstance(branch, str) or not branch:
        return None
    data = _landing_api(f"repos/{slug}/branches/{quote(branch, safe='')}", timeout)
    if not isinstance(data, dict) or data.get("name") != branch:
        return None
    commit = data.get("commit")
    return commit.get("sha") if isinstance(commit, dict) else None


def _pull_identity(pull, repo, number, state="closed"):
    if (not isinstance(pull, dict) or pull.get("number") != number
            or pull.get("state") != state):
        return None
    base, head = pull.get("base"), pull.get("head")
    target = base.get("repo") if isinstance(base, dict) else None
    if (not isinstance(target, dict) or target.get("full_name") != repo
            or not isinstance(base.get("ref"), str) or not base["ref"]
            or not isinstance(head, dict)):
        return None
    source = head.get("sha")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source):
        return None
    return source, pull.get("merge_commit_sha"), pull.get("merged_at"), base["ref"]


def verified_landing_at(repo, number, meta, branch, tip, *, timeout=5.0):
    """Join the reviewed source to a merged pull and its commit on the pinned base.

    A squash has no parent edge to its source. Require GitHub's association
    *from the landed commit* to agree with the pull snapshot on the complete
    source/target binding. A trailer only selects a possible containing pull.
    A direct merge into another branch lands once its merge commit is in the
    requested branch's history (#1495); ``tip`` pins that branch. A batch must
    still target ``branch``, as must the leaf pull it carries.

    A leaf that is still open also landed when a merged batch carried its head
    (#1329): a squashed batch does not close it. Only callers that ask for the
    open pull (``pr_landing_metadata(open_pull=True)``) see that case. An
    earlier batch that was closed unmerged names the same leaf, so there only
    merged pulls are candidates.
    """
    slug = _repo_slug(repo)
    leaf = meta.get("pull")
    leaf_open = meta["state"] == "open"
    identity = _pull_identity(leaf, slug, number, "open" if leaf_open else "closed")
    if not slug or not tip or not identity or identity[0] != meta["head_sha"]:
        return None
    sha = identity[0]
    if meta["state"] == "merged":
        pull = leaf
    elif (meta["state"] in ("closed", "open") and leaf.get("merged") is False
            and identity[3] == branch):
        associated = _landing_api(f"repos/{slug}/commits/{sha}/pulls", timeout)
        if not isinstance(associated, list):
            return None
        matches = [item for item in associated if isinstance(item, dict)
                   and (not leaf_open or item.get("merged_at"))
                   and _integration_lists(item.get("body"), number, sha)]
        if len(matches) != 1:
            return None
        carrier = matches[0].get("number")
        if type(carrier) is not int or carrier <= 0 or carrier == number:
            return None
        pull = _landing_api(f"repos/{slug}/pulls/{carrier}", timeout)
        identity = _pull_identity(pull, slug, carrier)
        if (not identity or identity[3] != branch
                or identity != _pull_identity(matches[0], slug, carrier)
                or not _integration_lists(pull.get("body"), number, sha)
                or not commit_contains(slug, identity[0], sha, timeout=timeout)):
            return None
        number = carrier
    else:
        return None

    _, landed, timestamp, _ = identity
    at = _parse_github_iso_timestamp(timestamp)
    if (pull.get("merged") is not True or not at
            or not isinstance(landed, str) or not re.fullmatch("[0-9a-f]{40}", landed)):
        return None
    introduced = _landing_api(f"repos/{slug}/commits/{landed}/pulls", timeout)
    if not isinstance(introduced, list):
        return None
    bindings = [p for p in introduced if isinstance(p, dict) and p.get("number") == number]
    if (len(bindings) != 1 or bindings[0].get("merged", True) is not True
            or _pull_identity(bindings[0], slug, number) != identity):
        return None
    return at if commit_contains(slug, tip, landed, timeout=timeout) else None


def replaced_integration_at(repo, number, meta, branch, tip, *, deadline, timeout=5.0):
    """When the work of a closed, unmerged integration started to land (#1543).

    At least one constituent must have landed at exactly its listed sha, and
    every other one must be an open pull at the listed sha or a later one. The
    earliest landing is returned, so that an approval older than it is older
    than all of them. The body line can be edited, so every listed sha must be
    in the history of the integration's final head. ``None`` for anything else,
    including a read that failed or a constituent whose reads were not started
    before ``deadline`` (``time.monotonic()``).
    """
    slug = _repo_slug(repo)
    pull = meta.get("pull")
    identity = _pull_identity(pull, slug, number)
    if (not slug or not tip or not identity or identity[0] != meta["head_sha"]
            or identity[3] != branch or meta["state"] != "closed" or pull.get("merged") is not False):
        return None
    listed = [token[1:].split("@") for token in _integration_entries(pull.get("body"))]
    parts = {int(part): sha for part, sha in listed}
    if len(parts) != len(listed) or number in parts:
        return None
    landed = []
    for part, sha in parts.items():
        if time.monotonic() >= deadline:
            return None
        if not commit_contains(slug, identity[0], sha, timeout=timeout):
            return None
        found = pr_landing_metadata(part, slug, timeout=timeout)
        if found["state"] == "open":
            if not commit_contains(slug, found["head_sha"], sha, timeout=timeout):
                return None
            continue
        at = (verified_landing_at(slug, part, found, branch, tip, timeout=timeout)
              if found["head_sha"] == sha else None)
        if at is None:
            return None
        landed.append(at)
    return min(landed, default=None)


def _pull_file_pages(slug, number, timeout, *, deadline=None):
    """Yield pages, including a final None if the list may be incomplete."""
    for page in range(1, 31):  # GitHub lists at most 3000 files
        if deadline is not None:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                break
        files = _landing_api(
            f"repos/{slug}/pulls/{number}/files?per_page=100&page={page}", timeout)
        if (not isinstance(files, list) or len(files) > 100
                or not all(isinstance(f, dict) for f in files)):
            break
        yield files
        if len(files) < 100:
            return
    yield None


def _pull_changes_text(slug, number, path, timeout):
    """Whether a pull's own diff changes text of ``path``; ``None`` when unreadable."""
    for files in _pull_file_pages(slug, number, timeout):
        if files is None:
            return None
        entry = next((f for f in files if f.get("filename") == path), None)
        if entry is not None:
            counts = entry.get("additions"), entry.get("deletions")
            if any(type(n) is not int or n < 0 for n in counts):
                return None
            status = entry.get("status")
            if status == "removed":
                return False
            if status not in ("added", "modified", "renamed", "copied", "changed"):
                return None
            return sum(counts) > 0
    return False


def _design_path(path):
    if not isinstance(path, str) or '\0' in path:
        return False
    parts = PurePosixPath(path).parts
    return len(parts) > 2 and parts[:2] == ('docs', 'design') and '..' not in parts


def _pull_diff_identity(slug, number, timeout):
    pull = _landing_api(f"repos/{slug}/pulls/{number}", timeout)
    if (not isinstance(pull, dict) or type(pull.get("number")) is not int
            or pull["number"] != number):
        return None
    base, count = pull.get("base"), pull.get("changed_files")
    target = base.get("repo") if isinstance(base, dict) else None
    head = pull.get("head")
    sha = head.get("sha") if isinstance(head, dict) else None
    if (not isinstance(target, dict) or target.get("full_name") != slug
            or not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha)
            or type(count) is not int or not 0 < count < 3000):
        return None
    return sha, count


def pr_changes_only_design(repo, number, *, timeout=5.0):
    """Prove a complete, nonempty docs/design diff on this repo's PR (#1510)."""
    slug = _repo_slug(repo)
    if not slug or type(number) is not int or number <= 0:
        return False
    identity = _pull_diff_identity(slug, number, timeout)
    if not identity:
        return False
    _, count = identity
    seen = set()
    for files in _pull_file_pages(slug, number, timeout):
        if files is None:
            return False
        for entry in files:
            name, status = entry.get("filename"), entry.get("status")
            if (not _design_path(name) or name in seen
                    or status not in ("added", "modified", "removed", "renamed", "copied", "changed")):
                return False
            if ((status in ("renamed", "copied") or "previous_filename" in entry)
                    and not _design_path(entry.get("previous_filename"))):
                return False
            seen.add(name)
    # A push between pages could otherwise hide a code file on an earlier page.
    return len(seen) == count and (count < 100 or _pull_diff_identity(slug, number, timeout) == identity)


def design_rebuild_facts(repo, *, design_pr, artifact_path, refused_pr, branch,
                         base_branch="main", timeout=20.0):
    """The GitHub reads a design rebuild round is judged on (#1515).

    Called before the queue takes its write lock. A read that failed is
    ``None`` (``design_state`` ``"unknown"``); the gate refuses on it.
    """
    facts = {"design_state": "unknown", "design_head": "", "landed_at": None,
             "text_changed": None, "refused_ref": None, "branch_has_pr": None}
    slug = _repo_slug(repo)
    if not slug:
        return facts
    meta = pr_landing_metadata(design_pr, slug, timeout=timeout)
    facts["design_state"], facts["design_head"] = meta["state"], meta["head_sha"]
    if meta["state"] == "merged":
        tip = landing_base_tip(slug, base_branch, timeout=timeout)
        facts["landed_at"] = verified_landing_at(
            slug, design_pr, meta, base_branch, tip, timeout=timeout)
    facts["text_changed"] = _pull_changes_text(slug, design_pr, artifact_path, timeout)
    refused = _landing_api(f"repos/{slug}/pulls/{refused_pr}", timeout)
    head = refused.get("head") if isinstance(refused, dict) else None
    if isinstance(head, dict) and refused.get("number") == refused_pr:
        ref = head.get("ref")
        facts["refused_ref"] = ref if isinstance(ref, str) and ref else None
    facts["branch_has_pr"] = branch_has_pr(branch, slug)
    return facts


def pr_closure_metadata(pr_number: int, repo: Optional[str] = None,
                        timeout: float = 20.0, cwd: Optional[str] = None) -> dict:
    """Return ``{"state": ..., "merged": ..., "closed_at": ...}`` for a PR (#1290).

    Reads ``repos/{repo}/pulls/{pr_number}`` in one REST call. Returns
    ``{"state": "closed", "merged": False, "closed_at": <iso>}`` ONLY when
    GitHub confirms the PR is closed, explicitly unmerged (``merged is False``
    and ``merged_at`` is null/empty), and has a valid timezone-aware
    ``closed_at`` timestamp. Fails closed to
    ``{"state": "unknown", "merged": None, "closed_at": None}`` on any error
    or missing/contradictory payload.
    """
    unknown = {"state": "unknown", "merged": None, "closed_at": None}
    if type(pr_number) is not int or pr_number <= 0 or not check_gh_installed():
        return unknown
    if not repo:
        repo = get_repo(cwd=cwd)
    slug = _repo_slug(repo)
    if not slug:
        return unknown
    try:
        r = subprocess.run(
            ["gh", "api", f"repos/{slug}/pulls/{pr_number}"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return unknown
        data = json.loads(r.stdout or "{}")
    except Exception:
        return unknown
    if not isinstance(data, dict):
        return unknown
    raw_num = data.get("number")
    if raw_num is not None and (type(raw_num) is not int or raw_num != pr_number):
        return unknown
    raw_state = (data.get("state") or "").upper() if isinstance(data.get("state"), str) else ""
    merged_flag = data.get("merged")
    merged_at_raw = data.get("merged_at")
    closed_at_raw = data.get("closed_at")
    closed_at_ts = _parse_github_iso_timestamp(closed_at_raw) if closed_at_raw else None
    closed_at_iso = closed_at_raw.strip() if isinstance(closed_at_raw, str) and closed_at_ts is not None else None
    if merged_flag is True or merged_at_raw:
        merged_at_ts = _parse_github_iso_timestamp(merged_at_raw) if merged_at_raw else None
        if merged_flag is not True or raw_state not in ("CLOSED", "MERGED") or merged_at_ts is None:
            return unknown
        return {"state": "merged", "merged": True, "closed_at": closed_at_iso}
    if raw_state == "OPEN":
        if merged_flag not in (False, None) or closed_at_raw:
            return unknown
        return {"state": "open", "merged": False, "closed_at": None}
    if raw_state == "CLOSED":
        if merged_flag is not False or closed_at_iso is None:
            return unknown
        return {"state": "closed", "merged": False, "closed_at": closed_at_iso}
    return unknown


COORDINATOR_HOLD_LABEL = "crew:hold"
COORDINATOR_HOLD = "coordinator_hold"
HOLD_LABEL_UNREADABLE = "coordinator_hold_unreadable"


def pr_label_names(pr_number: int, repo: Optional[str] = None,
                   timeout: float = 20.0) -> Optional[set]:
    """The PR's label names, or None when they could not be read."""
    if not pr_number or not repo or not check_gh_installed():
        return None
    try:
        r = subprocess.run(
            ["gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "labels"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return None
        labels = json.loads(r.stdout or "").get("labels")
    except Exception:
        return None
    if not isinstance(labels, list):
        return None
    names = [label.get("name") if isinstance(label, dict) else None for label in labels]
    if not all(isinstance(name, str) and name for name in names):
        return None  # an unreadable entry could be the hold
    return set(names)


def pr_hold_reason(pr_number: int, repo: Optional[str] = None) -> Optional[str]:
    """Why an auto-merge of this PR must not happen now, or None (#1082).

    Re-reads the PR labels at merge time. ``crew:hold`` is the coordinator's
    written hold: ``coordinator_hold``. A labels read that fails for any
    reason blocks too (``coordinator_hold_unreadable``): an unread hold is
    not an absent hold. The coordinator adds and removes the label; this
    never writes to GitHub.
    """
    names = pr_label_names(pr_number, repo=repo)
    if names is None:
        return HOLD_LABEL_UNREADABLE
    return COORDINATOR_HOLD if COORDINATOR_HOLD_LABEL in names else None


def get_pr_closure_actor(pr_number: int, repo: Optional[str] = None,
                         timeout: float = 20.0, cwd: Optional[str] = None) -> str:
    """Return the last PR-close event actor when GitHub exposes one."""
    slug = _repo_slug(repo or get_repo(cwd=cwd))
    if not pr_number or not slug:
        return ""
    try:
        result = subprocess.run(
            ["gh", "api", "--paginate", f"repos/{slug}/issues/{pr_number}/events",
             "--jq", '.[] | select(.event=="closed") | .actor.login'],
            capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            return ""
        actors = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return actors[-1] if actors else ""
    except Exception:
        return ""


def pr_has_comment_containing(pr_number: int, needle: str,
                              repo: Optional[str] = None,
                              timeout: float = 20.0) -> Optional[bool]:
    """Does this PR already carry a comment containing `needle`?

    ``None`` when it cannot be determined — the caller decides what to do with
    that, and must not read it as "no".
    """
    if not pr_number or not needle or not check_gh_installed():
        return None
    if not repo:
        repo = get_repo()
    if not repo:
        return None
    try:
        r = subprocess.run(
            ["gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "comments"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            _log_gh_failure("pr_has_comment_containing", repo, pr_number, r)
            return None
        comments = (json.loads(r.stdout or "{}") or {}).get("comments") or []
    except Exception:
        return None
    return any(needle in (c.get("body") or "") for c in comments)


def pr_comments(pr_number: int, repo: Optional[str] = None,
                timeout: float = 20.0) -> Optional[list]:
    """Read PR issue comments; ``None`` means the GitHub read was unavailable."""
    if not pr_number or not check_gh_installed():
        return None
    slug = _repo_slug(repo or get_repo())
    if not slug:
        return None
    try:
        result = subprocess.run(
            ["gh", "api", "--paginate", f"repos/{slug}/issues/{pr_number}/comments",
             "--jq", ".[] | {body: .body}"],
            capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            _log_gh_failure("pr_comments", slug, pr_number, result)
            return None
        return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        return None


def post_pr_comment(pr_number: int, body: str, repo: Optional[str] = None) -> bool:
    """Post an arbitrary comment on a PR. Returns True on success.

    `post_review_comment` renders a review verdict; this is the plain channel
    for the automation itself to speak — e.g. saying that the automated fix
    budget is spent and the PR is now waiting on a human (#244).
    """
    if not check_gh_installed():
        return False
    if not repo:
        repo = get_repo()
    if not repo:
        return False
    try:
        result = subprocess.run(
            ["gh", "pr", "comment", str(pr_number), "--repo", repo, "--body", body],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode == 0
    except Exception:
        return False


def pr_head_sha(pr_number: int, repo: Optional[str] = None,
                timeout: float = 20.0, cwd: Optional[str] = None) -> str:
    """The commit a PR currently points at, or ``""`` when it cannot be read.

    Read the PR head from the REST API; this gh build rejects headRefOid.

    `repo` should be supplied by the caller as a slug or GitHub remote URL.
    The `cwd` fallback exists for callers that know a checkout but not its
    slug; falling through to neither means asking whatever repository the
    process happens to be standing in.
    """
    if not pr_number or not check_gh_installed():
        return ""
    if not repo:
        repo = get_repo(cwd=cwd)
    if not repo:
        return ""
    repo = _repo_slug(repo)
    if not repo:
        return ""
    try:
        r = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{pr_number}", "--jq", ".head.sha"],
            capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return ""
        sha = (r.stdout or "").strip().lower()
        return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else ""
    except Exception:
        return ""


def branch_head_sha(branch: str, repo: str, timeout: float = 5.0) -> str:
    """Return a repository branch's current commit, or ``""`` if unknown."""
    if (not branch or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            or branch.startswith("-") or "\n" in branch):
        return ""
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--exit-code", f"https://github.com/{repo}.git",
             f"refs/heads/{branch}"],
            capture_output=True, text=True, timeout=timeout,
        )
        sha = (result.stdout or "").split("\t", 1)[0].strip().lower()
        return sha if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else ""
    except Exception:
        return ""


def post_discussion_comment(
    issue_number: int,
    topic: str,
    synthesis: str,
    repo: Optional[str] = None,
) -> bool:
    """Post a `crew discuss` synthesis as a comment on a GitHub issue (#219).
    Returns True on success.

    `crew discuss` only ever wrote the synthesis to a local file
    (--output, default synthesis.md) — a caller that isn't sitting at the
    terminal that ran it (a bot invoking it as a subprocess, a scheduled
    job) had no way to actually receive the result short of separately
    reading that file. --post-to <issue> gives it an active delivery path,
    the same way review/test results already post to PRs.
    """
    if not check_gh_installed():
        return False
    if not repo:
        repo = get_repo()
    if not repo:
        return False

    body = f"[agent_crew discuss] {topic}\n\n{synthesis}"

    try:
        result = subprocess.run(
            ["gh", "issue", "comment", str(issue_number), "--repo", repo, "--body", body],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode == 0
    except Exception:
        return False


def branch_has_pr(branch: str, repo: Optional[str] = None) -> Optional[bool]:
    """Return True iff `branch` has an open OR closed GitHub PR (#216).

    Used to decide whether a review retry is even winnable before spending
    an agent invocation on it — `gh pr list --head <branch>` is a cheap,
    deterministic check the dispatcher can run itself, instead of
    dispatching a whole review task only for the agent to independently
    rediscover "no PR exists for this branch" for the second or third time
    in a row. ``None`` means the lookup is unknown; callers must defer.
    """
    if not branch or not check_gh_installed():
        return None
    if not repo:
        repo = get_repo()
    if not repo:
        return None
    try:
        result = subprocess.run(
            ["gh", "pr", "list", "--repo", repo, "--head", branch,
             "--state", "all", "--json", "number", "--limit", "1"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return None
        return bool(json.loads(result.stdout or "[]"))
    except Exception:
        return None


def pr_number_for_branch(branch: str, repo: Optional[str] = None,
                          timeout: float = 15.0, *, state: str = "all") -> Optional[int]:
    """Like `branch_has_pr`, but returns the PR number instead of a bool.

    #496: a `claude_cloud` dispatch has no local callback to this
    dispatcher, so a PR is discovered the same way `branch_has_pr` already
    does — by branch name — and the number is what the review cascade
    (`pipeline.auto_enqueue_review`) actually needs. Unlike `branch_has_pr`,
    this fails CLOSED (returns ``None``) on any error: "unknown" must never
    be read as "PR exists", the way it can be for a skip-a-futile-retry
    decision.
    """
    if not branch or not check_gh_installed():
        return None
    if not repo:
        repo = get_repo()
    if not repo:
        return None
    try:
        result = subprocess.run(
            ["gh", "pr", "list", "--repo", repo, "--head", branch,
             "--state", state, "--json", "number", "--limit", "1"],
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode != 0:
            return None
        rows = json.loads(result.stdout or "[]")
        if not rows:
            return None
        number = rows[0].get("number")
        return int(number) if isinstance(number, int) else None
    except Exception:
        return None


def branch_head_commit_message(branch: str, repo: Optional[str] = None,
                                timeout: float = 15.0) -> Optional[str]:
    """The HEAD commit message on a remote branch, via `gh api` (no local
    fetch needed).

    #496: a cloud session's terminal outcome (ALREADY_FIXED, BLOCKED_FOR_CLOUD,
    NEEDS_DECISION, FAILED) does not require a PR, so PR discovery alone
    cannot observe it. This reads the same signal the issue's own contract
    asks a cloud session to leave behind (a final outcome line), from a
    branch that may exist with no open PR. Returns ``None`` — never a
    guess — on any error, missing branch, or missing `gh` installation.
    """
    if not branch or not check_gh_installed():
        return None
    if not repo:
        repo = get_repo()
    repo = _repo_slug(repo)
    if not repo:
        return None
    try:
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{branch}", "--jq", ".commit.message"],
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode != 0:
            return None
        message = (result.stdout or "").strip()
        return message or None
    except Exception:
        return None


def get_pr_url(repo: Optional[str], pr_number: str) -> str:
    """Format a PR URL from repo and PR number."""
    if not repo:
        repo = get_repo() or "owner/repo"
    return f"https://github.com/{repo}/pull/{pr_number}"


def _legacy_head_only_gate() -> bool:
    from agent_crew.script_tester import RECEIPT_ROLLBACK_ENV
    return os.getenv(RECEIPT_ROLLBACK_ENV) == "1"


RECEIPT_STATUS_CONTEXT = "crew/independent-review"


def _required_checks_evidence(repo: str, branch: Optional[str]) -> dict:
    """Reason "" only when *branch* requires strict, up-to-date receipt status.

    GitHub's strict required checks are what close the race left after our last
    base read: a head-bound success cannot merge once the base moves. Only a
    proven outside-scope destination may use the pre-receipt head-only path;
    unreadable or malformed protection evidence refuses authority.
    """
    evidence = {"destination_branch": branch or "", "reason": "destination_unresolved"}
    if not repo or not isinstance(branch, str) or not branch:
        return evidence
    try:
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/branches/{quote(branch, safe='')}"
                          "/protection/required_status_checks"],
            capture_output=True, text=True, timeout=20)
    except Exception:
        logger.exception("required status checks lookup failed")
        evidence["reason"] = "protection_read_failed"
        return evidence
    if result.returncode != 0:
        # stderr is diagnostic text, not proof that this destination is
        # unprotected. Require an exact status and message from the API.
        try:
            error = json.loads(result.stdout or "")
        except (TypeError, ValueError):
            error = None
        unprotected = isinstance(error, dict) and (
            str(error.get("status")), error.get("message")
        ) in (
            ("404", "Branch not protected"),
            ("403", "Upgrade to GitHub Pro or make this repository public to enable this feature."),
        )
        evidence["reason"] = ("destination_unprotected" if unprotected
                              else "protection_read_failed")
        return evidence
    try:
        data = json.loads(result.stdout or "")
        strict = data["strict"]
        if not any(key in data for key in ("contexts", "checks")):
            raise ValueError("required check identities missing")
        contexts, checks = data.get("contexts", []), data.get("checks", [])
        if (not isinstance(contexts, list) or
                any(not isinstance(context, str) or not context.strip()
                    for context in contexts) or
                not isinstance(checks, list) or
                any(not isinstance(check, dict) or
                    not isinstance(check.get("context"), str) or
                    not check["context"].strip() for check in checks)):
            raise ValueError("malformed required check identities")
        contexts = set(contexts) | {check["context"] for check in checks}
    except Exception:
        evidence["reason"] = "protection_unknown"
        return evidence
    evidence["destination_strict"] = strict
    evidence["reason"] = ("protection_unknown" if not isinstance(strict, bool)
                          else "destination_not_strict" if not strict
                          else "review_check_not_required"
                          if RECEIPT_STATUS_CONTEXT not in contexts
                          else "")
    return evidence


def receipt_destination(repo: str, pr_number: Optional[int]) -> dict:
    """Decide whether this PR's destination may use the suite receipt path."""
    repo = _repo_slug(repo)
    evidence = {"reason": "destination_unresolved"}
    if not repo or not pr_number:
        return evidence
    try:
        current = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{pr_number}"],
            capture_output=True, text=True, timeout=20)
        if current.returncode != 0:
            return evidence
        branch = json.loads(current.stdout)["base"]["ref"]
    except Exception:
        logger.exception("receipt destination lookup failed")
        return evidence
    return _required_checks_evidence(repo, branch)


def receipt_destination_head_only(destination: dict) -> bool:
    """Only positive evidence of an outside-scope destination permits fallback."""
    return destination.get("reason") in {
        "destination_unprotected", "destination_not_strict", "review_check_not_required",
    }


def _receipt_path_refusal(repo: str, pr_number: Optional[int],
                          expected: Optional[dict]) -> Optional[dict]:
    """None selects the pre-receipt head-only path; a dict is receipt evidence.

    With receipt inputs the identities and destination are re-read at this
    call. Without them a strict destination refuses (head-only success is not
    receipt authority there); unknown destinations also refuse. Only proven
    outside-scope destinations keep today's behaviour.
    """
    if _legacy_head_only_gate():
        return None
    if expected:
        return receipt_boundary(repo, pr_number, expected)
    destination = receipt_destination(repo, pr_number)
    if receipt_destination_head_only(destination):
        logger.info("receipt path not used for PR #%s on %s: %s",
                    pr_number, repo, destination["reason"])
        return None
    destination["reason"] = destination["reason"] or "receipt_missing"
    return destination


def receipt_boundary(repo: str, pr_number: Optional[int], expected: Optional[dict]) -> dict:
    """Re-read identities and destination strictness for a validated receipt.

    Strict required checks enforce freshness across the remaining read/write
    race; --match-head-commit also pins the merge to the approved head. A
    destination that is no longer strict refuses the receipt path.
    """
    evidence = {"reason": "receipt_missing"}
    if not expected or not expected.get("head_sha") or not expected.get("base_sha"):
        return evidence
    evidence.update(reason="receipt_boundary_unavailable",
                    tested_base_sha=expected["base_sha"],
                    tested_head_sha=expected["head_sha"])
    repo = _repo_slug(repo)
    if not repo or not pr_number:
        return evidence
    try:
        current = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{pr_number}"],
            capture_output=True, text=True, timeout=20)
        if current.returncode == 0:
            data = json.loads(current.stdout)
            base, head = data["base"]["sha"], data["head"]["sha"]
            evidence.update(current_base_sha=base, current_head_sha=head)
            evidence["reason"] = ("head_changed" if head != expected["head_sha"]
                                  else "base_changed" if base != expected["base_sha"]
                                  else "")
            if not evidence["reason"]:
                evidence.update(_required_checks_evidence(repo, data["base"].get("ref")))
    except Exception:
        logger.exception("same-base boundary lookup failed")
    return evidence


def defer_receipt_publication(repo: str, pr_number: Optional[int], expected: dict) -> dict:
    """Invalidate a prior success when receipt validation or freshness fails."""
    evidence = receipt_boundary(repo, pr_number, expected)
    evidence["reason"] = evidence["reason"] or "receipt_invalid"
    evidence["invalidation_published"] = False
    repo = _repo_slug(repo)
    sha = expected.get("head_sha", "")
    if not repo or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        return evidence
    # Invalidate a previously persisted success even when the identity lookup
    # fails. Failure to write pending remains a local refusal, never a PASS.
    try:
        result = subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{repo}/statuses/{sha}",
             "-f", "state=pending", "-f", "context=crew/independent-review",
             "-f", f"description={evidence['reason']}; same-base merge blocked"],
            capture_output=True, text=True, timeout=20)
        evidence["invalidation_published"] = result.returncode == 0
    except Exception:
        logger.exception("same-base status invalidation failed")
    return evidence


def merge_pr(
    pr_number: int,
    merge_method: str = "squash",
    repo: Optional[str] = None,
    *, expected: Optional[dict] = None, refusal: Optional[dict] = None,
    delete_branch: bool = False,
) -> bool:
    """Merge a fresh receipt-bound head via gh CLI.

    merge_method must be one of: squash, merge, rebase.
    Failures are swallowed and return False so callers never crash the pipeline (#171).
    """
    if not check_gh_installed():
        return False
    if not repo:
        repo = get_repo()
    if not repo:
        return False
    boundary = _receipt_path_refusal(repo, pr_number, expected)
    if boundary is not None and boundary["reason"]:
        if refusal is not None:
            refusal.update(boundary)
        return False
    try:
        result = subprocess.run(
            [
                "gh", "pr", "merge", str(pr_number),
                f"--{merge_method}",
                "--repo", repo,
                *(["--delete-branch"] if delete_branch else []),
                *(["--match-head-commit", expected["head_sha"]] if expected else []),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode == 0
    except Exception:
        return False


def independent_review_succeeded(pr_number: int, repo: str, *,
                                 expected: Optional[dict] = None,
                                 refusal: Optional[dict] = None) -> bool:
    """Read success on a fresh receipt-bound head (or legacy rollback head).

    A missing status, failed API call, or changed head is not merge authority.
    GitHub's combined-status endpoint lists the latest state for each context.
    """
    boundary = _receipt_path_refusal(repo, pr_number, expected)
    if boundary is not None and boundary["reason"]:
        if refusal is not None:
            refusal.update(boundary)
        return False
    repo = _repo_slug(repo)
    if not repo or not check_gh_installed():
        return False
    try:
        sha = expected["head_sha"] if expected else pr_head_sha(pr_number, repo=repo)
        if not sha:
            return False
        status = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{sha}/status"],
            capture_output=True, text=True, timeout=20)
        if status.returncode != 0:
            return False
        statuses = json.loads(status.stdout or "{}").get("statuses", [])
        return any(s.get("context") == "crew/independent-review"
                   and s.get("state") == "success" for s in statuses)
    except Exception:
        return False


def _actions_job_never_started(repo: str, run: dict) -> tuple[bool, str]:
    """Confirm a failed Actions check had no runner and no steps.

    A missing or unreadable job is a normal failed check, never an exemption.
    """
    app = run.get("app")
    if (run.get("conclusion") != "failure"
            or not isinstance(app, dict) or app.get("slug") != "github-actions"
            or type(run.get("id")) is not int):
        return False, ""
    try:
        job = subprocess.run(
            ["gh", "api", f"repos/{repo}/actions/jobs/{run['id']}"],
            capture_output=True, text=True, timeout=20)
        if job.returncode:
            return False, ""
        data = json.loads(job.stdout or "{}")
        if (not isinstance(data, dict) or data.get("runner_name") not in (None, "")
                or data.get("runner_id") not in (None, 0, "")
                or data.get("steps") != []):
            return False, ""
        return True, str(data.get("html_url") or run.get("html_url") or "")
    except Exception:
        return False, ""


def head_checks_state(repo: str, sha: str) -> tuple[str, str]:
    """Return (green|red|infra_unavailable|pending|none|error, detail) for CI.

    Check runs and commit statuses are separate GitHub APIs. Ignore skipped
    runs and the crew review status, which is verified independently.
    """
    repo = _repo_slug(repo)
    if not repo or not re.fullmatch(r"[0-9a-fA-F]{40}", sha or "") or not check_gh_installed():
        return "error", "CI identity unavailable"
    try:
        runs = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
             "--paginate"],
            capture_output=True, text=True, timeout=20)
        statuses = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{sha}/status"],
            capture_output=True, text=True, timeout=20)
        if runs.returncode or statuses.returncode:
            return "error", "CI checks lookup failed"
        # This gh version has no --slurp: --paginate concatenates page objects.
        raw = runs.stdout or "{}"
        decoder = json.JSONDecoder()
        pages = []
        offset = 0
        while offset < len(raw):
            while offset < len(raw) and raw[offset].isspace():
                offset += 1
            if offset < len(raw):
                page, offset = decoder.raw_decode(raw, offset)
                pages.extend(page if isinstance(page, list) else [page])
        status_data = json.loads(statuses.stdout or "{}")
        check_runs = [run for page in pages for run in page.get("check_runs", [])]
        latest_statuses = status_data.get("statuses", [])
        if not isinstance(check_runs, list) or not isinstance(latest_statuses, list):
            return "error", "CI checks response malformed"
        # GitHub can return prior attempts. Use the newest run for each check
        # name and the newest commit status for each context.
        latest_runs = {}
        for run in check_runs:
            name = str(run.get("name") or "check run")
            if name not in latest_runs or run.get("id", 0) > latest_runs[name].get("id", 0):
                latest_runs[name] = run
        latest_by_context = {}
        for status in latest_statuses:
            latest_by_context.setdefault(str(status.get("context") or "commit status"), status)
        red = []
        infra_unavailable = []
        pending = []
        for run in latest_runs.values():
            if run.get("conclusion") == "skipped":
                continue
            name = str(run.get("name") or "check run")
            if run.get("conclusion") in ("failure", "cancelled", "timed_out"):
                never_started, url = _actions_job_never_started(repo, run)
                if never_started:
                    infra_unavailable.append(f"{name} ({url})" if url else name)
                else:
                    red.append(name)
            elif (run.get("status") != "completed" or
                  run.get("conclusion") not in ("success", "neutral")):
                pending.append(name)
        for status in latest_by_context.values():
            name = str(status.get("context") or "commit status")
            if name == "crew/independent-review":
                continue
            if status.get("state") in ("failure", "error"):
                red.append(name)
            elif status.get("state") == "pending":
                pending.append(name)
        if red:
            return "red", ", ".join(red[:5])
        if infra_unavailable:
            return "infra_unavailable", ", ".join(infra_unavailable[:5])
        if pending:
            return "pending", ", ".join(pending[:5])
        return ("green" if any(run.get("conclusion") != "skipped"
                               for run in latest_runs.values()) or any(
            s.get("context") != "crew/independent-review" for s in latest_statuses)
            else "none"), ""
    except Exception as exc:
        return "error", type(exc).__name__


def independent_review_for_head(queue, pr_number: int, repo: str,
                                review_task_id: str = "") -> tuple[str, str, str, str]:
    """Return (head SHA, reviewer agent, review task id, reason) for the latest independent approval.

    Empty SHA means there is no authority to publish a success status or merge.
    Attribution is dispatch evidence, not a provider name inferred from prose.
    """
    head = pr_head_sha(pr_number, repo=repo)
    if not head:
        return "", "", "", "PR head unavailable"
    latest = queue.latest_completed_review_for_pr(pr_number)
    if not latest:
        return "", "", "", "no completed review for PR"
    if review_task_id and latest.task_id != review_task_id:
        return "", "", "", f"latest completed review is {latest.task_id}"
    if latest.verdict != "approve":
        return "", "", "", f"latest review {latest.task_id} is {latest.verdict or 'without verdict'}"
    reviewed_sha = (latest.context or {}).get("reviewed_sha")
    if not isinstance(reviewed_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", reviewed_sha):
        return "", "", "", f"review {latest.task_id} lacks reviewed_sha"
    if reviewed_sha.lower() != head:
        return "", "", "", f"PR head {head[:7]} differs from reviewed SHA {reviewed_sha[:7]}"
    from agent_crew.conformance_gate import _task_bound_to_pr

    reviewer = queue.get_attribution(latest.task_id) or {}
    author = {}
    current = latest
    seen = {latest.task_id}
    visited_contexts = []
    review_chain_bound = (current.task_type == "review" and _task_bound_to_pr(current, pr_number))
    reached_review_root = False
    for _ in range(10):
        context = current.context if isinstance(current.context, dict) else {}
        visited_contexts.append(context)
        parent_id = next((context[key] for key in
                          ("prev_task_id", "retry_of", "original_task_id")
                          if isinstance(context.get(key), str) and context[key]), None)
        if not parent_id:
            reached_review_root = review_chain_bound and current.task_type == "review"
            break
        if parent_id in seen:
            break
        seen.add(parent_id)
        parent = queue.get_task(parent_id, compact=True)
        if parent is None:
            break
        if parent.task_type == "implement":
            author = queue.get_attribution(parent_id) or {}
            break
        if parent.task_type != "review" or not _task_bound_to_pr(parent, pr_number):
            review_chain_bound = False
        current = parent
    reviewer_agent, author_agent = reviewer.get("agent"), (author or {}).get("agent")
    if not reviewer_agent:
        return "", "", "", "author or reviewer attribution unavailable"
    if not author_agent:
        if not reached_review_root:
            return "", "", "", "author or reviewer attribution unavailable"
        declared_families: set[str] = set()
        for ctx in visited_contexts:
            if "implementer_agent" not in ctx or ctx["implementer_agent"] is None:
                continue
            raw_author = ctx["implementer_agent"]
            if not isinstance(raw_author, str):
                return "", "", "", "invalid declared implementer_agent"
            cleaned = raw_author.strip()
            if not cleaned:
                continue
            family = provider_family(cleaned)
            if not family:
                return "", "", "", "invalid declared implementer_agent"
            declared_families.add(family)
        reviewer_family = provider_family(reviewer_agent)
        matches_reviewer = bool(reviewer_family and reviewer_family in declared_families)
        has_conflict = len(declared_families) > 1
        if matches_reviewer and has_conflict:
            families = ", ".join(sorted(declared_families))
            return (
                "", "", "",
                f"reviewer agent equals implementer agent ({reviewer_agent}); "
                f"conflicting declared implementer_agent families ({families})",
            )
        if matches_reviewer:
            return "", "", "", f"reviewer agent equals implementer agent ({reviewer_agent})"
        if has_conflict:
            families = ", ".join(sorted(declared_families))
            return "", "", "", f"conflicting declared implementer_agent families ({families})"
        return head, reviewer_agent, latest.task_id, "independent approval"
    if provider_family(reviewer_agent) == provider_family(author_agent):
        return "", "", "", f"reviewer agent equals implementer agent ({reviewer_agent})"
    return head, reviewer_agent, latest.task_id, "independent approval"


def publish_independent_review_status(repo: str, sha: str, review_task_id: str,
                                      reviewer_agent: str, *, pr_number: Optional[int] = None,
                                      expected: Optional[dict] = None,
                                      refusal: Optional[dict] = None) -> bool:
    """Publish approval only while validated receipt identities are current.

    Destinations outside the receipt path (see ``receipt_destination``) keep
    the head-only publisher.
    """
    repo = _repo_slug(repo)
    if (not repo or not re.fullmatch(r"[0-9a-fA-F]{40}", sha or "") or
            not review_task_id or not reviewer_agent or not check_gh_installed()):
        return False
    boundary = _receipt_path_refusal(repo, pr_number, expected)
    if boundary is not None:
        if expected and expected.get("head_sha") != sha:
            boundary["reason"] = "head_changed"
        if boundary["reason"]:
            if refusal is not None:
                refusal.update(boundary)
            defer_receipt_publication(repo, pr_number, expected or {"head_sha": sha})
            return False
    description = f"{reviewer_agent} approved ({review_task_id})"[:140]
    try:
        result = subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{repo}/statuses/{sha}",
             "-f", "state=success", "-f", "context=crew/independent-review",
             "-f", f"description={description}"],
            capture_output=True, text=True, timeout=20)
        if result.returncode != 0:
            _log_gh_failure("publish_independent_review_status", repo, None, result)
        return result.returncode == 0
    except Exception:
        return False
