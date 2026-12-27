"""GitHub integration for crew run workflow."""

from datetime import datetime
import hashlib
import json
import logging
import math
import os
import re
import subprocess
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
                        timeout: float = 20.0, cwd: Optional[str] = None) -> dict:
    """Return ``{"state": ..., "head_sha": ..., "merged_at": ...}`` for a PR (#1092).

    Reads ``repos/{repo}/pulls/{pr_number}`` in one REST call (the same
    endpoint :func:`pr_head_sha` and :func:`receipt_boundary` use) so merge
    state, merge timestamp, and source ``head.sha`` come from a single
    snapshot. ``head_sha`` is the PR branch's source HEAD commit, never the
    squash/merge commit SHA on the base branch. Fails closed to
    ``{"state": "unknown", "head_sha": "", "merged_at": None}`` on any error
    or missing/contradictory payload.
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
        return {"state": "merged", "head_sha": head_sha, "merged_at": merged_at}
    if merged_flag not in (False, None):
        return unknown
    if raw_state == "OPEN":
        return {"state": "open", "head_sha": head_sha, "merged_at": None}
    if raw_state == "CLOSED":
        return {"state": "closed", "head_sha": head_sha, "merged_at": None}
    return unknown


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
        # unprotected. Require the API's specific, typed 404 response.
        try:
            error = json.loads(result.stdout or "")
        except (TypeError, ValueError):
            error = None
        unprotected = (isinstance(error, dict)
                       and error.get("status") in ("404", 404)
                       and error.get("message") == "Branch not protected")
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


_UNCERTAIN_BOUNDARY_REASONS = frozenset({
    "receipt_boundary_unavailable",
    "protection_read_failed",
    "protection_unknown",
    "destination_unresolved",
})

_VALID_COMMIT_STATUS_STATES = frozenset({"success", "pending", "failure", "error"})


def independent_review_status_description(
    reviewer_agent: str,
    review_task_id: str,
    *,
    expected: Optional[dict] = None,
    receipt_digest: str = "",
) -> str:
    """Format the 140-char commit status description bound to review + receipt."""
    base = f"{reviewer_agent} approved ({review_task_id})"
    tag_parts = []
    if isinstance(expected, dict):
        base_sha = expected.get("base_sha")
        if isinstance(base_sha, str) and base_sha.strip():
            tag_parts.append(f"base={base_sha.strip()[:12]}")
    if isinstance(receipt_digest, str) and receipt_digest.strip():
        tag_parts.append(f"rcpt={receipt_digest.strip()[:12]}")
    if not tag_parts:
        return base[:140]
    suffix = " [" + " ".join(tag_parts) + "]"
    max_base = 140 - len(suffix)
    if len(base) <= max_base:
        return base + suffix
    rev_hash = hashlib.sha256(f"{reviewer_agent}:{review_task_id}".encode()).hexdigest()[:10]
    suffix = f" [rev={rev_hash} " + " ".join(tag_parts) + "]"
    max_base = 140 - len(suffix)
    return base[:max_base] + suffix


def _receipt_path_refusal(repo: str, pr_number: Optional[int],
                          expected: Optional[dict], *,
                          require_strict: bool = False) -> Optional[dict]:
    """None selects the pre-receipt head-only path; a dict is receipt evidence.

    With receipt inputs the identities and destination are re-read at this
    call. Without them a strict destination refuses (head-only success is not
    receipt authority there); unknown destinations also refuse. Only proven
    outside-scope destinations keep today's behaviour.

    When ``require_strict`` is True (republish path), neither rollback env nor
    head-only destinations may bypass the strict receipt boundary.
    """
    if not require_strict and _legacy_head_only_gate():
        return None
    if expected:
        return receipt_boundary(repo, pr_number, expected)
    if require_strict:
        return {"reason": "receipt_missing"}
    destination = receipt_destination(repo, pr_number)
    if receipt_destination_head_only(destination):
        logger.info("receipt path not used for PR #%s on %s: %s",
                    pr_number, repo, destination["reason"])
        return None
    destination["reason"] = destination["reason"] or "receipt_missing"
    return destination


def _live_branch_tip(repo: str, branch: object) -> Optional[str]:
    """Read the live tip SHA of ``refs/heads/<branch>`` from GitHub.

    Returns ``None`` (fail closed) on invalid branch names, API errors,
    prefix-match list responses, mismatched ref names, or non-commit objects.
    """
    if (not isinstance(branch, str) or not branch
            or any(ch.isspace() for ch in branch)
            or any(seg in ("", "..") for seg in branch.split("/"))):
        return None
    ref_proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/git/ref/heads/{quote(branch, safe='/')}"],
        capture_output=True, text=True, timeout=20)
    if ref_proc.returncode != 0:
        return None
    ref_data = json.loads(ref_proc.stdout)
    if not isinstance(ref_data, dict):
        return None
    if ref_data.get("ref") != f"refs/heads/{branch}":
        return None
    obj = ref_data.get("object")
    if not isinstance(obj, dict) or obj.get("type") != "commit":
        return None
    sha = obj.get("sha")
    if not isinstance(sha, str) or not sha or sha != sha.strip():
        return None
    return sha


def receipt_boundary(repo: str, pr_number: Optional[int], expected: Optional[dict]) -> dict:
    """Re-read identities and destination strictness for a validated receipt.

    Compares the tested head against ``pulls/{pr_number}.head.sha`` and the
    tested base against the live tip of ``git/ref/heads/<base.ref>`` (because
    GitHub's ``pulls.base.sha`` stays stale after the base branch advances,
    #1293). Strict required checks enforce freshness across the remaining
    read/write race; --match-head-commit also pins the merge to the approved
    head. A destination that is no longer strict refuses the receipt path.
    """
    evidence = {"reason": "receipt_missing"}
    expected_head = expected.get("head_sha") if isinstance(expected, dict) else None
    expected_base = expected.get("base_sha") if isinstance(expected, dict) else None
    if (not isinstance(expected_head, str) or not expected_head.strip()
            or not isinstance(expected_base, str) or not expected_base.strip()):
        return evidence
    evidence.update(reason="receipt_boundary_unavailable",
                    tested_base_sha=expected_base,
                    tested_head_sha=expected_head)
    repo = _repo_slug(repo)
    if not repo or not pr_number:
        return evidence
    try:
        current = subprocess.run(
            ["gh", "api", f"repos/{repo}/pulls/{pr_number}"],
            capture_output=True, text=True, timeout=20)
        if current.returncode == 0:
            data = json.loads(current.stdout)
            if not isinstance(data, dict):
                return evidence
            base_info = data.get("base")
            head_info = data.get("head")
            if not isinstance(base_info, dict) or not isinstance(head_info, dict):
                return evidence
            head = head_info.get("sha")
            if not isinstance(head, str) or not head.strip():
                return evidence
            pr_base_sha = base_info.get("sha")
            base_ref = base_info.get("ref")
            evidence["current_head_sha"] = head
            if isinstance(pr_base_sha, str) and pr_base_sha.strip():
                evidence["pr_base_sha"] = pr_base_sha
            if head != expected_head:
                evidence["reason"] = "head_changed"
                return evidence
            base = _live_branch_tip(repo, base_ref)
            if base is None:
                return evidence
            evidence["current_base_sha"] = base
            evidence["reason"] = "base_changed" if base != expected_base else ""
            if not evidence["reason"]:
                evidence.update(_required_checks_evidence(repo, base_ref))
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
    require_strict: bool = False,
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
    boundary = _receipt_path_refusal(repo, pr_number, expected,
                                     require_strict=require_strict)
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


_MAX_STATUS_PAGES = 100


def _read_combined_commit_statuses(repo: str, sha: str) -> tuple[Optional[list[dict]], str]:
    """Read and validate all pages of GitHub's combined commit status endpoint.

    Returns ``(statuses, "")`` only on a complete, SHA-bound, count-consistent,
    unique-context observation across all pages; otherwise ``(None, reason)``.
    """
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        return None, "pr_head_unknown"
    expected_sha = sha.lower()
    all_statuses: list[dict] = []
    seen_contexts: set[str] = set()
    expected_total_count: Optional[int] = None
    page = 1
    while True:
        endpoint = (
            f"repos/{repo}/commits/{sha}/status"
            if page == 1
            else f"repos/{repo}/commits/{sha}/status?page={page}"
        )
        try:
            proc = subprocess.run(
                ["gh", "api", endpoint],
                capture_output=True, text=True, timeout=20)
            if proc.returncode != 0:
                return None, "review_status_read_failed"
            payload = json.loads(proc.stdout or "")
        except Exception:
            return None, "review_status_read_failed"
        if not isinstance(payload, dict):
            return None, "review_status_malformed"
        resp_sha = payload.get("sha")
        if (not isinstance(resp_sha, str)
                or not re.fullmatch(r"[0-9a-fA-F]{40}", resp_sha)
                or resp_sha.lower() != expected_sha):
            return None, "review_status_sha_mismatch"
        total_count = payload.get("total_count")
        if type(total_count) is not int or total_count < 0:
            return None, "review_status_malformed"
        if expected_total_count is None:
            expected_total_count = total_count
        elif total_count != expected_total_count:
            return None, "review_status_pagination_inconsistent"
        page_statuses = payload.get("statuses")
        if not isinstance(page_statuses, list):
            return None, "review_status_malformed"
        for entry in page_statuses:
            if not isinstance(entry, dict):
                return None, "review_status_malformed"
            ctx = entry.get("context")
            st_val = entry.get("state")
            desc = entry.get("description")
            if (not isinstance(ctx, str) or not ctx.strip()
                    or not isinstance(st_val, str)
                    or st_val not in _VALID_COMMIT_STATUS_STATES
                    or (desc is not None and not isinstance(desc, str))):
                return None, "review_status_malformed"
            if ctx in seen_contexts:
                return None, "review_status_duplicate_context"
            seen_contexts.add(ctx)
        all_statuses.extend(page_statuses)
        if len(all_statuses) > expected_total_count:
            return None, "review_status_count_mismatch"
        if len(all_statuses) == expected_total_count:
            return all_statuses, ""
        if not page_statuses or page >= _MAX_STATUS_PAGES:
            return None, "review_status_pagination_incomplete"
        page += 1


def independent_review_status_state(
    pr_number: int,
    repo: str,
    *,
    expected: Optional[dict] = None,
    refusal: Optional[dict] = None,
    require_strict: bool = False,
    expected_description: Optional[str] = None,
) -> tuple[str, str]:
    """Classify the live ``crew/independent-review`` status on the PR head.

    Returns ``(state, reason)`` where ``state`` is one of:
    - ``"confirmed"``: boundary holds and GitHub returned a complete, SHA-bound,
      unique-context combined status whose ``crew/independent-review`` entry is
      ``success`` (and matches ``expected_description`` when supplied).
    - ``"absent"``: boundary holds and GitHub returned a complete, SHA-bound,
      unique-context combined status with no matching ``success`` entry
      (absent, non-success, or an unrelated prior status description).
    - ``"refused"``: receipt boundary failed deterministically (e.g.
      ``base_changed``, ``head_changed``, downgraded destination).
    - ``"unknown"``: remote status could not be confirmed (timeout, API error,
      unreadable boundary/protection, SHA mismatch, incomplete/inconsistent
      pagination, duplicate contexts, or malformed JSON/schema).
    """
    boundary = _receipt_path_refusal(repo, pr_number, expected,
                                     require_strict=require_strict)
    if boundary is not None and boundary["reason"]:
        if refusal is not None:
            refusal.update(boundary)
        reason = boundary["reason"]
        return ("unknown" if reason in _UNCERTAIN_BOUNDARY_REASONS else "refused"), reason
    repo = _repo_slug(repo)
    if not repo or not check_gh_installed():
        return "unknown", "review_status_read_failed"
    try:
        sha = expected["head_sha"] if expected else pr_head_sha(pr_number, repo=repo)
    except Exception:
        return "unknown", "review_status_read_failed"
    if not sha:
        return "unknown", "pr_head_unknown"
    statuses, read_err = _read_combined_commit_statuses(repo, sha)
    if statuses is None:
        return "unknown", read_err or "review_status_read_failed"
    review_entry = next(
        (entry for entry in statuses if entry["context"] == RECEIPT_STATUS_CONTEXT),
        None,
    )
    if review_entry is None:
        return "absent", "review_status_absent"
    if review_entry["state"] != "success":
        return "absent", f"review_status_{review_entry['state']}"
    if expected_description is not None:
        if review_entry.get("description") != expected_description:
            return "absent", "unrelated_review_status"
    return "confirmed", ""


def independent_review_succeeded(pr_number: int, repo: str, *,
                                 expected: Optional[dict] = None,
                                 refusal: Optional[dict] = None,
                                 require_strict: bool = False,
                                 expected_description: Optional[str] = None) -> bool:
    """Read success on a fresh receipt-bound head (or legacy rollback head).

    A missing status, failed API call, or changed head is not merge authority.
    GitHub's combined-status endpoint lists the latest state for each context.
    """
    state, _ = independent_review_status_state(
        pr_number, repo, expected=expected, refusal=refusal,
        require_strict=require_strict,
        expected_description=expected_description)
    return state == "confirmed"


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
    reviewer = queue.get_attribution(latest.task_id) or {}
    author = {}
    current = latest
    seen = {latest.task_id}
    for _ in range(10):
        context = current.context if isinstance(current.context, dict) else {}
        parent_id = next((context[key] for key in
                          ("prev_task_id", "retry_of", "original_task_id")
                          if isinstance(context.get(key), str) and context[key]), None)
        if not parent_id or parent_id in seen:
            break
        seen.add(parent_id)
        parent = queue.get_task(parent_id, compact=True)
        if parent is None:
            break
        if parent.task_type == "implement":
            author = queue.get_attribution(parent_id) or {}
            break
        current = parent
    reviewer_agent, author_agent = reviewer.get("agent"), (author or {}).get("agent")
    if not reviewer_agent or not author_agent:
        return "", "", "", "author or reviewer attribution unavailable"
    if provider_family(reviewer_agent) == provider_family(author_agent):
        return "", "", "", f"reviewer agent equals implementer agent ({reviewer_agent})"
    return head, reviewer_agent, latest.task_id, "independent approval"


def publish_independent_review_status(repo: str, sha: str, review_task_id: str,
                                      reviewer_agent: str, *, pr_number: Optional[int] = None,
                                      expected: Optional[dict] = None,
                                      refusal: Optional[dict] = None,
                                      require_strict: bool = False,
                                      receipt_digest: str = "") -> bool:
    """Publish approval only while validated receipt identities are current.

    Destinations outside the receipt path (see ``receipt_destination``) keep
    the head-only publisher unless ``require_strict`` is True.
    """
    repo = _repo_slug(repo)
    if (not repo or not re.fullmatch(r"[0-9a-fA-F]{40}", sha or "") or
            not review_task_id or not reviewer_agent or not check_gh_installed()):
        return False
    boundary = _receipt_path_refusal(repo, pr_number, expected,
                                     require_strict=require_strict)
    if boundary is not None:
        if expected and expected.get("head_sha") != sha:
            boundary["reason"] = "head_changed"
        if boundary["reason"]:
            if refusal is not None:
                refusal.update(boundary)
            defer_receipt_publication(repo, pr_number, expected or {"head_sha": sha})
            return False
    description = independent_review_status_description(
        reviewer_agent, review_task_id, expected=expected,
        receipt_digest=receipt_digest)
    try:
        result = subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{repo}/statuses/{sha}",
             "-f", "state=success", "-f", "context=crew/independent-review",
             "-f", f"description={description}"],
            capture_output=True, text=True, timeout=20)
        if result.returncode != 0:
            _log_gh_failure("publish_independent_review_status", repo, None, result)
            if refusal is not None:
                refusal["reason"] = "review_status_publish_ambiguous"
                refusal["publish_ambiguous"] = True
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        if refusal is not None:
            refusal["reason"] = "review_status_publish_timeout"
            refusal["publish_ambiguous"] = True
        return False
    except Exception:
        if refusal is not None:
            refusal["reason"] = "review_status_publish_ambiguous"
            refusal["publish_ambiguous"] = True
        return False
