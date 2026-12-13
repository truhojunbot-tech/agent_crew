"""``chatgpt``: a reviewer-only backend that asks ChatGPT on GitHub (#1000).

Selected by ``role_agents.reviewer = "chatgpt"``. There is no tmux pane and no
local process: a dispatched review posts one ``[REVIEW REQUEST]`` comment and
waits, in_progress, for a strict ``[CHATGPT][CREW-REVIEW]`` reply on the same
thread. The lifecycle is the ``claude_cloud`` reviewer's (#712), not a new one:

- ``TaskQueue.dequeue`` / ``record_dispatch`` -- the same STOP/pause and CEA
  admission gates, and a dispatch channel of its own so the pane watchdog and
  the startup orphan sweep leave the row alone (claim source is not
  ``dispatcher``);
- a lease of ``timeout + poll`` seconds, so the existing orphan-lease reaper
  is the backstop if this reconciler ever stops running;
- the review result goes through the server's own ``submit_result``, so the
  verdict, the PR comment and the fix round are the same as any reviewer's;
- ``coordinator_notice_once`` for every fail-closed end.

The reply is accepted only on its header and VERDICT line (#936: a verdict read
from prose broke merges). Every ambiguity ends ``needs_human``; silence ends
``timed_out``. Nothing here ever turns into an approve by default.

#1036: a reply may carry the task id of a TERMINAL sibling review (same
lineage, same PR, same full sha) because ChatGPT answered the thread it already
knew, not the re-review's request. Such a reply, posted after that sibling's
``result_posted_at`` AND after the lineage's standing verdict (the newest
``result_posted_at`` among those siblings that carry a verdict), inside this
task's deadline and not already consumed by any task in the lineage, is adopted
as this task's verdict and logged as a ``sibling_reply_adopted`` exec event. So
is a ``[CHATGPT][DUPLICATE_REQUEST_DISPOSITION]`` addressed to this task whose
``DUPLICATE_OF task=<sibling>`` points at such a reply. Nothing else is: a
different sha, an older reply, a reply superseded by a later terminal review,
a reply some sibling already took, or a sibling on another PR stays ignored.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable, List, Optional

from agent_crew import github as _github
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import (
    TERMINAL_TASK_STATUSES, AdmissionRefused, TaskQueue,
    is_sqlite_locked_error, retry_on_sqlite_lock,
)

logger = logging.getLogger(__name__)

PROVIDER_NAME = "chatgpt"
DISPATCH_CHANNEL = "chatgpt_review"
REQUEST_PREFIX = "[REVIEW REQUEST]"
REPLY_PREFIX = "[CHATGPT][CREW-REVIEW]"
VERDICTS = ("approve", "request_changes")

_ENV_CARRIER = "AGENT_CREW_CHATGPT_REVIEW_CARRIER"
_ENV_INTAKE = "AGENT_CREW_CHATGPT_REVIEW_INTAKE"
_ENV_POLL_S = "AGENT_CREW_CHATGPT_REVIEW_POLL_S"
_ENV_TIMEOUT_S = "AGENT_CREW_CHATGPT_REVIEW_TIMEOUT_S"
_ENV_REPOST_S = "AGENT_CREW_CHATGPT_REVIEW_REPOST_S"
_ENV_DISPATCH_GRACE_S = "AGENT_CREW_CHATGPT_REVIEW_DISPATCH_GRACE_S"
DEFAULT_CARRIER = "intake"
DEFAULT_POLL_SECONDS = 300.0
DEFAULT_TIMEOUT_SECONDS = 43200.0
DEFAULT_REPOST_SECONDS = 10800.0
DEFAULT_DISPATCH_GRACE_SECONDS = 120.0

_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
_INTAKE_RE = re.compile(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9]\d*)")
_HEADER_RE = re.compile(r"\[CHATGPT\]\[CREW-REVIEW\] task=(\S+) sha=(\S+)")
#: The first line :func:`build_request_comment` writes (#1010 adoption):
#: crew, task, PR, sha and base -- every field is part of the identity.
_REQUEST_HEADER_RE = re.compile(
    r"\[REVIEW REQUEST\]\[crew:([^\]]*)\] task=(\S+) pr=#(\d+) "
    r"sha=([0-9a-fA-F]{40}) base=(\S*)")
_VERDICT_RE = re.compile(r"VERDICT: (approve|request_changes)")
#: A line is a verdict line only when the word is followed by a colon, so prose
#: such as "Verdict covers this exact SHA" is review text, not a 2nd verdict (#1016).
_VERDICT_LINE_RE = re.compile(r"(?i)^\s*verdict\s*:")
#: #1036: ChatGPT answers a request it judges a same-sha duplicate with this
#: header instead of a verdict, naming the sibling task it already answered.
DISPOSITION_PREFIX = "[CHATGPT][DUPLICATE_REQUEST_DISPOSITION]"
_DISPOSITION_HEADER_RE = re.compile(
    r"\[CHATGPT\]\[DUPLICATE_REQUEST_DISPOSITION\] task=(\S+) sha=(\S+)")
_DUPLICATE_OF_RE = re.compile(r"DUPLICATE_OF task=([A-Za-z0-9][A-Za-z0-9_.:/-]*)")
SIBLING_ADOPTED_EVENT = "sibling_reply_adopted"
#: Rev3 L2: the dispatch snapshot a reply was accepted against, recorded at the
#: result boundary (defined with the gate that consumes it).
from agent_crew.lineage_human_gate import REVIEW_REPLY_ACCEPTED_EVENT  # noqa: E402

#: Exec event frozen at dispatch, before the request is posted (#1216 rev3.1
#: D2): the exact artifact (task, sha, PR, kind, scope) the request is for.
#: Append-only; a reply is accepted only against it.
REVIEW_REQUEST_FROZEN_EVENT = "chatgpt_request_frozen"


class AcceptanceBindingError(RuntimeError):
    """The accepted reply could not be bound to its frozen request inside the
    result transaction. The result is rolled back with it; the row keeps
    waiting and the next reconcile retries."""


def _positive_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(raw)
    except ValueError:
        logger.warning("chatgpt_review: invalid %s=%r, using default %s", name, raw, default)
        return default
    return value


def poll_seconds() -> float:
    return _positive_env(_ENV_POLL_S, DEFAULT_POLL_SECONDS)


def timeout_seconds() -> float:
    return _positive_env(_ENV_TIMEOUT_S, DEFAULT_TIMEOUT_SECONDS)


def repost_seconds() -> float:
    """How long an unanswered request waits before its one re-post (#1011)."""
    return _positive_env(_ENV_REPOST_S, DEFAULT_REPOST_SECONDS)


def dispatch_grace_seconds() -> float:
    """How long a just-dispatched row may lack its request state (#1010)."""
    return _positive_env(_ENV_DISPATCH_GRACE_S, DEFAULT_DISPATCH_GRACE_SECONDS)


def request_thread(repo: str, pr_number: int) -> tuple[Optional[tuple[str, int]], str]:
    """``((repo, number), "")`` for the thread a request goes to, or
    ``(None, reason)``. An unusable carrier refuses the dispatch; it never
    falls back to another thread."""
    carrier = (os.getenv(_ENV_CARRIER) or DEFAULT_CARRIER).strip().lower()
    if carrier == "pr":
        return (repo, pr_number), ""
    if carrier != "intake":
        return None, f"{_ENV_CARRIER}={carrier!r} is not 'intake' or 'pr'"
    intake = (os.getenv(_ENV_INTAKE) or "").strip()
    match = _INTAKE_RE.fullmatch(intake)
    if match is None:
        return None, (f"{_ENV_CARRIER}=intake needs {_ENV_INTAKE}=owner/repo#N "
                      f"(got {intake!r})")
    return (match.group(1), int(match.group(2))), ""


# ---------------------------------------------------------------------------
# GitHub reads/writes. Tests hand in a fake with the same four methods.
# ---------------------------------------------------------------------------

class GhClient:
    """The ``gh api`` calls this backend makes; ``None`` = unavailable."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout
        self._login: Optional[str] = None

    def _api(self, args: List[str], stdin: Optional[str] = None) -> Optional[str]:
        try:
            proc = subprocess.run(["gh", "api", *args], input=stdin, capture_output=True,
                                  text=True, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired):
            logger.exception("chatgpt_review: gh api %s failed", args[:2])
            return None
        if proc.returncode != 0:
            logger.warning("chatgpt_review: gh api %s exit=%s %s", args[:2], proc.returncode,
                           (proc.stderr or "")[:300])
            return None
        return proc.stdout

    def pull(self, repo: str, number: int) -> Optional[dict]:
        out = self._api([f"repos/{_github._repo_slug(repo)}/pulls/{number}"])
        try:
            return json.loads(out) if out else None
        except ValueError:
            return None

    def pull_files(self, repo: str, number: int) -> Optional[list[str]]:
        out = self._api(["--paginate", f"repos/{_github._repo_slug(repo)}/pulls/{number}/files",
                         "--jq", ".[].filename"])
        return None if out is None else [line for line in out.splitlines() if line.strip()]

    def comments(self, repo: str, number: int) -> Optional[list[dict]]:
        out = self._api(["--paginate", f"repos/{_github._repo_slug(repo)}/issues/{number}/comments",
                         "--jq", ".[] | {id: .id, body: .body, html_url: .html_url, "
                         "created_at: .created_at, user: .user.login}"])
        if out is None:
            return None
        try:
            return [json.loads(line) for line in out.splitlines() if line.strip()]
        except ValueError:
            return None

    def viewer_login(self) -> Optional[str]:
        """The login this crew posts its requests as (#1010 request producer)."""
        if self._login is None:
            out = (self._api(["user", "--jq", ".login"]) or "").strip()
            self._login = out or None
        return self._login

    def post_comment(self, repo: str, number: int, body: str) -> Optional[dict]:
        out = self._api(["-X", "POST", f"repos/{_github._repo_slug(repo)}/issues/{number}/comments",
                         "--input", "-"], stdin=json.dumps({"body": body}))
        try:
            record = json.loads(out) if out else None
        except ValueError:
            return None
        return record if isinstance(record, dict) and record.get("id") else None


# ---------------------------------------------------------------------------
# Request and reply formats.
# ---------------------------------------------------------------------------

def reply_header(task_id: str, sha: str) -> str:
    return f"{REPLY_PREFIX} task={task_id} sha={sha}"


def build_request_comment(*, project: str, task_id: str, pr_number: int, pr_url: str,
                          head_sha: str, base_sha: str, issue_link: str, acceptance: str,
                          files: list[str], suite_counts: list[str], root_task_id: str = "",
                          correction: Optional[list[str]] = None,
                          coordinator_scope: Optional[tuple[str, str]] = None) -> str:
    """``correction`` is the body of "This correction" (#1008 / alfred#405
    RCA4): a fix-round successor is reviewed on its own delta, so the root's
    acceptance and the PR body's suite counts alone are stale evidence.
    ``coordinator_scope`` is ``(task_id, description)`` of a review a
    coordinator enqueued with its own scope."""
    lines = [
        f"{REQUEST_PREFIX}[crew:{project}] task={task_id} pr=#{pr_number} "
        f"sha={head_sha} base={base_sha}",
        "",
        f"PR: {pr_url}",
        f"Issue: {issue_link or '(none recorded)'}",
        "",
    ]
    if coordinator_scope is not None:
        lines += [f"## Coordinator scope for this review (task {coordinator_scope[0]})",
                  coordinator_scope[1].strip() or "(empty)", ""]
    if correction:
        lines += ["## This correction", *correction, ""]
    lines += [
        f"## Root acceptance (lineage root {root_task_id or 'unknown'})",
        acceptance.strip() or "(none recorded)",
        "",
        f"## Changed files ({len(files)})",
        *([f"- {name}" for name in files] or ["(none reported)"]),
        "",
        ("## Full-suite counts from the PR body (may predate this head)" if correction
         else "## Full-suite counts (from the PR body)"),
        *(suite_counts or ["(not found in the PR body)"]),
        "",
        "## Required reply format",
        "Reply on this thread. The first line must be exactly:",
        "```",
        reply_header(task_id, head_sha),
        "```",
        "and exactly one line must be `VERDICT: approve` or `VERDICT: request_changes`.",
        "Findings follow as free text. Review this sha only; a reply naming any other "
        "sha, or with no/several VERDICT lines, is not accepted and goes to a human.",
    ]
    return "\n".join(lines)


_SUITE_RE = re.compile(r"\b\d+\s+(passed|failed)\b", re.IGNORECASE)


def suite_count_lines(pr_body: str) -> list[str]:
    return [line.strip() for line in (pr_body or "").splitlines() if _SUITE_RE.search(line)][:10]


@dataclass(frozen=True)
class ReplyParse:
    #: "foreign" (not a reply to this task) | "accepted" | "rejected"
    kind: str
    verdict: Optional[str] = None
    text: str = ""
    reason: str = ""


def parse_reply(body: str, *, task_id: str, sha: str) -> ReplyParse:
    """Read one comment as a reply to ``task_id`` at ``sha``.

    ⛔There is deliberately no GitHub login check. ChatGPT posts under the same
      login as the bots (``truhojunbot-tech``, estate#1), so the author proves
      nothing. What a bot cannot produce by accident is this header: it must
      name this task and quote the 40-hex sha the request named, and it must
      come after the request on the request's own thread (the caller checks
      that). That is the whole authentication, and it is a limit, not a proof.
    """
    lines = (body or "").strip().splitlines()
    first = lines[0].strip() if lines else ""
    if not first.startswith(REPLY_PREFIX):
        return ReplyParse("foreign")
    header = _HEADER_RE.fullmatch(first)
    if header is None:
        if f"task={task_id}" in first.split():
            return ReplyParse("rejected", reason=f"garbled reply header: {first[:120]!r}")
        return ReplyParse("foreign")
    if header.group(1) != task_id:
        return ReplyParse("foreign")
    if header.group(2) != sha:
        return ReplyParse("rejected", reason=f"sha mismatch: reply names {header.group(2)[:40]}, "
                                             f"request named {sha}")
    rest = lines[1:]
    verdict_lines = [i for i, line in enumerate(rest) if _VERDICT_LINE_RE.match(line)]
    if len(verdict_lines) != 1:
        return ReplyParse("rejected", reason=("missing VERDICT line" if not verdict_lines
                                              else f"{len(verdict_lines)} VERDICT lines"))
    verdict = _VERDICT_RE.fullmatch(rest[verdict_lines[0]].strip())
    if verdict is None:
        return ReplyParse("rejected",
                          reason=f"garbled VERDICT line: {rest[verdict_lines[0]].strip()[:80]!r}")
    text = "\n".join(line for i, line in enumerate(rest) if i != verdict_lines[0]).strip()
    return ReplyParse("accepted", verdict=verdict.group(1), text=text)


def review_result(parsed: ReplyParse, *, task_id: str, sha: str, pr_number: int) -> TaskResult:
    """Map an accepted reply onto the review contract every reviewer uses:
    ``approve`` carries no findings (its text is kept in the summary), and
    ``request_changes`` carries the reply text as its finding."""
    summary = f"ChatGPT review of PR #{pr_number} at {sha}: {parsed.verdict}"
    if parsed.verdict == "approve":
        if parsed.text:
            summary += "\n\n" + parsed.text
        findings: list = []
    else:
        findings = [parsed.text]
    return TaskResult(task_id=task_id, status="completed", verdict=parsed.verdict,  # type: ignore[arg-type]
                      summary=summary[:4000], findings=findings, pr_number=pr_number)


# ---------------------------------------------------------------------------
# Lifecycle.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChatGPTOutcome:
    task_id: str = ""
    #: dispatch: "dispatched" | "no_task" | "carrier_refused" | "self_review"
    #:   | "admission_refused" | "github_unavailable" | "needs_human"
    #:   | "request_adopted" | "request_intent_locked" | "request_state_unrecorded"
    #:   | "request_unconfirmed" (#1010)
    #: reconcile: "review_completed" | "still_waiting" | "needs_human" | "timed_out"
    action: str = ""
    detail: str = ""


def _notice(queue: TaskQueue, task_id: str, kind: str, detail: str) -> None:
    from agent_crew.server import coordinator_notice_once
    coordinator_notice_once(queue, task_id, kind, detail)


def _end(queue: TaskQueue, task: TaskRequest, status: str, kind: str,
         detail: str) -> ChatGPTOutcome:
    """End a chatgpt review without a verdict: ``needs_human`` or ``timed_out``.

    Through ``TaskQueue.submit_result``, not the server route: a failed review
    there may fall back to another reviewer, and this backend's whole point is
    that ChatGPT is the only reviewer."""
    logger.warning("chatgpt_review: %s ends %s — %s", task.task_id, status, detail)
    retry_on_sqlite_lock(
        queue.patch_context, task.task_id, {"chatgpt_ended_at": time.time(),
                                            "chatgpt_end_reason": detail[:500]})
    retry_on_sqlite_lock(
        queue.submit_result, task.task_id, TaskResult(
            task_id=task.task_id, status=status, summary=f"chatgpt review: {detail}"[:4000],
            error_info={"reason": kind}))  # type: ignore[arg-type]
    if retry_on_sqlite_lock(queue.get_attribution, task.task_id) is not None:
        retry_on_sqlite_lock(queue.update_attribution_status, task.task_id, status)
        retry_on_sqlite_lock(queue.update_attribution_outcome, task.task_id, status)
    _notice(queue, task.task_id, kind, detail)
    return ChatGPTOutcome(task.task_id, status, detail)


def _pinned(task: TaskRequest) -> tuple[Optional[int], str]:
    context = task.context if isinstance(task.context, dict) else {}
    pr = context.get("pr_number") or task.pr_number
    sha = context.get("reviewed_sha")
    if (not isinstance(pr, int) or isinstance(pr, bool) or pr <= 0
            or not isinstance(sha, str) or not _SHA_RE.fullmatch(sha)):
        return None, ""
    return pr, sha


def _claimable(queue: TaskQueue, now: float) -> list[TaskRequest]:
    def claimable(task: TaskRequest) -> bool:
        context = task.context if isinstance(task.context, dict) else {}
        if task.task_type != "review" or context.get("agent_override") not in (None, PROVIDER_NAME):
            return False
        try:
            return float(context.get("push_not_before") or 0) <= now
        except (TypeError, ValueError):
            return False
    return [task for task in queue.list_tasks(status="pending") if claimable(task)]


_TEXT_CAP = 6000


@dataclass(frozen=True)
class _Lineage:
    #: the oldest implement ancestor: its description is the spec
    root: Optional[TaskRequest] = None
    #: the newest implement ancestor: the change under review
    nearest: Optional[TaskRequest] = None
    #: reviewed_sha of the newest review older than ``nearest``
    prev_reviewed_sha: str = ""


def _lineage(queue: TaskQueue, task: TaskRequest) -> _Lineage:
    """Walk prev_task_id back from ``task``, nearest first. The root's
    description is the spec; a fix round's own description is not."""
    context = task.context if isinstance(task.context, dict) else {}
    root = nearest = None
    prev_reviewed_sha = ""
    seen: set[str] = set()
    current = context.get("prev_task_id")
    while isinstance(current, str) and current and current not in seen:
        seen.add(current)
        parent = queue.get_task(current)
        if parent is None:
            break
        parent_context = parent.context if isinstance(parent.context, dict) else {}
        if parent.task_type == "implement":
            root = parent
            nearest = nearest or parent
        elif (parent.task_type == "review" and nearest is not None and not prev_reviewed_sha
              and isinstance(parent_context.get("reviewed_sha"), str)):
            prev_reviewed_sha = parent_context["reviewed_sha"]
        current = parent_context.get("prev_task_id")
    return _Lineage(root, nearest, prev_reviewed_sha)


def _correction_lines(queue: TaskQueue, lineage: _Lineage, head_sha: str) -> list[str]:
    """What a fix-round successor changed, from rows the queue already holds.

    ⛔The result is evidence for ``head_sha`` only when it reports that exact
      commit as completed. Anything else is shown as historical/UNBOUND, never
      as current (review of PR #1208: RCA4's stale evidence, one section down).
      The dispatch record says who was *sent* the task; nothing stored proves
      which attempt produced the result, so that stays UNKNOWN rather than
      being inferred from requested identities in the context (#1179)."""
    fix = lineage.nearest
    if fix is None or lineage.root is None or fix.task_id == lineage.root.task_id:
        return []
    attempt, dispatch_agent = queue.get_dispatch_attempt(fix.task_id)
    result = queue.get_result(fix.task_id)
    summary = (result.summary or "").strip() if result is not None else ""
    commit = (result.commit or "") if result is not None else ""
    status = (result.status or "") if result is not None else ""
    if result is None:
        binding = "UNKNOWN: no result recorded for this task"
    elif not commit:
        binding = (f"UNBOUND: the result reports no commit; it is not evidence for "
                   f"{head_sha}")
    elif commit.lower() != head_sha.lower():
        binding = (f"UNBOUND: the result reports {commit}, not the current head "
                   f"{head_sha}; it is historical evidence only")
    elif status != "completed":
        binding = f"UNBOUND: the result for this head has status {status}"
    else:
        binding = "bound: the completed result reports the current head"
    return [
        f"- task: {fix.task_id}",
        f"- recorded dispatch: attempt {attempt if attempt is not None else 'UNKNOWN'}, "
        f"agent {dispatch_agent or 'UNKNOWN'}",
        "- result-producing attempt/agent: UNKNOWN (not recorded with the result)",
        f"- result: status {status or 'UNKNOWN'}, commit {commit or '(none reported)'}",
        f"- evidence binding: {binding}",
        f"- previous reviewed sha: {lineage.prev_reviewed_sha or '(not recorded)'}",
        f"- current head: {head_sha}",
        "- changed files: the list below is the whole PR; the delta since the previous "
        "reviewed sha is not computed here.",
        "",
        ("### Correction result summary (verbatim; bound to the current head)"
         if binding.startswith("bound") else
         "### Correction result summary (verbatim; historical/UNBOUND, not evidence for "
         "the current head)"),
        summary[:_TEXT_CAP] or "(no result summary recorded)",
    ]


# Descriptions the cascade writes for review rows it creates itself
# (pipeline.py: compact review, #304 stale-head re-dispatch). Anything else was
# written by whoever enqueued the review, and is that review's own scope (#1008).
_AUTO_REVIEW_DESC_RE = re.compile(
    r"Review (?:PR #\d+|branch .+) for task \S+\."
    r"|Review PR #\d+ at [0-9a-fA-F]+ \(re-dispatched: \S+ reviewed an older head\)")


def _coordinator_scope(task: TaskRequest) -> Optional[tuple[str, str]]:
    context = task.context if isinstance(task.context, dict) else {}
    description = (task.description or "").strip()
    if (context.get("allow_duplicate_review") is True
            or (description and not _AUTO_REVIEW_DESC_RE.fullmatch(description))):
        return task.task_id, description[:_TEXT_CAP]
    return None


def _issue_link(task: TaskRequest, repo: str) -> str:
    context = task.context if isinstance(task.context, dict) else {}
    if context.get("issue_url"):
        return str(context["issue_url"])
    number = context.get("issue_number") or context.get("issue")
    if isinstance(number, int) and not isinstance(number, bool) and number > 0:
        return f"https://github.com/{_github._repo_slug(repo)}/issues/{number}"
    return ""


def _request_body(queue: TaskQueue, task: TaskRequest, task_repo: str, pr_number: int,
                  sha: str, pull: dict, files: list[str]) -> str:
    """The request comment for ``task``; dispatch and the #1011 re-post share it."""
    pr_url = (pull.get("html_url")
              or f"https://github.com/{_github._repo_slug(task_repo)}/pull/{pr_number}")
    lineage = _lineage(queue, task)
    return build_request_comment(
        project=task.project or "", task_id=task.task_id, pr_number=pr_number, pr_url=pr_url,
        head_sha=sha, base_sha=((pull.get("base") or {}).get("sha") or ""),
        issue_link=_issue_link(task, task_repo),
        acceptance=(lineage.root.description if lineage.root is not None else "")[:_TEXT_CAP],
        root_task_id=lineage.root.task_id if lineage.root is not None else "",
        correction=_correction_lines(queue, lineage, sha),
        coordinator_scope=_coordinator_scope(task),
        files=files, suite_counts=suite_count_lines(pull.get("body") or ""))


def dispatch_chatgpt_review(
    queue: TaskQueue, *, role_to_agent: Optional[dict[str, str]] = None,
    review_guard_fn: Optional[Callable[[TaskRequest, str], bool]] = None,
    repo: Optional[str] = None, state_path: Optional[str] = None,
    gh: Optional[GhClient] = None, now: Optional[float] = None,
) -> ChatGPTOutcome:
    """Hand at most one pending review to ChatGPT by posting its request."""
    from agent_crew.claude_cloud import _resolve_task_repo
    gh = gh or GhClient()
    now = time.time() if now is None else now
    role_to_agent = role_to_agent if role_to_agent is not None else {"reviewer": PROVIDER_NAME}
    pending = _claimable(queue, now)
    if not pending:
        return ChatGPTOutcome(action="no_task")
    # The carrier is checked before the claim: a refused dispatch leaves the
    # review pending (it runs once the env is fixed) and says so once per task.
    probe = pending[0]
    probe_pr, _ = _pinned(probe)
    thread, refusal = request_thread(_resolve_task_repo(probe, repo, state_path),
                                     probe_pr or 0)
    if thread is None:
        for task in pending:
            _notice(queue, task.task_id, "chatgpt_review_carrier_refused", refusal)
        return ChatGPTOutcome(action="carrier_refused", detail=refusal)

    task = queue.dequeue(agent=PROVIDER_NAME, role="reviewer", claimed_via="chatgpt_push",
                         skip_deferred=True, role_to_agent=role_to_agent)
    if task is None:
        return ChatGPTOutcome(action="no_task")
    if review_guard_fn is not None and review_guard_fn(task, PROVIDER_NAME):
        return ChatGPTOutcome(task.task_id, "self_review")
    pr_number, sha = _pinned(task)
    if pr_number is None:
        return _end(queue, task, "needs_human", "chatgpt_review_missing_pinned_pr_or_sha",
                    "review has no pinned PR number or 40-hex reviewed_sha")
    task_repo = _resolve_task_repo(task, repo, state_path)
    if not task_repo:
        return _end(queue, task, "needs_human", "chatgpt_review_repo_unresolved",
                    "review repo could not be resolved")
    thread, refusal = request_thread(task_repo, pr_number)
    if thread is None:  # only if the env changed between the probe and the claim
        return _end(queue, task, "needs_human", "chatgpt_review_carrier_refused", refusal)

    pull = gh.pull(task_repo, pr_number)
    files = gh.pull_files(task_repo, pr_number) if pull else None
    base_sha = ((pull or {}).get("base") or {}).get("sha") or ""
    if pull is None or files is None or not _SHA_RE.fullmatch(str(base_sha)):
        # Nothing was posted yet; GitHub being unreadable is not a verdict.
        queue.patch_context(task.task_id, {"push_not_before": now + 60})
        queue.requeue(task.task_id)
        return ChatGPTOutcome(task.task_id, "github_unavailable", "PR read failed; retry in 60s")
    body = _request_body(queue, task, task_repo, pr_number, sha, pull, files)

    thread_repo, thread_number = thread
    try:
        retry_on_sqlite_lock(
            queue.record_dispatch,
            task.task_id, channel=DISPATCH_CHANNEL, agent=PROVIDER_NAME,
            target=f"{_github._repo_slug(thread_repo)}#{thread_number}",
            lease_owner=f"chatgpt:{task.task_id}",
            # The orphan-lease reaper ends the row timed_out if this
            # reconciler never runs again; it never approves.
            lease_seconds=timeout_seconds() + poll_seconds(), ts=now,
            raise_on_locked=True, raise_on_error=True)
    except AdmissionRefused as exc:
        logger.warning("chatgpt_review: dispatch refused for %s — %s", task.task_id, exc)
        return ChatGPTOutcome(task.task_id, "admission_refused", str(exc))
    except Exception as exc:
        logger.exception("chatgpt_review: dispatch record failed for %s", task.task_id)
        if is_sqlite_locked_error(exc):
            retry_on_sqlite_lock(queue.requeue, task.task_id, reason="record_dispatch_locked")
            return ChatGPTOutcome(task.task_id, "record_dispatch_locked", str(exc)[:200])
        return _end(queue, task, "failed", "dispatch_record_failed", str(exc)[:200])
    try:
        retry_on_sqlite_lock(
            queue.record_attribution,
            task_id=task.task_id, project=task.project or "", agent=PROVIDER_NAME,
            role="reviewer", task_type="review", worktree_path="", git_branch=task.branch or "",
            status="in_progress", previous_task_id=str((task.context or {}).get("prev_task_id") or ""),
            started_at=now)
    except Exception as exc:
        logger.exception("chatgpt_review: attribution record failed for %s", task.task_id)
        if is_sqlite_locked_error(exc):
            retry_on_sqlite_lock(queue.requeue, task.task_id, reason="attribution_unrecorded")
            return ChatGPTOutcome(task.task_id, "attribution_unrecorded", str(exc)[:200])
        return _end(queue, task, "failed", "attribution_unrecorded", str(exc)[:200])
    # #1010: a request for this task and sha may already be on the thread (a
    # recover, or a requeue after a post whose state write was lost). Adopt it;
    # a second request on the same sha is what the incident posted.
    producer = gh.viewer_login()
    existing_thread = gh.comments(thread_repo, thread_number) if producer else None
    if existing_thread is None:
        # Cannot tell whether a request is already there: post nothing.
        retry_on_sqlite_lock(queue.patch_context, task.task_id, {"push_not_before": now + 60})
        retry_on_sqlite_lock(queue.requeue, task.task_id, reason="request_thread_unreadable")
        return ChatGPTOutcome(task.task_id, "github_unavailable",
                              ("request thread read failed" if producer
                               else "request producer login unreadable") + "; retry in 60s")
    identity = RequestIdentity(project=task.project or "", task_id=task.task_id,
                               pr_number=pr_number, sha=sha, base_sha=base_sha,
                               producer=str(producer))
    existing, unknown = _find_request(existing_thread, identity)
    if unknown:
        # Ours by every field but one: neither adopted nor posted over.
        return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown",
                    unknown)
    if existing is not None:
        requested_at = _created_epoch(existing) or now
        retry_on_sqlite_lock(queue.patch_context, task.task_id, {
            **_request_state(thread_repo, thread_number, existing, requested_at, base_sha,
                             task, task_repo, producer=identity.producer),
            "chatgpt_request_adopted_at": now})
        retry_on_sqlite_lock(queue.set_push_at, task.task_id, ts=now,
                             pane_id=f"chatgpt:{existing['id']}")
        url = existing.get("html_url") or f"comment {existing['id']}"
        logger.info("chatgpt_review: %s adopted its existing request %s", task.task_id, url)
        return ChatGPTOutcome(task.task_id, "request_adopted", url)
    # #1010: an intent marker for this sha means an earlier post may have been
    # accepted with its response lost and not be visible yet. The marker is
    # kept and only the reconcile path bound to its identity decides: found,
    # it is adopted; otherwise the row waits through the grace and ends typed.
    # A second post on the same sha is never sent.
    context = task.context if isinstance(task.context, dict) else {}
    if context.get("chatgpt_request_pending_sha") == sha:
        adopted, hold, unknown = _adopt_pending_request(queue, task, context, pr_number, sha,
                                                        gh, now)
        if unknown:
            return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown",
                        unknown)
        if adopted is not None:
            retry_on_sqlite_lock(queue.set_push_at, task.task_id, ts=now,
                                 pane_id=f"chatgpt:{adopted['chatgpt_request_comment_id']}")
            url = (adopted.get("chatgpt_request_url")
                   or f"comment {adopted['chatgpt_request_comment_id']}")
            logger.info("chatgpt_review: %s adopted its pending request %s", task.task_id, url)
            return ChatGPTOutcome(task.task_id, "request_adopted", url)
        detail = (f"request intent pending since {context.get('chatgpt_request_pending_at')} "
                  f"on this sha; {hold or 'request not on the thread yet'}; not re-posted")
        logger.warning("chatgpt_review: %s request unconfirmed — %s", task.task_id, detail)
        return ChatGPTOutcome(task.task_id, "request_unconfirmed", detail)
    # #1010: the intent is committed before the post, so a request whose state
    # write is lost afterwards can still be found by the reconciler. No intent
    # recorded, nothing posted.
    # Rev3.1 D2: the exact artifact is frozen in the same durable write as the
    # intent marker, as an append-only event, before any reply can exist. A
    # retry or re-post for this sha may only confirm it, never change it.
    try:
        retry_on_sqlite_lock(
            queue.freeze_review_request, task.task_id, event=REVIEW_REQUEST_FROZEN_EVENT,
            sha=sha, artifact=_artifact_snapshot(task, sha), at=now, extra={
                "chatgpt_request_pending_at": now,
                "chatgpt_request_pending_sha": sha,
                "chatgpt_request_pending_thread": {"repo": _github._repo_slug(thread_repo),
                                                   "number": thread_number},
                "chatgpt_request_pending_base": base_sha,
                "chatgpt_request_pending_producer": identity.producer,
            })
    except Exception as exc:
        logger.exception("chatgpt_review: request intent unrecorded for %s", task.task_id)
        if is_sqlite_locked_error(exc):
            retry_on_sqlite_lock(queue.requeue, task.task_id, reason="request_intent_locked")
            return ChatGPTOutcome(task.task_id, "request_intent_locked", str(exc)[:200])
        return _end(queue, task, "failed", "chatgpt_review_request_intent_failed",
                    str(exc)[:200])
    posted = gh.post_comment(thread_repo, thread_number, body)
    if posted is None:
        # #1010: GitHub may have accepted the post and lost only the response.
        # Read it back by its exact identity; a blind re-post could leave two
        # requests. Not found yet, the row keeps its intent marker and the
        # reconciler looks again past the dispatch grace before it declares
        # the request absent.
        readback = gh.comments(thread_repo, thread_number)
        found, unknown = ((None, "thread read unavailable") if readback is None
                          else _find_request(readback, identity, not_before=now))
        if found is None:
            detail = (f"post response lost on {thread_repo}#{thread_number}; "
                      f"{unknown or 'request not on the thread yet'}")
            logger.warning("chatgpt_review: %s request unconfirmed — %s", task.task_id, detail)
            return ChatGPTOutcome(task.task_id, "request_unconfirmed", detail)
        logger.info("chatgpt_review: %s post response lost; read back comment=%s",
                    task.task_id, found["id"])
        posted = found
    # #1010: the row was visible to the reconciler while the post was in
    # flight. If something ended it meanwhile, patching would write request
    # state onto an ended row; the posted request is reported, not adopted.
    current = queue.get_task(task.task_id)
    if current is None or current.status != "in_progress":
        url = posted.get("html_url") or f"comment {posted['id']}"
        logger.warning("chatgpt_review: %s ended (%s) while its request was posted; "
                       "orphaned comment=%s %s", task.task_id,
                       current.status if current else "missing", posted["id"], url)
        _notice(queue, task.task_id, "chatgpt_review_request_orphaned", url)
        return ChatGPTOutcome(task.task_id, "request_orphaned", url)
    try:
        retry_on_sqlite_lock(queue.patch_context, task.task_id, _request_state(
            thread_repo, thread_number, posted, now, base_sha, task, task_repo,
            producer=identity.producer))
    except Exception as exc:
        # The request is posted; ending or requeueing would lose or repeat it.
        # The reconciler finds it through the intent marker (#1010).
        logger.exception("chatgpt_review: %s request state unrecorded after post comment=%s",
                         task.task_id, posted["id"])
        return ChatGPTOutcome(task.task_id, "request_state_unrecorded", str(exc)[:200])
    try:
        retry_on_sqlite_lock(queue.set_push_at, task.task_id, ts=now,
                             pane_id=f"chatgpt:{posted['id']}")
    except Exception:
        logger.exception("chatgpt_review: set_push_at failed for %s", task.task_id)
    logger.info("chatgpt_review: requested %s on %s#%s comment=%s", task.task_id,
                thread_repo, thread_number, posted["id"])
    return ChatGPTOutcome(task.task_id, "dispatched", posted.get("html_url") or "")


#: GitHub's ``created_at`` has whole-second precision and its clock is not
#: ours, so "posted at or after the intent marker" allows this much slack.
_MARKER_SKEW_S = 5.0


@dataclass(frozen=True)
class RequestIdentity:
    """Everything a ``[REVIEW REQUEST]`` comment must match to be this task's
    request (#1010): the crew, task, PR, sha and base its header names, and
    the login that posted it."""
    project: str
    task_id: str
    pr_number: int
    sha: str
    base_sha: str
    producer: str


def _author(row: dict) -> Optional[str]:
    user = row.get("user")
    if isinstance(user, dict):
        user = user.get("login")
    return user if isinstance(user, str) and user else None


def _find_request(comments: list, identity: RequestIdentity,
                  not_before: Optional[float] = None) -> tuple[Optional[dict], str]:
    """This task's request on ``comments`` (#1010): ``(row, "")`` adoptable,
    ``(None, "")`` absent, ``(None, reason)`` UNKNOWN.

    Only the request header counts: a comment quoting the task id in prose is
    never a request. A header naming another crew, PR, task or sha is another
    request, and so is one posted by another login (a copied header); none of
    them stands in for this one. A header that is ours in every field but the
    base, or whose author cannot be read, is UNKNOWN: it is neither adopted nor
    posted over. The earliest match is taken so replies to it and to any later
    duplicate both count.

    ⛔The producer is the crew's own login, which ChatGPT shares (estate#1). A
      header copied by ChatGPT itself with every field intact is
      indistinguishable from ours; this is a limit, as in :func:`parse_reply`.
    """
    found: Optional[dict] = None
    for row in comments:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            continue
        header = _REQUEST_HEADER_RE.fullmatch(_first_line(row))
        if header is None:
            continue
        crew, task_id, pr, sha, base = header.groups()
        if (crew != identity.project or task_id != identity.task_id
                or int(pr) != identity.pr_number or sha.lower() != identity.sha.lower()):
            continue
        if not_before is not None:
            created = _created_epoch(row)
            if created is None or created < not_before - _MARKER_SKEW_S:
                continue
        link = row.get("html_url") or f"comment {row['id']}"
        author = _author(row)
        if author is None:
            return None, f"request {link} has no readable author"
        if author != identity.producer:
            continue
        if base.lower() != identity.base_sha.lower():
            return None, f"request {link} names base {base}, expected {identity.base_sha}"
        if found is None or row["id"] < found["id"]:
            found = row
    return found, ""


def _request_state(thread_repo: str, thread_number: int, row: dict, requested_at: float,
                   base_sha: str, task: TaskRequest, task_repo: str, *, producer: str) -> dict:
    return {
        "chatgpt_request_producer": producer,
        "chatgpt_thread": {"repo": _github._repo_slug(thread_repo), "number": thread_number},
        "chatgpt_request_comment_id": int(row["id"]),
        "chatgpt_request_url": row.get("html_url") or "",
        "chatgpt_requested_at": requested_at,
        "chatgpt_base_sha": base_sha,
        **({} if (task.context or {}).get("repo") or not task_repo else {"repo": task_repo}),
    }


def _created_epoch(row: dict) -> Optional[float]:
    """GitHub's ``created_at`` (``2026-11-07T11:44:30Z``) as epoch seconds."""
    raw = row.get("created_at")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def reconcile_chatgpt_review(
    queue: TaskQueue, task: TaskRequest, *, submit_review_result_fn=None,
    gh: Optional[GhClient] = None, now: Optional[float] = None,
) -> ChatGPTOutcome:
    """Read the request thread at most every ``poll_seconds`` and act on the
    first reply that names this task."""
    gh = gh or GhClient()
    now = time.time() if now is None else now
    context = task.context if isinstance(task.context, dict) else {}
    thread = context.get("chatgpt_thread") or {}
    request_id = context.get("chatgpt_request_comment_id")
    pr_number, sha = _pinned(task)
    if (pr_number is not None and (not isinstance(thread, dict) or not thread.get("repo")
                                   or not thread.get("number") or not isinstance(request_id, int))
            and now - queue.get_dispatched_at(task.task_id) < dispatch_grace_seconds()):
        # #1010: record_dispatch runs before the request is posted, so a
        # fresh row has no thread/comment yet. The dispatcher records them
        # once the post returns; only a row past the grace is really missing.
        return ChatGPTOutcome(task.task_id, "still_waiting", "dispatch in progress")
    if (pr_number is not None and not isinstance(request_id, int)
            and context.get("chatgpt_request_pending_sha") == sha):
        # #1010: the request was about to be posted but its state never
        # landed. Look for it by its header; found, it is this row's request.
        adopted, hold, unknown = _adopt_pending_request(queue, task, context, pr_number, sha,
                                                        gh, now)
        if unknown:
            return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown",
                        unknown)
        if adopted is None and hold:
            return ChatGPTOutcome(task.task_id, "still_waiting", hold)
        if adopted is not None:
            context = {**context, **adopted}
            thread, request_id = context["chatgpt_thread"], context["chatgpt_request_comment_id"]
    if (not isinstance(thread, dict) or not thread.get("repo") or not thread.get("number")
            or not isinstance(request_id, int) or pr_number is None):
        return _end(queue, task, "needs_human", "chatgpt_review_state_missing",
                    "dispatched review has no recorded request thread/comment")
    try:
        requested_at = float(context.get("chatgpt_requested_at") or queue.get_dispatched_at(task.task_id))
    except (TypeError, ValueError):
        requested_at = now
    timed_out = now - requested_at > timeout_seconds()
    last_poll = context.get("chatgpt_last_poll_at")
    if (not timed_out and isinstance(last_poll, (int, float))
            and now - last_poll < poll_seconds()):
        return ChatGPTOutcome(task.task_id, "still_waiting", "poll interval not reached")
    queue.patch_context(task.task_id, {"chatgpt_last_poll_at": now})

    comments = gh.comments(thread["repo"], int(thread["number"]))
    hold = ""
    if comments is None:
        hold = "thread read unavailable"
    else:
        # GitHub comment ids increase monotonically: only comments after the
        # request, on the request's own thread, can answer it.
        # The deadline is judged by when GitHub says a reply was posted, not
        # by when this poll ran: a reply posted in time but read after an
        # outage still counts, and one posted after the deadline never does.
        # A comment whose post time cannot be read is not accepted.
        deadline = requested_at + timeout_seconds()
        later = [row for row in comments if isinstance(row, dict)
                 and isinstance(row.get("id"), int) and row["id"] > request_id
                 and (created := _created_epoch(row)) is not None and created <= deadline]
        for row in later:
            parsed = parse_reply(str(row.get("body") or ""), task_id=task.task_id, sha=sha)
            if parsed.kind == "foreign":
                continue
            link = row.get("html_url") or f"comment {row['id']}"
            if parsed.kind == "rejected":
                return _end(queue, task, "needs_human", "chatgpt_review_reply_rejected",
                            f"{parsed.reason} ({link})")
            if parsed.verdict == "request_changes" and len(parsed.text) < 10:
                return _end(queue, task, "needs_human", "chatgpt_review_reply_rejected",
                            f"request_changes without findings ({link})")
            outcome, hold = _complete_with_reply(
                queue, task, row, parsed, sha=sha, pr_number=pr_number,
                submit_review_result_fn=submit_review_result_fn, now=now)
            if outcome is not None:
                return outcome
            break
        if not hold:
            # #1036: nothing names this task. A reply may name a terminal
            # sibling instead (ChatGPT answered the thread it already knew);
            # the carrier used to ignore it and let this row time out while
            # the verdict sat on the thread. Older than the sibling's own
            # result, another sha or another PR is still not this verdict.
            adopted = _adoptable_sibling_reply(queue, task, comments, request_id=request_id,
                                               pr_number=pr_number, sha=sha, deadline=deadline)
            if adopted is not None:
                outcome, hold = _complete_with_reply(
                    queue, task, adopted.row, adopted.parsed, sha=sha, pr_number=pr_number,
                    submit_review_result_fn=submit_review_result_fn, now=now, adopted=adopted)
                if outcome is not None:
                    return outcome
    if (not timed_out and comments is not None and not hold
            and now - requested_at >= repost_seconds()
            and "chatgpt_reposted_at" not in context):
        _repost_request(queue, task, context, thread, pr_number, sha, gh, now)
    if timed_out:
        return _end(queue, task, "timed_out", "chatgpt_review_timed_out",
                    f"no accepted reply within {int(timeout_seconds())}s"
                    + (f" ({hold})" if hold else ""))
    return ChatGPTOutcome(task.task_id, "still_waiting", hold)


def _adopt_pending_request(
    queue: TaskQueue, task: TaskRequest, context: dict, pr_number: int, sha: str,
    gh: GhClient, now: float,
) -> tuple[Optional[dict], str, str]:
    """``(state, "", "")`` once the request named by the intent marker is
    found and recorded; ``(None, hold, "")`` when the thread cannot be read;
    ``(None, "", unknown)`` when the marker or a candidate cannot be bound to
    this task (UNKNOWN, never adopted); ``(None, "", "")`` when there is no
    such request (the caller ends the row as before)."""
    from agent_crew.claude_cloud import _resolve_task_repo
    pending_thread = context.get("chatgpt_request_pending_thread") or {}
    try:
        pending_at = float(context.get("chatgpt_request_pending_at"))
    except (TypeError, ValueError):
        return None, "", ""
    if (not isinstance(pending_thread, dict) or not pending_thread.get("repo")
            or not isinstance(pending_thread.get("number"), int)):
        return None, "", ""
    thread_repo, thread_number = str(pending_thread["repo"]), int(pending_thread["number"])
    base_sha = context.get("chatgpt_request_pending_base")
    producer = context.get("chatgpt_request_pending_producer")
    if (not isinstance(base_sha, str) or not _SHA_RE.fullmatch(base_sha)
            or not isinstance(producer, str) or not producer):
        return None, "", "request intent marker records no base/producer"
    # The marker's thread must still be the canonical request thread.
    task_repo = str(context.get("repo") or _resolve_task_repo(task, None, None) or "")
    canonical, _ = request_thread(task_repo, pr_number) if task_repo else (None, "")
    if (canonical is None or _github._repo_slug(canonical[0]) != _github._repo_slug(thread_repo)
            or canonical[1] != thread_number):
        return None, "", (f"request intent thread {thread_repo}#{thread_number} is not the "
                          f"canonical request thread {canonical}")
    comments = gh.comments(thread_repo, thread_number)
    if comments is None:
        return None, "thread read unavailable", ""
    identity = RequestIdentity(project=task.project or "", task_id=task.task_id,
                               pr_number=pr_number, sha=sha, base_sha=base_sha,
                               producer=producer)
    row, unknown = _find_request(comments, identity, not_before=pending_at)
    if row is None:
        return None, "", unknown
    state = {
        "chatgpt_thread": {"repo": thread_repo, "number": thread_number},
        "chatgpt_request_comment_id": int(row["id"]),
        "chatgpt_request_url": row.get("html_url") or "",
        "chatgpt_requested_at": pending_at,
        "chatgpt_base_sha": base_sha,
        "chatgpt_request_producer": producer,
        "chatgpt_request_adopted_at": now,
    }
    retry_on_sqlite_lock(queue.patch_context, task.task_id, state)
    logger.info("chatgpt_review: %s adopted request comment=%s via its intent marker",
                task.task_id, row["id"])
    return state, "", ""


def _artifact_snapshot(task: TaskRequest, sha: str) -> dict:
    """The exact request artifact; copy nested scope before any external I/O."""
    context = task.context or {}
    return json.loads(json.dumps({
        "task_id": task.task_id, "sha": sha, "task_type": task.task_type,
        "branch": task.branch, "pr_number": _pinned(task)[0],
        "kind": context.get("artifact_kind", context.get("reviewed_artifact_kind", "commit")),
        "scope": {key: context.get(key) for key in (
            "repo", "issue", "issue_number", "pr_number", "design_binding",
            "scope_anchors", "artifact_path", "scope", "artifact_scope")},
        "description": task.description,
    }))


def _acceptance_binder(task_id: str, *, sha: str, pr_number: int, frozen: dict,
                       verdict: Optional[str], reply: dict):
    """The ``before_commit`` hook that binds an accepted reply to its request.

    Runs inside ``TaskQueue.submit_result``'s transaction after the result
    writes. It re-reads the row through that connection and revalidates
    request, task, PR, sha, kind, scope and result state against the frozen
    dispatch snapshot, then appends :data:`REVIEW_REPLY_ACCEPTED_EVENT`
    through the same connection. Any failure raises
    :class:`AcceptanceBindingError`, so the verdict and its evidence commit or
    roll back together (#1216 rev3.1 D2); nothing is best-effort here.
    """
    def bind(conn, _result_gate, at: float) -> None:
        try:
            row = conn.execute(
                "SELECT task_type, description, branch, project, context, status, verdict, "
                "pr_number FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                raise AcceptanceBindingError("task row missing")
            context = json.loads(row["context"] or "{}")
            if not isinstance(context, dict):
                raise AcceptanceBindingError("task context unreadable")
            if row["status"] != "completed" or row["verdict"] != verdict:
                raise AcceptanceBindingError(
                    f"result state {row['status']}/{row['verdict']} is not the accepted {verdict}")
            live = TaskRequest(task_id=task_id, task_type=row["task_type"],
                               description=row["description"], branch=row["branch"] or "",
                               project=row["project"] or "", context=context,
                               pr_number=row["pr_number"])
            live_pr, live_sha = _pinned(live)
            if live_pr != pr_number or live_sha.lower() != sha.lower():
                raise AcceptanceBindingError(
                    f"task pins pr={live_pr} sha={live_sha}, request was pr={pr_number} sha={sha}")
            if not isinstance(context.get("chatgpt_request_comment_id"), int):
                raise AcceptanceBindingError("no recorded request comment")
            stored = TaskQueue._frozen_request_on(conn, task_id, REVIEW_REQUEST_FROZEN_EVENT, sha)
            if stored is None or stored != frozen:
                raise AcceptanceBindingError("frozen dispatch snapshot missing or changed")
            if context.get(TaskQueue.FROZEN_REQUEST_KEY) != frozen:
                raise AcceptanceBindingError("request snapshot on the row differs from the frozen one")
            if _artifact_snapshot(live, sha) != frozen:
                raise AcceptanceBindingError("artifact kind/scope changed since dispatch")
            if frozen.get("task_id") != task_id or frozen.get("pr_number") != pr_number:
                raise AcceptanceBindingError("frozen snapshot is for another task or PR")
            if conn.execute(
                    "SELECT 1 FROM task_exec_events WHERE task_id=? AND event=? "
                    "AND json_extract(fields, '$.sha')=? LIMIT 1",
                    (task_id, REVIEW_REPLY_ACCEPTED_EVENT, sha)).fetchone() is not None:
                raise AcceptanceBindingError("a reply was already accepted for this sha")
            TaskQueue._append_exec_event_on(
                conn, task_id, REVIEW_REPLY_ACCEPTED_EVENT, at, artifact=frozen, sha=sha,
                pr_number=pr_number, verdict=verdict, reply_comment_id=reply["id"],
                reply_url=reply.get("html_url") or "")
        except AcceptanceBindingError:
            raise
        except Exception as exc:
            raise AcceptanceBindingError(
                f"evidence write failed: {type(exc).__name__}: {exc}") from exc
    return bind


def _complete_with_reply(
    queue: TaskQueue, task: TaskRequest, row: dict, parsed: ReplyParse, *, sha: str,
    pr_number: int, submit_review_result_fn, now: float,
    adopted: Optional["SiblingReply"] = None,
) -> tuple[Optional[ChatGPTOutcome], str]:
    """Submit an accepted reply as this task's review result.

    ``(outcome, "")`` when the row ended -- ``review_completed``, or
    ``needs_human`` when the handler raised; ``(None, hold)`` when the result
    could not be submitted yet and the row keeps waiting.

    The reply is bound to the request frozen at dispatch
    (:data:`REVIEW_REQUEST_FROZEN_EVENT`): the row's current artifact must
    still equal it here, and again inside the result transaction, where the
    acceptance evidence is written through the same connection
    (:func:`_acceptance_binder`). A binding failure rolls the result back
    and holds the row; nothing is published (#1216 rev3.1 D2)."""
    current = queue.get_task(task.task_id)
    snapshot = (current.context or {}).get(TaskQueue.FROZEN_REQUEST_KEY) if current else None
    if snapshot is None or snapshot != _artifact_snapshot(current, sha):
        return None, "request artifact kind/scope changed or dispatch snapshot unavailable"
    frozen = queue.frozen_review_request(task.task_id, event=REVIEW_REQUEST_FROZEN_EVENT, sha=sha)
    if frozen is None:
        return None, "no frozen dispatch snapshot for this sha"
    if frozen != snapshot:
        return None, "request artifact differs from the frozen dispatch snapshot"
    if row.get("updated_at") and row.get("updated_at") != row.get("created_at"):
        return None, "edited review reply"
    link = row.get("html_url") or f"comment {row['id']}"
    result = review_result(parsed, task_id=task.task_id, sha=sha, pr_number=pr_number)
    if submit_review_result_fn is None:
        return None, "result handler unavailable"
    bind = _acceptance_binder(task.task_id, sha=sha, pr_number=pr_number, frozen=frozen,
                              verdict=result.verdict, reply=row)
    try:
        acknowledgement = submit_review_result_fn(task.task_id, result, before_commit=bind)
    except AcceptanceBindingError as exc:
        # The result transaction rolled back with its evidence: no verdict,
        # no cascade. The row waits; the next poll binds again or times out.
        logger.warning("chatgpt_review: %s reply %s not bound to its request -- %s",
                       task.task_id, link, exc)
        return None, f"acceptance not bound: {exc}"
    except Exception as exc:
        logger.exception("chatgpt_review: result handler failed for %s", task.task_id)
        return _end(queue, task, "needs_human", "chatgpt_review_handler_failed",
                    f"result handler raised {type(exc).__name__} ({link})"), ""
    if isinstance(acknowledgement, dict) and acknowledgement.get("held"):
        return None, f"result held: {acknowledgement['held']}"
    patch = {"reviewed_artifact_kind": snapshot["kind"],
             "reviewed_design_binding": snapshot["scope"].get("design_binding"),
             "chatgpt_reply_comment_id": row["id"], "chatgpt_reply_url": row.get("html_url") or "",
             "chatgpt_review_verdict": result.verdict, "chatgpt_ended_at": now}
    if adopted is not None:
        provenance = {"comment_id": row["id"], "comment_url": row.get("html_url") or "",
                      "sibling_task_id": adopted.sibling_task_id,
                      "sibling_result_posted_at": adopted.sibling_result_posted_at,
                      "reply_created_at": _created_epoch(row), "verdict": result.verdict,
                      "via": adopted.via, "disposition_comment_id": adopted.disposition_comment_id}
        patch["chatgpt_sibling_reply_adopted"] = provenance
        # After the submit: the event must never claim an adoption that was held.
        retry_on_sqlite_lock(
            queue.record_exec_event, task.task_id, SIBLING_ADOPTED_EVENT, at=now, **provenance)
        logger.info("chatgpt_review: %s adopted %s reply %s from sibling %s via %s",
                    task.task_id, result.verdict, link, adopted.sibling_task_id, adopted.via)
    retry_on_sqlite_lock(queue.patch_context, task.task_id, patch)
    return ChatGPTOutcome(task.task_id, "review_completed", result.verdict or ""), ""


@dataclass(frozen=True)
class SiblingReply:
    """A reply tagged with a terminal sibling's task id that answers this task (#1036)."""
    row: dict
    parsed: ReplyParse
    sibling_task_id: str
    sibling_result_posted_at: float
    #: "sibling_reply" (the reply itself) | "duplicate_of_disposition" (pointed at)
    via: str
    disposition_comment_id: Optional[int] = None


def _lineage_root(queue: TaskQueue, task: TaskRequest) -> str:
    context = task.context if isinstance(task.context, dict) else {}
    root = context.get("lineage_root_task_id")
    if isinstance(root, str) and root:
        return root
    current, seen = task, {task.task_id}
    while True:  # same walk as _lineage; contexts are operator-writable JSON
        current_context = current.context if isinstance(current.context, dict) else {}
        prev = current_context.get("prev_task_id")
        if not isinstance(prev, str) or not prev or prev in seen:
            return current.task_id
        parent = queue.get_task(prev)
        if parent is None:
            return current.task_id
        seen.add(prev)
        current = parent


@dataclass(frozen=True)
class LineageReviews:
    """What this task's lineage already settled, for :func:`_adoptable_sibling_reply`."""
    #: ``{task_id: result_posted_at}`` of the ended review rows pinned to the
    #: same PR and full sha. A row without a posted result (ended by a
    #: dispatcher force-fail) has no standing verdict and is skipped.
    siblings: dict[str, float]
    #: ``result_posted_at`` of the standing review: the newest among the
    #: siblings above that carry a verdict. ``None`` when none does.
    standing_at: Optional[float]
    #: comment ids any task in the lineage already took as its reply
    #: (``chatgpt_reply_comment_id``), direct or adopted; never twice.
    consumed: frozenset[int]


def _lineage_reviews(queue: TaskQueue, task: TaskRequest, pr_number: int,
                     sha: str) -> LineageReviews:
    siblings: dict[str, float] = {}
    standing_at: Optional[float] = None
    consumed: set[int] = set()
    for sibling in queue.list_tasks_for_lineage(_lineage_root(queue, task)):
        if sibling.task_id == task.task_id:
            continue
        sibling_context = sibling.context if isinstance(sibling.context, dict) else {}
        taken = sibling_context.get("chatgpt_reply_comment_id")
        if isinstance(taken, int) and not isinstance(taken, bool):
            consumed.add(taken)
        if (sibling.task_type != "review" or sibling.status not in TERMINAL_TASK_STATUSES
                or _pinned(sibling) != (pr_number, sha)):
            continue
        state = queue.get_exec_state(sibling.task_id) or {}
        posted = state.get("result_posted_at")
        if not isinstance(posted, (int, float)) or isinstance(posted, bool):
            continue
        siblings[sibling.task_id] = float(posted)
        if sibling.verdict and (standing_at is None or float(posted) > standing_at):
            standing_at = float(posted)
    return LineageReviews(siblings, standing_at, frozenset(consumed))


def _first_line(row: dict) -> str:
    lines = str(row.get("body") or "").strip().splitlines()
    return lines[0].strip() if lines else ""


def _adoptable_sibling_reply(
    queue: TaskQueue, task: TaskRequest, comments: list, *, request_id: int, pr_number: int,
    sha: str, deadline: float,
) -> Optional[SiblingReply]:
    """The sibling reply this task may take as its own verdict, or ``None``.

    Eligible: a strict ``[CHATGPT][CREW-REVIEW]`` reply whose header names a
    terminal sibling (see :func:`_lineage_reviews`) and this task's exact sha,
    posted after that sibling's ``result_posted_at`` (the reply that ended the
    sibling is already consumed) and after the lineage's standing verdict --
    a reply older than a later terminal review is superseded by it and must
    not replace its findings (review of PR #1069) -- no later than this task's
    deadline, and not already taken by any task in the lineage, so one comment
    ends at most one row even when clocks disagree. The reply may predate this
    task's request: that is the #1036 case. A ``DUPLICATE_OF task=<sibling>``
    disposition addressed to this task picks which eligible reply answers it;
    without one, the newest eligible reply does. Anything garbled, older,
    superseded, consumed, on another sha or another PR is ignored.
    """
    lineage = _lineage_reviews(queue, task, pr_number, sha)
    siblings = lineage.siblings
    if not siblings:
        return None
    rows: list[tuple[dict, float]] = []
    for row in comments:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            continue
        created = _created_epoch(row)
        if created is not None and created <= deadline:
            rows.append((row, created))
    rows.sort(key=lambda item: item[0]["id"])
    replies: dict[str, SiblingReply] = {}  # sibling -> its newest eligible reply
    for row, created in rows:
        header = _HEADER_RE.fullmatch(_first_line(row))
        if header is None or header.group(1) not in siblings or header.group(2) != sha:
            continue
        sibling = header.group(1)
        if created <= max(siblings[sibling], lineage.standing_at or 0.0):
            continue  # not newer than the tagged sibling, or superseded
        if row["id"] in lineage.consumed:
            continue  # a sibling already ended on this very comment
        parsed = parse_reply(str(row.get("body") or ""), task_id=sibling, sha=sha)
        if parsed.kind != "accepted" or (parsed.verdict == "request_changes"
                                         and len(parsed.text) < 10):
            continue
        replies[sibling] = SiblingReply(row, parsed, sibling, siblings[sibling], "sibling_reply")
    if not replies:
        return None
    for row, _created in reversed(rows):
        if row["id"] <= request_id:
            break  # a disposition answers a request, so it follows this task's
        header = _DISPOSITION_HEADER_RE.fullmatch(_first_line(row))
        if header is None or header.group(1) != task.task_id or header.group(2) != sha:
            continue
        pointer = _DUPLICATE_OF_RE.search(str(row.get("body") or ""))
        if pointer is not None and pointer.group(1) in replies:
            return replace(replies[pointer.group(1)], via="duplicate_of_disposition",
                           disposition_comment_id=row["id"])
    return max(replies.values(), key=lambda reply: reply.row["id"])


def _repost_request(queue: TaskQueue, task: TaskRequest, context: dict, thread: dict,
                    pr_number: int, sha: str, gh: GhClient, now: float) -> None:
    """Post the request once more on its own thread (#1011).

    A request nobody answers otherwise waits out the whole timeout. Exactly one
    re-post per task: ``chatgpt_reposted_at`` is recorded whether or not the
    post lands, so a failing post never loops. The deadline and the accepted
    reply window stay anchored on the FIRST request. An unreadable or
    non-open PR, or an unreadable head sha, re-posts nothing and records
    nothing; the next poll retries. A head that moved off the pinned sha is
    never re-posted (recorded as ``chatgpt_repost_skipped``)."""
    from agent_crew.claude_cloud import _resolve_task_repo
    task_repo = str(context.get("repo") or _resolve_task_repo(task, None, None) or "")
    if not task_repo:
        return
    pull = gh.pull(task_repo, pr_number)
    if not isinstance(pull, dict) or str(pull.get("state") or "").lower() != "open":
        return
    head_sha = str((pull.get("head") or {}).get("sha") or "")
    if not _SHA_RE.fullmatch(head_sha):
        return  # head unreadable: no decision, the next poll retries
    if head_sha.lower() != sha.lower():
        # The pinned sha is no longer the PR head. A request for it could not
        # get an exact-head review, so none is posted. Decided once and said
        # once; the first request and its deadline stand as they are.
        detail = f"PR head moved {sha} -> {head_sha}; not re-posting a stale request"
        queue.patch_context(task.task_id, {"chatgpt_reposted_at": now,
                                           "chatgpt_repost_skipped": detail})
        _notice(queue, task.task_id, "chatgpt_review_repost_skipped", detail)
        return
    files = gh.pull_files(task_repo, pr_number)
    if files is None:
        return
    body = _request_body(queue, task, task_repo, pr_number, sha, pull, files)
    posted = gh.post_comment(thread["repo"], int(thread["number"]), body)
    first_url = str(context.get("chatgpt_request_url") or
                    f"comment {context.get('chatgpt_request_comment_id')}")
    if posted is None:
        queue.patch_context(task.task_id, {"chatgpt_reposted_at": now,
                                           "chatgpt_repost_failed": True})
        _notice(queue, task.task_id, "chatgpt_review_reposted",
                f"{first_url} -> re-post FAILED on {thread['repo']}#{thread['number']}; "
                "not retried")
        return
    new_url = posted.get("html_url") or f"comment {posted['id']}"
    queue.patch_context(task.task_id, {"chatgpt_reposted_at": now,
                                       "chatgpt_repost_comment_id": int(posted["id"]),
                                       "chatgpt_repost_url": posted.get("html_url") or ""})
    logger.info("chatgpt_review: re-posted %s request comment=%s", task.task_id, posted["id"])
    _notice(queue, task.task_id, "chatgpt_review_reposted", f"{first_url} -> {new_url}")


def reconcile_chatgpt_reviews(queue: TaskQueue, *, submit_review_result_fn=None,
                              gh: Optional[GhClient] = None,
                              now: Optional[float] = None) -> List[ChatGPTOutcome]:
    """Reconcile every in_progress chatgpt review. Called from the server's
    existing watchdog tick, like the cloud reconciler -- no loop of its own."""
    outcomes = []
    for task in queue.list_in_progress_by_dispatch_channel(DISPATCH_CHANNEL):
        try:
            outcomes.append(reconcile_chatgpt_review(
                queue, task, submit_review_result_fn=submit_review_result_fn, gh=gh, now=now))
        except Exception:
            logger.exception("chatgpt_review: reconcile failed for %s", task.task_id)
    return outcomes
