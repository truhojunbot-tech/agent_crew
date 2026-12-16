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

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable, List, Optional

from agent_crew import github as _github
from agent_crew import lineage_human_gate as gate
from agent_crew.protocol import RESULT_COMMIT_CONTEXT_KEY, TaskRequest, TaskResult
from agent_crew.queue import (
    TERMINAL_TASK_STATUSES,
    AdmissionRefused,
    TaskQueue,
    is_sqlite_locked_error,
    retry_on_sqlite_lock,
)
from agent_crew.role_mapping import provider_family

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
_HEADER_RE = re.compile(r"\[CHATGPT\]\[CREW-REVIEW\] task=(\S+) sha=(\S+)(?: req=([0-9a-f]{16}))?")
#: The first line :func:`build_request_comment` writes (#1010 adoption):
#: crew, task, PR, sha and base -- every field is part of the identity.
_REQUEST_HEADER_RE = re.compile(
    r"\[REVIEW REQUEST\]\[crew:([^\]]*)\] task=(\S+) pr=#(\d+) "
    r"sha=([0-9a-fA-F]{40}) base=(\S*)(?: req=([0-9a-f]{16}))?")
_VERDICT_RE = re.compile(r"VERDICT: (approve|request_changes)")
#: A line is a verdict line only when the word is followed by a colon, so prose
#: such as "Verdict covers this exact SHA" is review text, not a 2nd verdict (#1016).
_VERDICT_LINE_RE = re.compile(r"(?i)^\s*verdict\s*:")
#: #1036: ChatGPT answers a request it judges a same-sha duplicate with this
#: header instead of a verdict, naming the sibling task it already answered.
DISPOSITION_PREFIX = "[CHATGPT][DUPLICATE_REQUEST_DISPOSITION]"
_DISPOSITION_HEADER_RE = re.compile(
    r"\[CHATGPT\]\[DUPLICATE_REQUEST_DISPOSITION\] task=(\S+) sha=(\S+)(?: req=([0-9a-f]{16}))?")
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

    def pull_files(self, repo: str, number: int) -> Optional[list]:
        out = self._api([
            "--paginate", f"repos/{_github._repo_slug(repo)}/pulls/{number}/files",
            "--jq", ".[] | {filename: .filename, additions: .additions, "
                    "deletions: .deletions, status: .status}",
        ])
        if out is None:
            return None
        items: list = []
        for raw in out.splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                items.append(line)
            else:
                if isinstance(parsed, dict) and parsed.get("filename"):
                    items.append(parsed)
                elif isinstance(parsed, str) and parsed.strip():
                    items.append(parsed.strip())
        return items

    def comments(self, repo: str, number: int) -> Optional[list[dict]]:
        out = self._api(["--paginate", f"repos/{_github._repo_slug(repo)}/issues/{number}/comments",
                         "--jq", ".[] | {id: .id, body: .body, html_url: .html_url, "
                         "created_at: .created_at, updated_at: .updated_at, "
                         "issue_url: .issue_url, user: .user.login}"])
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

def reply_header(task_id: str, sha: str, rid=None) -> str:
    return f"{REPLY_PREFIX} task={task_id} sha={sha}" + (f" req={rid}" if rid else "")


_PROVENANCE_MAX_BYTES = 1535
_PRIOR_FINDINGS_MAX_LINES = 40
_CHECKLIST_MAX_LINES = 30
_PRODUCER_LIFECYCLE_EVENTS = frozenset((
    "claimed", "dispatched", "result", "dispatcher_failed", "requeued", "cancelled",
))
_CHECKLIST_LINE_RE = re.compile(r"(?i)\b(?:CLASS[-_ ]?SWEEP|RT[1-6])\b")
_CHECKLIST_BLOCK_HEAD_RE = re.compile(
    r"(?i)^(?:#{1,6}\s*|\*{1,2})?(?:CLASS[-_ ]?SWEEP|RT[1-6](?:\s*(?:\.\.|-|–|to)\s*RT[1-6])?)\b.*:\s*$"
    r"|^(?:#{1,6}\s+)(?:CLASS[-_ ]?SWEEP|RT[1-6])\b",
)


def _utc_iso(ts: object) -> str:
    if isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(ts) and ts > 0:
        return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return "(not recorded)"


def _format_diff_stat(files: list) -> list[str]:
    entries: list[tuple[str, Optional[int], Optional[int]]] = []
    for item in files or []:
        if isinstance(item, dict):
            name = str(item.get("filename") or "").strip()
            add = item.get("additions") if type(item.get("additions")) is int else None
            dele = item.get("deletions") if type(item.get("deletions")) is int else None
        else:
            name = str(item or "").strip()
            add = dele = None
        if name:
            entries.append((name, add, dele))
    has_stats = any(a is not None or d is not None for _, a, d in entries)
    if has_stats:
        total_add = sum(a for _, a, _ in entries if a is not None)
        total_del = sum(d for _, _, d in entries if d is not None)
        header = f"### Diff stat ({len(entries)} files, +{total_add}/-{total_del})"
    else:
        header = f"### Diff stat ({len(entries)} files)"
    if not entries:
        return [header, "(none reported)"]
    rendered = [header]
    for name, add, dele in entries:
        if add is not None and dele is not None:
            rendered.append(f"- {name} (+{add}/-{dele})")
        else:
            rendered.append(f"- {name}")
    return rendered


def _cap_section_lines(lines: list[str], max_lines: int, label: str) -> list[str]:
    if len(lines) <= max_lines:
        return list(lines)
    kept = max(0, max_lines - 1)
    dropped = len(lines) - kept
    return [*lines[:kept], f"- (... {dropped} {label} dropped; cap {max_lines} lines)"]


def _extract_checklist_lines(summary: str) -> list[str]:
    if not isinstance(summary, str) or not summary.strip():
        return []
    found: list[str] = []
    in_block = False
    for raw in summary.splitlines():
        stripped = raw.strip()
        if not stripped:
            in_block = False
            continue
        if _CHECKLIST_LINE_RE.search(stripped):
            found.append(stripped)
            in_block = bool(_CHECKLIST_BLOCK_HEAD_RE.match(stripped))
        elif in_block:
            if raw.startswith((" ", "\t")) or stripped.startswith(("-", "*", "•")):
                found.append(stripped)
            else:
                in_block = False
    return found


def _default_provenance_lines(task_id: str) -> list[str]:
    return [
        "### Producer receipt",
        "- producer: (not recorded)",
        "- task: (not recorded) | task_type: (not recorded) | status: (not recorded)",
        "- claimed agent: (not recorded) | claim_source: (not recorded) | build_commit: (not recorded)",
        "- attempt: (not recorded) | dispatch channel: (not recorded)",
        "- dispatched_at: (not recorded) | result_at: (not recorded)",
        "- artifact HEAD (result_commit): (not recorded)",
        "### Review claim",
        f"- review task: {task_id} | claimed agent: (not recorded) | build_commit: (not recorded)",
        "- claimed_at: (not recorded) | attempt: (not recorded)",
        "### Family",
        f"- producer family (not recorded) vs reviewer family {provider_family(PROVIDER_NAME)} (unverified)",
    ]


def build_request_comment(*, rid=None, project: str, task_id: str, pr_number: int, pr_url: str,
                          head_sha: str, base_sha: str, issue_link: str, acceptance: str,
                          files: list, suite_counts: list[str], root_task_id: str = "",
                          correction: Optional[list[str]] = None,
                          coordinator_scope: Optional[tuple[str, str]] = None,
                          provenance: Optional[list[str]] = None,
                          acceptance_verbatim: str = "",
                          prior_findings: Optional[list[str]] = None,
                          check_list: Optional[list[str]] = None) -> str:
    """``correction`` is the body of "This correction" (#1008 / alfred#405
    RCA4): a fix-round successor needs evidence for its delta, so the root's
    acceptance and the PR body's suite counts alone are stale evidence.
    ``coordinator_scope`` is ``(task_id, description)`` of a review a
    coordinator enqueued with its own scope.

    #1261: sections in order:
    1. Provenance (from crew tasks.db)
    2. WHAT CHANGED (diff stat + verbatim acceptance / root acceptance)
    3. PRIOR FINDINGS (each earlier verdict finding with answer slot)
    4. CHECK LIST (implementer CLASS-SWEEP & RT1..RT6)
    5. ASK (one pass, all findings with file:line + reproduction, PASS condition)
    followed by ``## Required reply format`` (keeping ``lines[-4]`` as
    ``reply_header`` for ``_seal`` / ``_valid_request``)."""
    prov = provenance if provenance is not None else _default_provenance_lines(task_id)
    findings_body = (
        _cap_section_lines(prior_findings, _PRIOR_FINDINGS_MAX_LINES, "prior finding(s)")
        if prior_findings else ["(none)"]
    )
    checklist_body = (
        _cap_section_lines(check_list, _CHECKLIST_MAX_LINES, "check list line(s)")
        if check_list else [
            "(implementer reported none) — treat missing CLASS-SWEEP / RT1..RT6 evidence as a finding prompt."
        ]
    )
    lines = [
        f"{REQUEST_PREFIX}[crew:{project}] task={task_id} pr=#{pr_number} "
        f"sha={head_sha} base={base_sha}" + (f" req={rid}" if rid else ""),
        "",
        f"PR: {pr_url}",
        f"Issue: {issue_link or '(none recorded)'}",
        "",
        "## Provenance (from crew tasks.db)",
        *prov,
        "",
        "## WHAT CHANGED",
        *_format_diff_stat(files),
        "",
    ]
    if acceptance_verbatim and acceptance_verbatim.strip():
        lines += [
            "### Acceptance criteria (verbatim)",
            acceptance_verbatim.strip(),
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
        ("## Full-suite counts from the PR body (may predate this head)" if correction
         else "## Full-suite counts (from the PR body)"),
        *(suite_counts or ["(not found in the PR body)"]),
        "",
        "## PRIOR FINDINGS (for each item answer: closed / still open / regressed)",
        *findings_body,
        "",
        "## CHECK LIST (implementer CLASS-SWEEP & RT1..RT6 — try to break each item)",
        *checklist_body,
        "",
        "## ASK",
        "- Review in one pass and report ALL findings together; each finding must cite "
        "`file:line` and a concrete reproduction (or counterexample).",
        "- For every item in PRIOR FINDINGS, answer `closed`, `still open`, or `regressed` with evidence.",
        "- For every item in CHECK LIST, try to break it (if `(implementer reported none)`, "
        "raise that absence as a finding).",
        "- PASS condition: emit `VERDICT: approve` ONLY IF every PRIOR FINDINGS item is closed, "
        "every CHECK LIST item survives an attempt to break it, and no new finding exists.",
        "",
        "## Required reply format",
        "Review the whole PR against its issue/design and all prior findings on this PR, "
        "not only the delta; report ALL remaining findings in one verdict with file:line "
        "and expected fix; later rounds may raise only issues introduced by later commits "
        "or state why they were not visible; on approve state no known findings remain.",
        "",
        "Reply on this thread. The first line must be exactly:",
        "```",
        reply_header(task_id, head_sha, rid),
        "```",
        "and exactly one line must be `VERDICT: approve` or `VERDICT: request_changes`.",
        "Findings follow as free text. Review this sha only; a reply naming any other "
        "sha, or with no/several VERDICT lines, is not accepted and goes to a human.",
    ]
    return "\n".join(
        line.rstrip() for line in "\n".join(lines).replace("\r\n", "\n").split("\n")
    ).rstrip()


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


def parse_reply(body: str, *, task_id: str, sha: str, rid=None) -> ReplyParse:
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
    if header.group(3) != rid:
        return ReplyParse("rejected", reason="request id mismatch")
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


def _lineage(conn, task: TaskRequest) -> _Lineage:
    """Walk prev_task_id back from ``task``, nearest first. The root's
    description is the spec; a fix round's own description is not."""
    context = task.context if isinstance(task.context, dict) else {}
    root = nearest = None
    prev_reviewed_sha = ""
    seen: set[str] = set()
    current = context.get("prev_task_id")
    while isinstance(current, str) and current and current not in seen:
        seen.add(current)
        row = conn.execute("SELECT * FROM tasks WHERE task_id=? AND project=?",
                           (current, task.project)).fetchone()
        if not row:
            break
        parent = TaskQueue._task_from_row(row)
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
def _generic_review(task):
    pr, sha = _pinned(task)
    label = (task.description or "").strip()
    return bool(re.fullmatch(
        rf"Review (?:PR #{pr}|branch {re.escape(repr(task.branch))}) for task [\w./:-]+\."
        rf"|Review PR #{pr} at {sha[:12]} \(re-dispatched: [\w./:-]+ reviewed an older head\)",
        label))


def _coordinator_scope(task: TaskRequest) -> Optional[tuple[str, str]]:
    context = task.context if isinstance(task.context, dict) else {}
    description = (task.description or "").strip()
    if (context.get("allow_duplicate_review") is True
            or (description and not _generic_review(task))):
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


POSTED_EVENT = "chatgpt_request_posted"
_SLOT = "{CREW_RID}"


class RequestBindingConflict(ValueError):
    pass


class StaleDispatch(ValueError):
    pass


def _digest(text):
    normalized = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).rstrip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _seal(identity, template):
    # Only these two generated lines have slots. Supplied text is opaque.
    lines = template.split("\n")
    payload_digest = _digest(template)
    digest = _digest(_canonical(dict(identity, payload_digest=payload_digest)))
    rid = digest[:16]
    for index in (0, -4):
        if not lines[index].endswith(" req=" + _SLOT):
            raise ValueError("missing generated request slot")
        lines[index] = lines[index][:-len(_SLOT)] + rid
    body = "\n".join(lines)
    return dict(identity, payload_digest=payload_digest, identity_digest=digest,
                rid=rid, body=body, body_digest=_digest(body))


def _valid_request(request):
    lines = request["body"].split("\n")
    rid = request["rid"]
    if (len(lines) < 5 or lines[-4] != reply_header(request["task_id"], request["sha"], rid)
            or lines[0] != (f"[REVIEW REQUEST][crew:{request['project']}] task={request['task_id']} "
                            f"pr=#{request['pr_number']} sha={request['sha']} "
                            f"base={request['base_sha']} req={rid}")):
        return False
    for i in (0, -4):
        lines[i] = lines[i][:-16] + _SLOT
    identity = {k: v for k, v in request.items() if k not in
                ("body", "body_digest", "identity_digest", "payload_digest", "rid")}
    return (_digest(request["body"]) == request["body_digest"]
            and _digest("\n".join(lines)) == request["payload_digest"]
            and _digest(_canonical(dict(identity, payload_digest=request["payload_digest"])))
            == request["identity_digest"] and rid == request["identity_digest"][:16])


def _lineage_evidence(conn, task, parsed=None):
    """Record every ancestry edge, including secondary links and intent bindings."""
    if parsed is None:
        parsed = gate._project_rows(conn, task.project)
    by_id = {r["task_id"]: (r, ctx) for r, ctx, *_ in parsed}
    root = gate._parsed_root(by_id, task.task_id)
    if not root:
        return None
    try:
        resolved = gate._intent_lineage(
            conn, parsed, project=task.project, context=task.context.copy(),
            task_id=task.task_id, pr=_pinned(task)[0])
    except gate.LineageHumanGateError:
        return None
    if resolved.get("lineage_root_task_id", root) != root:
        return None
    edges, todo = {}, {task.task_id}
    while todo:
        node = todo.pop()
        ctx = by_id[node][1]
        edges[node] = {k: ctx[k] for k in (*gate._LINK_KEYS, "external_operation_id",
                                           "cap_inherited_from") if k in ctx}
        todo.update(gate._lineage_links(ctx)[0] - edges.keys())
    intents = {}
    for op, ids in conn.execute("SELECT external_operation_id,task_ids FROM work_intents "
                                "WHERE project=?", (task.project,)):
        for node in edges.keys() & set(json.loads(ids)):
            if node in intents or edges[node].get("external_operation_id", op) != op:
                return None
            intents[node] = op
    if any(edge.get("external_operation_id") and edge["external_operation_id"] not in intents.values()
           for edge in edges.values()):
        return None
    return dict(root=root, edges=edges, intents=intents)


def _safe_json_dict(raw: object) -> dict:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _producer_commit(ctx: dict) -> str:
    for key in (RESULT_COMMIT_CONTEXT_KEY, "head_sha"):
        raw = ctx.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _task_exec_events(conn, task_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT event_id, event, at, fields FROM task_exec_events "
        "WHERE task_id=? ORDER BY event_id ASC",
        (task_id,),
    ).fetchall()
    return [
        {
            "event_id": row["event_id"],
            "event": row["event"],
            "at": row["at"],
            "fields": _safe_json_dict(row["fields"]),
        }
        for row in rows
    ]


def _analyze_producer_events(events: list[dict]) -> dict:
    claims: list[dict] = []
    dispatches: list[dict] = []
    results: list[dict] = []
    matched_results: list[tuple[dict, dict, dict]] = []
    unmatched_results: list[dict] = []
    lifecycle: list[dict] = []
    open_claim: Optional[dict] = None
    open_dispatch: Optional[dict] = None
    for ev in events:
        name = ev["event"]
        if name not in _PRODUCER_LIFECYCLE_EVENTS:
            continue
        lifecycle.append(ev)
        if name == "claimed":
            claims.append(ev)
            open_claim = ev
            open_dispatch = None
        elif name == "dispatched":
            dispatches.append(ev)
            open_dispatch = ev
        elif name in ("requeued", "cancelled", "dispatcher_failed"):
            open_claim = None
            open_dispatch = None
        elif name == "result":
            results.append(ev)
            if open_claim is not None and open_dispatch is not None:
                matched_results.append((open_claim, open_dispatch, ev))
                open_claim = None
                open_dispatch = None
            else:
                unmatched_results.append(ev)
    return {
        "claims": claims,
        "dispatches": dispatches,
        "results": results,
        "matched_results": matched_results,
        "unmatched_results": unmatched_results,
        "lifecycle": lifecycle,
    }


def _format_lifecycle_event(ev: dict, *, unmatched: bool = False, prefix: str = "") -> str:
    tag = f"[{prefix}] " if prefix else ""
    fields = ev["fields"]
    iso = _utc_iso(ev["at"])
    name = ev["event"]
    if unmatched:
        status = fields.get("status") or "(not recorded)"
        outcome = fields.get("outcome") or "(not recorded)"
        return f"- {tag}unmatched result event: {iso} status={status} outcome={outcome}"
    if name == "claimed":
        agent = fields.get("agent") or "(not recorded)"
        via = fields.get("via") or "(not recorded)"
        build = fields.get("build_commit") or "(not recorded)"
        return f"- {tag}event claimed: {iso} agent={agent} via={via} build={build}"
    if name == "dispatched":
        att = fields.get("attempt")
        att_s = str(att) if att is not None else "(not recorded)"
        channel = fields.get("channel") or "(not recorded)"
        agent = fields.get("agent") or "(not recorded)"
        return f"- {tag}event dispatched: {iso} attempt={att_s} channel={channel} agent={agent}"
    if name == "result":
        status = fields.get("status") or "(not recorded)"
        outcome = fields.get("outcome") or "(not recorded)"
        return f"- {tag}event result: {iso} status={status} outcome={outcome}"
    reason = fields.get("reason")
    suffix = f" reason={reason}" if reason else ""
    return f"- {tag}event {name}: {iso}{suffix}"


def _lineage_member_rows(conn, live: TaskRequest, parsed, evidence) -> list:
    """All other tasks in ``live``'s lineage, read on ``conn`` (chronological)."""
    live_ctx = live.context if isinstance(live.context, dict) else {}
    prev_id = live_ctx.get("prev_task_id")
    has_prev = isinstance(prev_id, str) and bool(prev_id.strip())
    if not has_prev and not evidence:
        return []

    discovered: set[str] = set()
    top_id: Optional[str] = None
    current = prev_id if has_prev else None
    while isinstance(current, str) and current and current not in discovered:
        discovered.add(current)
        row = conn.execute(
            "SELECT task_id, context FROM tasks WHERE task_id=? AND project=?",
            (current, live.project),
        ).fetchone()
        if row is None:
            break
        top_id = row["task_id"]
        ctx = _safe_json_dict(row["context"])
        current = ctx.get("prev_task_id")

    root_id = (evidence or {}).get("root") or top_id
    if root_id:
        discovered.add(root_id)
        children: dict[str, set[str]] = {}
        for row, ctx, *_ in parsed:
            tid = row["task_id"]
            if not isinstance(ctx, dict):
                continue
            for key in ("prev_task_id", "parent_task_id", "lineage_root_task_id", "root_task_id"):
                parent = ctx.get(key)
                if isinstance(parent, str) and parent and parent != tid:
                    children.setdefault(parent, set()).add(tid)
        stack = [root_id]
        while stack:
            node = stack.pop()
            for child in children.get(node, ()):
                if child not in discovered:
                    discovered.add(child)
                    stack.append(child)

    discovered.discard(live.task_id)
    if root_id:
        # Exclude any descendants of live (cannot be earlier reviews or producers of live).
        desc_stack = [live.task_id]
        descendants: set[str] = set()
        while desc_stack:
            node = desc_stack.pop()
            for child in children.get(node, ()):
                if child not in descendants:
                    descendants.add(child)
                    desc_stack.append(child)
        discovered -= descendants
    if not discovered:
        return []
    placeholders = ",".join("?" for _ in discovered)
    rows = conn.execute(
        f"SELECT * FROM tasks WHERE project=? AND task_id IN ({placeholders})",
        (live.project, *sorted(discovered)),
    ).fetchall()
    return sorted(rows, key=lambda r: (r["created_at"] or 0.0, r["task_id"]))


def _assemble_provenance_budget(
    producer_header: list[str],
    event_lines: list[str],
    review_header: list[str],
    family_header: list[str],
) -> list[str]:
    """Keep the entire Provenance section strictly under 1.5 KB by truncating
    only ``event_lines`` (never the header fields)."""
    if not event_lines:
        return [*producer_header, *review_header, *family_header]

    def _size(ev_lines: list[str]) -> int:
        text = "\n".join([
            "## Provenance (from crew tasks.db)",
            *producer_header, *ev_lines, *review_header, *family_header,
        ])
        return len(text.encode("utf-8"))

    if _size(event_lines) <= _PROVENANCE_MAX_BYTES:
        return [*producer_header, *event_lines, *review_header, *family_header]

    unmatched = [line for line in event_lines if "unmatched result event:" in line]
    routine = [line for line in event_lines if "unmatched result event:" not in line]
    prioritized = unmatched + routine
    kept: list[str] = []
    for idx in range(len(prioritized)):
        candidate = prioritized[:idx + 1]
        dropped = len(prioritized) - len(candidate)
        note = [f"- (... {dropped} event(s) truncated to stay under 1.5 KB)"] if dropped else []
        if _size([*candidate, *note]) <= _PROVENANCE_MAX_BYTES:
            kept = candidate
        else:
            break
    dropped = len(prioritized) - len(kept)
    note = [f"- (... {dropped} event(s) truncated to stay under 1.5 KB)"] if dropped else []
    kept_ids = {id(line) for line in kept}
    ordered_kept = [line for line in event_lines if id(line) in kept_ids]
    final_events = [*ordered_kept, *note]
    if _size(final_events) > _PROVENANCE_MAX_BYTES:
        final_events = note if _size(note) <= _PROVENANCE_MAX_BYTES else []
    return [*producer_header, *final_events, *review_header, *family_header]


def _producer_fields_from_row(conn, prod_row, sha: str) -> dict:
    prod_ctx = _safe_json_dict(prod_row["context"])
    events = _task_exec_events(conn, prod_row["task_id"])
    analysis = _analyze_producer_events(events)
    claims = analysis["claims"]
    dispatches = analysis["dispatches"]
    results = analysis["results"]
    matched_results = analysis["matched_results"]
    unmatched_results = analysis["unmatched_results"]

    if len(claims) == 1:
        c_ev = claims[0]
        claimed_agent = c_ev["fields"].get("agent") or prod_row["claimed_by_agent"] or "(not recorded)"
        claim_source = (c_ev["fields"].get("via") or prod_row["claim_source"]
                        or prod_row["claimed_via"] or "(not recorded)")
        build_commit = c_ev["fields"].get("build_commit") or prod_row["claim_build_commit"] or "(not recorded)"
    elif len(claims) > 1:
        claimed_agent = f"UNKNOWN ({len(claims)} claims; see events)"
        claim_source = f"UNKNOWN ({len(claims)} claims; see events)"
        build_commit = f"UNKNOWN ({len(claims)} claims; see events)"
    else:
        claimed_agent = prod_row["claimed_by_agent"] or "(not recorded)"
        claim_source = prod_row["claim_source"] or prod_row["claimed_via"] or "(not recorded)"
        build_commit = prod_row["claim_build_commit"] or "(not recorded)"

    if len(dispatches) == 1:
        d_ev = dispatches[0]
        att = d_ev["fields"].get("attempt")
        if att is None:
            att = prod_row["dispatch_attempt"]
        attempt_str = str(att) if att is not None else "(not recorded)"
        channel = d_ev["fields"].get("channel") or prod_row["dispatch_channel"] or "(not recorded)"
        dispatched_at = _utc_iso(d_ev["at"] if d_ev["at"] is not None else prod_row["dispatched_at"])
    elif len(dispatches) > 1:
        attempt_str = f"UNKNOWN ({len(dispatches)} dispatches; see events)"
        channel = f"UNKNOWN ({len(dispatches)} dispatches; see events)"
        dispatched_at = f"UNKNOWN ({len(dispatches)} dispatches; see events)"
    else:
        att = prod_row["dispatch_attempt"]
        attempt_str = str(att) if att is not None else "(not recorded)"
        channel = prod_row["dispatch_channel"] or "(not recorded)"
        dispatched_at = _utc_iso(prod_row["dispatched_at"])

    if matched_results:
        r_ev = matched_results[-1][2]
    else:
        r_ev = results[-1] if results else None
    result_at = _utc_iso(r_ev["at"] if r_ev else prod_row["result_posted_at"])
    artifact_head = _producer_commit(prod_ctx) or "(not recorded)"

    head_matches = artifact_head != "(not recorded)" and artifact_head.lower() == sha.lower()
    is_completed = prod_row["status"] == "completed"
    is_bound = (
        head_matches
        and is_completed
        and len(claims) == 1
        and len(dispatches) == 1
        and len(results) == 1
        and len(matched_results) == 1
        and not unmatched_results
    )
    if is_bound:
        binding_str = "bound (1 claim + 1 dispatch preceded completed result)"
    else:
        reasons: list[str] = []
        if not head_matches:
            reasons.append(f"artifact HEAD {artifact_head} != {sha}")
        if not is_completed:
            reasons.append(f"status={prod_row['status']}")
        if unmatched_results:
            reasons.append(f"{len(unmatched_results)} unmatched result event(s)")
        if len(claims) != 1 or len(dispatches) != 1:
            reasons.append(f"{len(claims)} claim(s), {len(dispatches)} dispatch(es)")
        if len(results) != 1:
            reasons.append(f"{len(results)} result event(s)")
        binding_str = "UNKNOWN (" + ("; ".join(reasons) or "unverified attempt") + ")"

    unmatched_ids = {ev["event_id"] for ev in unmatched_results}
    event_lines: list[str] = []
    if not is_bound or unmatched_results:
        for ev in analysis["lifecycle"]:
            event_lines.append(_format_lifecycle_event(ev, unmatched=ev["event_id"] in unmatched_ids))

    recorded_agents: set[str] = set()
    for ev in claims:
        if ev["fields"].get("agent"):
            recorded_agents.add(str(ev["fields"]["agent"]))
    for ev in dispatches:
        if ev["fields"].get("agent"):
            recorded_agents.add(str(ev["fields"]["agent"]))
    for col in (prod_row["claimed_by_agent"], prod_row["dispatch_agent"]):
        if col:
            recorded_agents.add(str(col))
    families = {provider_family(a) for a in recorded_agents if provider_family(a)}
    if len(families) == 1:
        family_str = next(iter(families))
    elif len(families) > 1:
        family_str = f"UNKNOWN (multiple: {', '.join(sorted(families))})"
    else:
        family_str = "(not recorded)"

    return {
        "task_id": prod_row["task_id"],
        "task_type": prod_row["task_type"] or "(not recorded)",
        "status": prod_row["status"] or "(not recorded)",
        "binding": binding_str,
        "claimed_agent": claimed_agent,
        "claim_source": claim_source,
        "build_commit": build_commit,
        "attempt": attempt_str,
        "channel": channel,
        "dispatched_at": dispatched_at,
        "result_at": result_at,
        "artifact_head": artifact_head,
        "event_lines": event_lines,
        "family": family_str,
        "analysis": analysis,
    }


def _build_provenance_lines(conn, live_row, live: TaskRequest, sha: str,
                            lineage: _Lineage, lineage_rows: list) -> tuple[list[str], Optional[object], bool]:
    """Build ``## Provenance (from crew tasks.db)`` inside ``_request_body``'s
    single read transaction. Never reads ``/health`` or ``provenance.build()``."""
    rev_events = _task_exec_events(conn, live.task_id)
    rev_claims = [ev for ev in rev_events if ev["event"] == "claimed"]
    rev_dispatches = [ev for ev in rev_events if ev["event"] == "dispatched"]
    rev_claim = rev_claims[-1] if rev_claims else None
    rev_dispatch = rev_dispatches[-1] if rev_dispatches else None
    rev_agent = ((rev_claim["fields"].get("agent") if rev_claim else None)
                 or live_row["claimed_by_agent"] or "(not recorded)")
    rev_build = ((rev_claim["fields"].get("build_commit") if rev_claim else None)
                 or live_row["claim_build_commit"] or "(not recorded)")
    rev_claimed_at = _utc_iso(rev_claim["at"] if rev_claim else live_row["claimed_at"])
    rev_att = rev_dispatch["fields"].get("attempt") if rev_dispatch else None
    if rev_att is None:
        rev_att = live_row["dispatch_attempt"]
    rev_attempt_str = str(rev_att) if rev_att is not None else "(not recorded)"

    review_header = [
        "### Review claim",
        f"- review task: {live.task_id} | claimed agent: {rev_agent} | build_commit: {rev_build}",
        f"- claimed_at: {rev_claimed_at} | attempt: {rev_attempt_str}",
    ]

    live_ctx = live.context if isinstance(live.context, dict) else {}
    prev_task_id = live_ctx.get("prev_task_id")
    unique_producer_row = None
    producer_ambiguous = False
    event_lines: list[str] = []

    if not (isinstance(prev_task_id, str) and prev_task_id.strip()):
        producer_header = [
            "### Producer receipt",
            "- producer: (not recorded: no prev_task_id)",
            "- task: (not recorded) | task_type: (not recorded) | status: (not recorded)",
            "- claimed agent: (not recorded) | claim_source: (not recorded) | build_commit: (not recorded)",
            "- attempt: (not recorded) | dispatch channel: (not recorded)",
            "- dispatched_at: (not recorded) | result_at: (not recorded)",
            "- artifact HEAD (result_commit): (not recorded)",
        ]
        producer_family_str = "(not recorded)"
    else:
        candidates = [
            row for row in lineage_rows
            if row["task_type"] not in ("review", "test")
            and _producer_commit(_safe_json_dict(row["context"])).lower() == sha.lower()
        ]
        if len(candidates) == 1:
            unique_producer_row = candidates[0]
            info = _producer_fields_from_row(conn, unique_producer_row, sha)
            producer_header = [
                "### Producer receipt",
                f"- task: {info['task_id']} | task_type: {info['task_type']} | status: {info['status']}",
                f"- producer attempt binding: {info['binding']}",
                f"- claimed agent: {info['claimed_agent']} | claim_source: {info['claim_source']} | build_commit: {info['build_commit']}",
                f"- attempt: {info['attempt']} | dispatch channel: {info['channel']}",
                f"- dispatched_at: {info['dispatched_at']} | result_at: {info['result_at']}",
                f"- artifact HEAD (result_commit): {info['artifact_head']}",
            ]
            event_lines = info["event_lines"]
            producer_family_str = info["family"]
        elif len(candidates) > 1:
            producer_ambiguous = True
            producer_family_str = "UNKNOWN (ambiguous producer)"
            producer_header = [
                "### Producer receipt",
                f"- producer attempt binding: UNKNOWN (ambiguous: {len(candidates)} lineage members report head {sha})",
            ]
            for row in candidates:
                info = _producer_fields_from_row(conn, row, sha)
                producer_header += [
                    f"- candidate task: {info['task_id']} | task_type: {info['task_type']} | status: {info['status']}",
                    f"  claimed agent: {info['claimed_agent']} | claim_source: {info['claim_source']} | build_commit: {info['build_commit']}",
                    f"  attempt: {info['attempt']} | dispatch channel: {info['channel']} | dispatched_at: {info['dispatched_at']} | result_at: {info['result_at']} | HEAD: {info['artifact_head']}",
                ]
                unmatched_ids = {ev["event_id"] for ev in info["analysis"]["unmatched_results"]}
                for ev in info["analysis"]["lifecycle"]:
                    event_lines.append(
                        _format_lifecycle_event(ev, unmatched=ev["event_id"] in unmatched_ids,
                                                prefix=info["task_id"]))
        else:
            fallback_row = None
            if lineage.nearest is not None:
                fallback_row = next(
                    (r for r in lineage_rows if r["task_id"] == lineage.nearest.task_id), None)
            if fallback_row is not None:
                info = _producer_fields_from_row(conn, fallback_row, sha)
                producer_header = [
                    "### Producer receipt",
                    f"- task: {info['task_id']} | task_type: {info['task_type']} | status: {info['status']}",
                    f"- producer attempt binding: UNKNOWN (no lineage member reports result_commit == {sha})",
                    f"- claimed agent: {info['claimed_agent']} | claim_source: {info['claim_source']} | build_commit: {info['build_commit']}",
                    f"- attempt: {info['attempt']} | dispatch channel: {info['channel']}",
                    f"- dispatched_at: {info['dispatched_at']} | result_at: {info['result_at']}",
                    f"- artifact HEAD (result_commit): {info['artifact_head']}",
                ]
                event_lines = info["event_lines"]
                producer_family_str = info["family"]
            else:
                producer_header = [
                    "### Producer receipt",
                    f"- producer attempt binding: UNKNOWN (no lineage member reports result_commit == {sha})",
                    "- task: (not recorded) | task_type: (not recorded) | status: (not recorded)",
                    "- claimed agent: (not recorded) | claim_source: (not recorded) | build_commit: (not recorded)",
                    "- attempt: (not recorded) | dispatch channel: (not recorded)",
                    "- dispatched_at: (not recorded) | result_at: (not recorded)",
                    "- artifact HEAD (result_commit): (not recorded)",
                ]
                producer_family_str = "(not recorded)"

    reviewer_family = (
        provider_family(rev_agent) if rev_agent != "(not recorded)" else provider_family(PROVIDER_NAME)
    )
    if (producer_family_str
            and not producer_family_str.startswith("UNKNOWN")
            and producer_family_str != "(not recorded)"):
        if producer_family_str != reviewer_family:
            family_line = f"- producer family {producer_family_str} != reviewer family {reviewer_family}"
        else:
            family_line = f"- producer family {producer_family_str} == reviewer family {reviewer_family} (SAME FAMILY)"
    else:
        family_line = (f"- producer family {producer_family_str or '(not recorded)'} "
                       f"vs reviewer family {reviewer_family} (unverified)")
    family_header = ["### Family", family_line]

    provenance_lines = _assemble_provenance_budget(
        producer_header, event_lines, review_header, family_header)
    return provenance_lines, unique_producer_row, producer_ambiguous


def _build_prior_findings_lines(conn, live: TaskRequest, lineage_rows: list) -> list[str]:
    """Every earlier VERDICT finding in this lineage, one line each with its
    review task id and comment id. Read strictly from tasks.db (no GitHub call)."""
    review_rows = [
        row for row in lineage_rows
        if row["task_id"] != live.task_id
        and row["task_type"] == "review"
        and row["verdict"]
    ]
    review_rows.sort(
        key=lambda r: (r["result_posted_at"] or r["created_at"] or 0.0,
                       r["created_at"] or 0.0, r["task_id"])
    )
    items: list[str] = []
    for row in review_rows:
        try:
            raw_findings = json.loads(row["findings"]) if row["findings"] else []
        except ValueError:
            raw_findings = []
        if not isinstance(raw_findings, list) or not raw_findings:
            continue
        ctx = _safe_json_dict(row["context"])
        cid = ctx.get("chatgpt_reply_comment_id")
        if not isinstance(cid, int) or isinstance(cid, bool):
            ev_row = conn.execute(
                "SELECT fields FROM task_exec_events WHERE task_id=? AND event=? "
                "ORDER BY event_id DESC LIMIT 1",
                (row["task_id"], REVIEW_REPLY_ACCEPTED_EVENT),
            ).fetchone()
            if ev_row is not None:
                ev_cid = _safe_json_dict(ev_row["fields"]).get("reply_comment_id")
                if isinstance(ev_cid, int) and not isinstance(ev_cid, bool):
                    cid = ev_cid
        if not isinstance(cid, int) or isinstance(cid, bool):
            adopted = ctx.get("chatgpt_sibling_reply_adopted")
            if isinstance(adopted, dict) and isinstance(adopted.get("comment_id"), int):
                cid = adopted["comment_id"]
        cid_str = str(cid) if isinstance(cid, int) and not isinstance(cid, bool) else "(not recorded)"

        for entry in raw_findings:
            if isinstance(entry, dict):
                text = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            else:
                text = str(entry or "")
            for raw_line in text.splitlines():
                clean = " ".join(raw_line.strip().split())
                if not clean or clean.startswith("```"):
                    continue
                if clean.startswith(("- ", "* ")):
                    clean = clean[2:].strip()
                if not clean:
                    continue
                if len(clean) > 240:
                    clean = clean[:237] + "..."
                items.append(
                    f"- [{row['task_id']} | comment={cid_str}] {clean} "
                    f"-> answer: [closed / still open / regressed]"
                )
    return items


def _build_checklist_lines(unique_producer_row, *, ambiguous: bool = False) -> list[str]:
    if ambiguous:
        return [
            "(implementer reported none) — producer is ambiguous (see Provenance); "
            "treat missing unambiguous CLASS-SWEEP / RT1..RT6 evidence as a finding prompt."
        ]
    if unique_producer_row is None:
        return []
    return _extract_checklist_lines(unique_producer_row["summary"] or "")


def _acceptance_verbatim(live: TaskRequest, lineage: _Lineage) -> str:
    for candidate in (live, lineage.nearest, lineage.root):
        if candidate is None or not isinstance(candidate.context, dict):
            continue
        raw = candidate.context.get("acceptance_verbatim")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()[:_TEXT_CAP]
    return ""


def _request_body(queue, task, task_repo, pr_number, sha, pull, files, thread, producer, now):
    with closing(queue._connect()) as conn:
        conn.execute("BEGIN")
        live_row = conn.execute(
            "SELECT * FROM tasks WHERE task_id=?", (task.task_id,)).fetchone()
        live = TaskQueue._task_from_row(live_row)
        lineage = _lineage(conn, live)
        parsed = gate._project_rows(conn, live.project)
        evidence = _lineage_evidence(conn, live, parsed)
        lineage_rows = _lineage_member_rows(conn, live, parsed, evidence)
        provenance_lines, unique_producer_row, producer_ambiguous = _build_provenance_lines(
            conn, live_row, live, sha, lineage, lineage_rows)
        prior_findings_lines = _build_prior_findings_lines(conn, live, lineage_rows)
        check_list_lines = _build_checklist_lines(
            unique_producer_row, ambiguous=producer_ambiguous)

    acceptance = (lineage.root.description if lineage.root else "")[:_TEXT_CAP]
    verbatim = _acceptance_verbatim(live, lineage)
    correction = _correction_lines(queue, lineage, sha)
    coordinator = _coordinator_scope(task)
    issue = _issue_link(task, task_repo)
    base = pull["base"]["sha"]
    template = build_request_comment(
        rid=_SLOT, project=task.project or "", task_id=task.task_id, pr_number=pr_number,
        pr_url=pull.get("html_url") or f"https://github.com/{task_repo}/pull/{pr_number}",
        head_sha=sha, base_sha=base, issue_link=issue, acceptance=acceptance,
        root_task_id=lineage.root.task_id if lineage.root else "", correction=correction,
        coordinator_scope=coordinator, files=files,
        suite_counts=suite_count_lines(pull.get("body") or ""),
        provenance=provenance_lines, acceptance_verbatim=verbatim,
        prior_findings=prior_findings_lines, check_list=check_list_lines)
    artifact = _artifact_snapshot(task, sha)
    description = (task.description or "").strip()
    explicit = None if _generic_review(task) else description
    scope = dict(sha=sha, pr_number=pr_number, repo=task_repo, base_sha=base,
                 kind=artifact["kind"], scope=artifact["scope"], issue_link=issue,
                 root_known=bool(evidence and lineage.root and acceptance.strip()
                                 and lineage.root.task_id == evidence["root"]),
                 coordinator=explicit,
                 acceptance_digest=_digest(_canonical([acceptance.strip(), correction[1:], explicit])))
    return _seal(dict(task_id=task.task_id, sha=sha, pr_number=pr_number, repo=task_repo,
                      kind=artifact["kind"], scope=artifact["scope"], base_sha=base,
                      thread=thread, producer=producer, project=task.project or "",
                      requested_at=now, deadline_at=now + timeout_seconds(),
                      lineage=evidence, semantic_scope=scope), template)


def _observed(row, thread):
    carrier = thread
    if "issue_url" in row:
        match = re.fullmatch(r"https://api.github.com/repos/([^/]+/[^/]+)/issues/(\d+)",
                             str(row["issue_url"]))
        carrier = dict(repo=match[1], number=int(match[2])) if match else None
    return dict(thread=carrier, request_comment_id=row.get("id"),
                request_url=row.get("html_url") or "", author=_author(row),
                created_at=_created_epoch(row), updated_at=_updated(row),
                first_line=_first_line(row), body_digest=_digest(row.get("body") or ""))


def _updated(row):
    return _created_epoch({"created_at": row.get("updated_at")})


def _verified(request, observed):
    created = observed["created_at"]
    return (_valid_request(request) and observed["thread"] == request["thread"]
            and type(observed["request_comment_id"]) is int
            and observed["request_comment_id"] > 0
            and observed["first_line"] == request["body"].split("\n", 1)[0]
            and observed["body_digest"] == request["body_digest"]
            and observed["author"] == request["producer"]
            and created is not None and created == observed["updated_at"]
            and request["requested_at"] - _MARKER_SKEW_S <= created <= request["deadline_at"])


def _projection(request, binding):
    return {"chatgpt_thread": binding["thread"],
            "chatgpt_request_comment_id": binding["request_comment_id"],
            "chatgpt_request_url": binding["request_url"],
            "chatgpt_requested_at": request["requested_at"],
            "chatgpt_base_sha": request["base_sha"],
            "chatgpt_request_producer": binding["author"], "repo": request["repo"]}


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
    task_repo = _github._repo_slug(_resolve_task_repo(task, repo, state_path))
    if not task_repo:
        return _end(queue, task, "needs_human", "chatgpt_review_repo_unresolved",
                    "review repo could not be resolved")
    thread, refusal = request_thread(task_repo, pr_number)
    if thread is None:  # only if the env changed between the probe and the claim
        return _end(queue, task, "needs_human", "chatgpt_review_carrier_refused", refusal)

    artifact, request, binding = queue.review_request_state(task.task_id, sha)
    if request:
        thread = request["thread"]["repo"], request["thread"]["number"]
    pull = None if request else gh.pull(task_repo, pr_number)
    files = gh.pull_files(task_repo, pr_number) if pull else None
    base_sha = ((pull or {}).get("base") or {}).get("sha") or ""
    if not request and (pull is None or files is None or not _SHA_RE.fullmatch(str(base_sha))):
        # Nothing was posted yet; GitHub being unreadable is not a verdict.
        queue.patch_context(task.task_id, {"push_not_before": now + 60})
        queue.requeue(task.task_id)
        return ChatGPTOutcome(task.task_id, "github_unavailable", "PR read failed; retry in 60s")
    task.context["repo"] = task_repo
    thread_repo, thread_number = _github._repo_slug(thread[0]), thread[1]
    carrier = dict(repo=thread_repo, number=thread_number)
    attempt = (queue.get_dispatch_attempt(task.task_id)[0] or 0) + 1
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
    producer = request["producer"] if request else gh.viewer_login()
    existing_thread = gh.comments(thread_repo, thread_number) if producer else None
    if request:
        return _recover(queue, task, request, binding, gh, attempt)
    context = task.context
    if artifact and isinstance(context.get("chatgpt_request_comment_id"), int):
        return ChatGPTOutcome(task.task_id, "request_adopted", "legacy request")
    pending = context.get("chatgpt_request_pending_sha") == sha
    if existing_thread is None and not pending:
        # Cannot tell whether a request is already there: post nothing.
        retry_on_sqlite_lock(queue.patch_context, task.task_id, {"push_not_before": now + 60})
        retry_on_sqlite_lock(queue.requeue, task.task_id, reason="request_thread_unreadable")
        return ChatGPTOutcome(task.task_id, "github_unavailable",
                              ("request thread read failed" if producer
                               else "request producer login unreadable") + "; retry in 60s")
    identity = RequestIdentity(project=task.project or "", task_id=task.task_id,
                               pr_number=pr_number, sha=sha, base_sha=base_sha,
                               producer=str(producer))
    existing, unknown = (None, "") if pending else _find_request(existing_thread, identity)
    if unknown:
        # Ours by every field but one: neither adopted nor posted over.
        return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown",
                    unknown)
    if existing is not None:
        requested_at = _created_epoch(existing)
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
    if pending:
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
    if artifact:
        return ChatGPTOutcome(task.task_id, "request_unconfirmed", "legacy request")
    # #1010: the intent is committed before the post, so a request whose state
    # write is lost afterwards can still be found by the reconciler. No intent
    # recorded, nothing posted.
    # The transaction elects the only initial poster for this task and sha.
    try:
        request = _request_body(queue, task, task_repo, pr_number, sha, pull, files,
                                carrier, producer, now)
        outcome, request = retry_on_sqlite_lock(
            queue.freeze_review_request, task.task_id, request=request, attempt=attempt,
            event=REVIEW_REQUEST_FROZEN_EVENT,
            sha=sha, artifact=_artifact_snapshot(task, sha), at=now, extra={
                "chatgpt_request_pending_at": now,
                "chatgpt_request_pending_sha": sha,
                "chatgpt_request_pending_thread": {"repo": _github._repo_slug(thread_repo),
                                                   "number": thread_number},
                "chatgpt_request_pending_base": base_sha,
                "chatgpt_request_pending_producer": identity.producer,
            })
    except StaleDispatch as exc:
        return ChatGPTOutcome(task.task_id, "request_orphaned", str(exc))
    except RequestBindingConflict as exc:
        return _end(queue, task, "needs_human", "chatgpt_review_request_binding_conflict", str(exc))
    except Exception as exc:
        logger.exception("chatgpt_review: request intent unrecorded for %s", task.task_id)
        if is_sqlite_locked_error(exc):
            retry_on_sqlite_lock(queue.requeue, task.task_id, reason="request_intent_locked")
            return ChatGPTOutcome(task.task_id, "request_intent_locked", str(exc)[:200])
        return _end(queue, task, "failed", "chatgpt_review_request_intent_failed",
                    str(exc)[:200])
    if outcome == "legacy":
        return ChatGPTOutcome(task.task_id, "request_unconfirmed", "legacy request")
    if outcome == "existing":
        return _recover(queue, task, request, queue.review_request_state(task.task_id, sha)[2],
                        gh, attempt)
    posted = gh.post_comment(thread_repo, thread_number, request["body"])
    if posted is None:
        return _recover(queue, task, request, {}, gh, attempt, via="readback")
    return _bind(queue, task, request, posted, carrier, attempt, "post")


def _recover(queue, task, request, binding, gh, attempt, via="recover"):
    thread = request["thread"]
    rows = gh.comments(thread["repo"], thread["number"])
    identity = RequestIdentity(**{k: request[k] for k in RequestIdentity.__annotations__})
    if rows is None:
        return ChatGPTOutcome(task.task_id, "request_unconfirmed", "thread read unavailable")
    if binding:
        rows = [r for r in rows if r.get("id") == binding["request_comment_id"]]
    posted, unknown = _find_request(rows, identity, request["requested_at"], request)
    if unknown:
        return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown", unknown)
    if not posted:
        return ChatGPTOutcome(task.task_id, "request_unconfirmed", "request not on the thread yet")
    return _bind(queue, task, request, posted, thread, attempt, via)


def _bind(queue, task, request, posted, carrier, attempt, via):
    try:
        retry_on_sqlite_lock(queue.bind_review_request, task.task_id, sha=request["sha"],
                             row=_observed(posted, carrier), attempt=attempt, via=via)
    except StaleDispatch as exc:
        url = posted.get("html_url") or str(exc)
        _notice(queue, task.task_id, "chatgpt_review_request_orphaned", url)
        return ChatGPTOutcome(task.task_id, "request_orphaned", url)
    except RequestBindingConflict as exc:
        return _end(queue, task, "needs_human", "chatgpt_review_request_binding_conflict", str(exc))
    except Exception as exc:
        return ChatGPTOutcome(task.task_id, "request_state_unrecorded", str(exc)[:200])
    now = request["requested_at"]
    try:
        retry_on_sqlite_lock(queue.set_push_at, task.task_id, ts=now,
                             pane_id=f"chatgpt:{posted['id']}")
    except Exception:
        logger.exception("chatgpt_review: set_push_at failed for %s", task.task_id)
    return ChatGPTOutcome(task.task_id, "request_adopted" if via == "recover" else "dispatched",
                          posted.get("html_url") or "")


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
                  not_before: Optional[float] = None, expected=None) -> tuple[Optional[dict], str]:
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
        crew, task_id, pr, sha, base, _ = header.groups()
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
        if expected and not _verified(expected, _observed(row, expected["thread"])):
            return None, f"request {link} differs from frozen request"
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
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo else None
    except (ValueError, OSError, OverflowError):
        return None


@dataclass(frozen=True)
class ReviewRead:
    request: dict
    binding: dict
    thread: dict
    comments: list
    attempt: int


def _original_problem(read):
    binding = read.binding
    row = next((r for r in read.comments if r.get("id") == binding["request_comment_id"]), None)
    if row is None:
        return "missing"
    observed = _observed(row, read.thread)
    if observed["updated_at"] is None or observed["created_at"] is None:
        return "request edit state unknown"
    if (binding["rid"] != read.request["rid"] or read.thread != read.request["thread"]
            or not _verified(read.request, observed)
            or any(binding[k] != observed[k] for k in observed if k != "request_url")):
        return "altered"
    return ""


def _unedited(row):
    return _created_epoch(row) is not None and _updated(row) == _created_epoch(row)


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
    attempt = queue.get_dispatch_attempt(task.task_id)[0]
    artifact, request, binding = queue.review_request_state(task.task_id, sha)
    pending = context.get("chatgpt_request_pending_sha") == sha
    previous_sha = context.get("chatgpt_request_pending_sha")
    if previous_sha and previous_sha != sha and not artifact:
        request_id = None
    if (pr_number and not binding and (request or not isinstance(request_id, int))
            and now - queue.get_dispatched_at(task.task_id) < dispatch_grace_seconds()):
        return ChatGPTOutcome(task.task_id, "still_waiting", "dispatch in progress")
    if request:
        if not binding:
            if context.get("chatgpt_request_pending_thread") != request["thread"]:
                return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown",
                            "pending carrier differs from frozen request")
            result = _recover(queue, task, request, binding, gh, attempt)
            if result.action == "request_adopted":
                queue.patch_context(task.task_id, {"chatgpt_request_adopted_at": now})
                _, _, binding = queue.review_request_state(task.task_id, sha)
            elif result.action == "request_unconfirmed":
                if result.detail == "thread read unavailable" and now <= request["deadline_at"]:
                    return ChatGPTOutcome(task.task_id, "still_waiting", result.detail)
                return _end(queue, task, "needs_human", "chatgpt_review_state_missing",
                            "dispatched review has no recorded request thread/comment")
            else:
                return result
        thread, request_id = binding["thread"], binding["request_comment_id"]
        requested_at, deadline = request["requested_at"], request["deadline_at"]
    else:
        if not isinstance(request_id, int) and pending:
            adopted, hold, unknown = _adopt_pending_request(queue, task, context, pr_number, sha, gh, now)
            if unknown:
                return _end(queue, task, "needs_human", "chatgpt_review_request_identity_unknown", unknown)
            if hold:
                return ChatGPTOutcome(task.task_id, "still_waiting", hold)
            if adopted:
                context = {**context, **adopted}
                thread, request_id = context["chatgpt_thread"], context["chatgpt_request_comment_id"]
        if not isinstance(request_id, int) and not pending and pr_number:
            carrier, _ = request_thread(context.get("repo"), pr_number)
            if carrier:
                rows = gh.comments(*carrier)
                if rows is None:
                    return ChatGPTOutcome(task.task_id, "still_waiting", "thread read unavailable")
                for original in rows:
                    header = _REQUEST_HEADER_RE.fullmatch(_first_line(original))
                    if (header and header.groups()[:4] == (task.project, task.task_id, str(pr_number), sha)
                            and _author(original) == gh.viewer_login()):
                        thread = dict(repo=carrier[0], number=carrier[1])
                        request_id = original["id"]
                        context = dict(context, chatgpt_requested_at=_created_epoch(original))
                        break
        requested_at = context.get("chatgpt_requested_at")
        if requested_at is None and pending:
            requested_at = context.get("chatgpt_request_pending_at")
        if (artifact or isinstance(request_id, int)) and (
                type(requested_at) not in (int, float) or not math.isfinite(requested_at)):
            return _end(queue, task, "needs_human", "chatgpt_review_legacy_deadline_unknown",
                        "legacy request has no known deadline")
        if artifact and not isinstance(request_id, int):
            if now > requested_at + timeout_seconds():
                return _end(queue, task, "timed_out", "chatgpt_review_timed_out",
                            "legacy request expired without an answer")
            return ChatGPTOutcome(task.task_id, "still_waiting", "legacy request not visible")
        if (not isinstance(thread, dict) or not thread.get("repo") or not thread.get("number")
                or not isinstance(request_id, int) or pr_number is None):
            return _end(queue, task, "needs_human", "chatgpt_review_state_missing",
                        "dispatched review has no recorded request thread/comment")
        deadline = requested_at + timeout_seconds()
    timed_out = now > deadline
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
        read = ReviewRead(request, binding, thread, comments, attempt)
        if request:
            hold = _original_problem(read)
            if hold == "altered" or (hold == "missing" and timed_out):
                return _end(queue, task, "needs_human", "chatgpt_review_request_" + hold, hold)
            if hold and not timed_out:
                return ChatGPTOutcome(task.task_id, "still_waiting", hold)
        later = [row for row in comments if isinstance(row, dict)
                 and isinstance(row.get("id"), int) and row["id"] > request_id
                 and (created := _created_epoch(row)) is not None and created <= deadline]
        for row in ([] if hold else later):
            parsed = parse_reply(str(row.get("body") or ""), task_id=task.task_id, sha=sha,
                                 rid=request["rid"] if request else None)
            if parsed.kind == "foreign":
                continue
            link = row.get("html_url") or f"comment {row['id']}"
            if not request:
                return _end(queue, task, "needs_human", "chatgpt_review_legacy_request",
                            f"legacy review {parsed.verdict or parsed.reason} ({link})")
            if not _unedited(row):
                hold = "reply edit state unknown" if _updated(row) is None else "edited review reply"
                break
            if parsed.kind == "rejected":
                return _end(queue, task, "needs_human", "chatgpt_review_reply_rejected",
                            f"{parsed.reason} ({link})")
            if parsed.verdict == "request_changes" and len(parsed.text) < 10:
                return _end(queue, task, "needs_human", "chatgpt_review_reply_rejected",
                            f"request_changes without findings ({link})")
            outcome, hold = _complete_with_reply(
                queue, task, row, parsed, read=read, sha=sha, pr_number=pr_number,
                submit_review_result_fn=submit_review_result_fn, now=now)
            if outcome is not None:
                return outcome
            break
        if request and not hold:
            with closing(queue._connect()) as conn:
                conn.execute("BEGIN")
                adopted, legacy = _adoptable_sibling_reply(conn, task, read)
            if legacy and not adopted:
                return _end(queue, task, "needs_human", "chatgpt_review_sibling_legacy", legacy)
            if adopted is not None:
                outcome, hold = _complete_with_reply(
                    queue, task, adopted.row, adopted.parsed, sha=sha, pr_number=pr_number,
                    submit_review_result_fn=submit_review_result_fn, now=now, adopted=adopted, read=read)
                if outcome is not None:
                    return outcome
    if (request and not timed_out and comments is not None and not hold
            and now - requested_at >= repost_seconds()
            and "chatgpt_reposted_at" not in context):
        _repost_request(request, queue, task, context, thread, pr_number, sha, gh, now)
    if timed_out:
        return _end(queue, task, "timed_out", "chatgpt_review_timed_out",
                    f"no accepted reply within {int(deadline - requested_at)}s"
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
    scope = {key: context.get(key) for key in (
        "issue", "issue_number", "pr_number", "design_binding", "scope_anchors",
        "artifact_path", "scope", "artifact_scope")}
    scope["repo"] = _github._repo_slug(context.get("repo"))
    return json.loads(json.dumps({
        "task_id": task.task_id, "sha": sha, "task_type": task.task_type,
        "branch": task.branch, "pr_number": _pinned(task)[0],
        "kind": context.get("artifact_kind", context.get("reviewed_artifact_kind", "commit")),
        "scope": scope,
        "description": task.description,
    }))


def _acceptance_binder(task_id: str, *, sha: str, pr_number: int, frozen: dict,
                       verdict: Optional[str], reply: dict, read, adopted):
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
                "pr_number, dispatch_attempt, dispatch_channel FROM tasks WHERE task_id=?",
                (task_id,)).fetchone()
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
            _, request, binding = TaskQueue._review_state_on(conn, task_id, sha)
            if (request != read.request or binding != read.binding or not binding
                    or request["thread"] != read.thread or _original_problem(read)
                    or request["project"] != live.project
                    or any(context.get(k) != v for k, v in _projection(request, binding).items())
                    or _issue_link(live, request["repo"]) != request["semantic_scope"]["issue_link"]
                    or row["dispatch_channel"] != DISPATCH_CHANNEL
                    or row["dispatch_attempt"] != read.attempt):
                raise AcceptanceBindingError("original request or projection changed")
            if (reply not in read.comments or not _unedited(reply)
                    or _observed(reply, read.thread)["thread"] != read.thread
                    or _created_epoch(reply) > request["deadline_at"]
                    or _consumed(conn, reply["id"])):
                raise AcceptanceBindingError("reply unavailable or consumed")
            if adopted:
                candidate, _ = _adoptable_sibling_reply(conn, live, read)
                if candidate != adopted or candidate.parsed.verdict != verdict:
                    raise AcceptanceBindingError("sibling evidence changed")
                TaskQueue._append_exec_event_on(conn, task_id, SIBLING_ADOPTED_EVENT,
                                               at, **adopted.provenance())
            elif (reply["id"] <= binding["request_comment_id"]
                  or parse_reply(reply["body"], task_id=task_id, sha=sha,
                                 rid=request["rid"]).verdict != verdict):
                raise AcceptanceBindingError("reply does not answer this request")
            TaskQueue._append_exec_event_on(
                conn, task_id, REVIEW_REPLY_ACCEPTED_EVENT, at, artifact=frozen, sha=sha,
                pr_number=pr_number, verdict=verdict, reply_comment_id=reply["id"],
                reply_url=reply.get("html_url") or "", rid=request["rid"], thread=read.thread,
                request_comment_id=binding["request_comment_id"],
                via=adopted.via if adopted else "direct",
                sibling_task_id=adopted.sibling_task_id if adopted else None,
                disposition_comment_id=adopted.disposition_comment_id if adopted else None)
        except AcceptanceBindingError:
            raise
        except Exception as exc:
            raise AcceptanceBindingError(
                f"evidence write failed: {type(exc).__name__}: {exc}") from exc
    return bind


def _complete_with_reply(
    queue: TaskQueue, task: TaskRequest, row: dict, parsed: ReplyParse, *, sha: str,
    pr_number: int, submit_review_result_fn, now: float,
    read: ReviewRead, adopted: Optional["SiblingReply"] = None,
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
    link = row.get("html_url") or f"comment {row['id']}"
    result = review_result(parsed, task_id=task.task_id, sha=sha, pr_number=pr_number)
    if submit_review_result_fn is None:
        return None, "result handler unavailable"
    patch = {"reviewed_artifact_kind": snapshot["kind"],
             "reviewed_design_binding": snapshot["scope"].get("design_binding"),
             "chatgpt_reply_comment_id": row["id"], "chatgpt_reply_url": row.get("html_url") or "",
             "chatgpt_review_verdict": result.verdict, "chatgpt_ended_at": now}
    if adopted is not None:
        patch["chatgpt_sibling_reply_adopted"] = adopted.provenance()
    bind = _acceptance_binder(task.task_id, sha=sha, pr_number=pr_number, frozen=frozen,
                              verdict=result.verdict, reply=row, read=read, adopted=adopted)

    # The server can dispatch the fix before submit returns. Bind both the
    # acceptance evidence and the reply provenance to the verdict transaction,
    # including when STOP defers the cascade.
    def bind_reply(conn, result_gate, at):
        bind(conn, result_gate, at)
        queue.patch_context_in_txn(conn, task.task_id, patch)

    try:
        acknowledgement = submit_review_result_fn(task.task_id, result, before_commit=bind_reply)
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
    if adopted is not None:
        logger.info("chatgpt_review: %s adopted %s reply %s from sibling %s via %s",
                    task.task_id, result.verdict, link, adopted.sibling_task_id, adopted.via)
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
    disposition: Optional[dict] = None
    original: Optional[dict] = None
    binding: Optional[dict] = None

    def provenance(self):
        return dict(comment_id=self.row["id"], comment_url=self.row.get("html_url") or "",
                    sibling_task_id=self.sibling_task_id,
                    sibling_result_posted_at=self.sibling_result_posted_at,
                    reply_created_at=_created_epoch(self.row), verdict=self.parsed.verdict,
                    via=self.via, disposition_comment_id=self.disposition_comment_id)


def _consumed(conn, comment_id):
    # GitHub issue comment ids are global. Older adoptions recorded comment_id.
    return conn.execute(
        "SELECT 1 FROM task_exec_events WHERE (event=? AND json_extract(fields, "
        "'$.reply_comment_id')=?) OR (event=? AND json_extract(fields,'$.comment_id')=?) LIMIT 1",
        (REVIEW_REPLY_ACCEPTED_EVENT, comment_id, SIBLING_ADOPTED_EVENT, comment_id)
    ).fetchone() is not None


def _first_line(row: dict) -> str:
    lines = str(row.get("body") or "").strip().splitlines()
    return lines[0].strip() if lines else ""


def _dispositions(task, read):
    """An invalid pointer disqualifies its target even for implicit adoption."""
    pointers = {}
    request = read.request
    for row in read.comments:
        first = _first_line(row)
        if not first.startswith(DISPOSITION_PREFIX) or f"task={task.task_id}" not in first.split():
            continue
        targets = _DUPLICATE_OF_RE.findall(row["body"])
        header = _DISPOSITION_HEADER_RE.fullmatch(first)
        valid = (header and header.groups() == (task.task_id, request["sha"], request["rid"])
                 and len(targets) == 1 and _unedited(row)
                 and _author(row) == read.binding["author"]
                 and _observed(row, read.thread)["thread"] == read.thread
                 and type(row.get("id")) is int and row["id"] > read.binding["request_comment_id"]
                 and _created_epoch(row) <= request["deadline_at"])
        for target in targets:
            pointers[target] = row if valid and target not in pointers else None
    return pointers


def _adoptable_sibling_reply(conn, task, read):
    """Select from the same thread snapshot both before submit and under its write lock."""
    request = read.request
    sha, pr = request["sha"], request["pr_number"]
    scope = request["semantic_scope"]
    if not request["lineage"] or scope["coordinator"] == "" or not scope["root_known"]:
        return None, ""
    replies = [(r, m[1]) for r in read.comments
               if (m := _HEADER_RE.fullmatch(_first_line(r))) and m[2] == sha
               and m[1] != task.task_id and type(r.get("id")) is int
               and _unedited(r) and _created_epoch(r) <= request["deadline_at"]]
    if not replies:
        return None, ""
    parsed = gate._project_rows(conn, task.project)
    evidence = _lineage_evidence(conn, task, parsed)
    if evidence != request["lineage"]:
        return None, ""
    by_id = {r["task_id"]: (r, ctx) for r, ctx, *_ in parsed}
    siblings, standing = {}, 0
    for row in conn.execute("SELECT * FROM tasks WHERE project=? AND task_type='review' "
                            "AND result_posted_at IS NOT NULL AND task_id<>?",
                            (task.project, task.task_id)):
        name = row["task_id"]
        if (row["status"] not in TERMINAL_TASK_STATUSES
                or gate._parsed_root(by_id, name) != evidence["root"]):
            continue
        sibling = TaskQueue._task_from_row(row)
        if _pinned(sibling) != (pr, sha):
            continue
        posted = row["result_posted_at"]
        siblings[name] = sibling, posted
        if sibling.verdict:
            standing = max(standing, posted)
    pointers = _dispositions(task, read)
    eligible, legacy = [], ""
    for row, name in replies:
        if name not in siblings or (name in pointers and not pointers[name]):
            continue
        sibling, posted = siblings[name]
        if _created_epoch(row) <= max(standing, posted) or _consumed(conn, row["id"]):
            continue
        artifact, original, binding = TaskQueue._review_state_on(conn, name, sha)
        if not original:
            if parse_reply(row["body"], task_id=name, sha=sha).kind != "accepted":
                continue
            legacy = row.get("html_url") or f"comment {row['id']}"
            continue
        if (not binding or _canonical(original["semantic_scope"]) != _canonical(scope)
                or original["project"] != task.project or original["thread"] != read.thread
                or not original["lineage"] or original["lineage"]["root"] != evidence["root"]
                or original["lineage"] != _lineage_evidence(conn, sibling, parsed)
                or artifact != _artifact_snapshot(sibling, sha)
                or _original_problem(replace(read, request=original, binding=binding))
                or row["id"] <= binding["request_comment_id"]
                or _observed(row, read.thread)["thread"] != read.thread):
            continue
        reply = parse_reply(row["body"], task_id=name, sha=sha, rid=original["rid"])
        if reply.kind != "accepted" or (reply.verdict == "request_changes" and len(reply.text) < 10):
            continue
        pointer = pointers.get(name)
        eligible.append(SiblingReply(row, reply, name, posted,
                                     "duplicate_of_disposition" if pointer else "sibling_reply",
                                     pointer["id"] if pointer else None, pointer, original, binding))
    return max(eligible, key=lambda r: (r.disposition_comment_id or 0, r.row["id"]),
               default=None), legacy


def _repost_request(request, queue: TaskQueue, task: TaskRequest, context: dict, thread: dict,
                    pr_number: int, sha: str, gh: GhClient, now: float) -> None:
    """Post the request once more on its own thread (#1011).

    A request nobody answers otherwise waits out the whole timeout. Exactly one
    re-post per task: ``chatgpt_reposted_at`` is recorded whether or not the
    post lands, so a failing post never loops. The deadline and the accepted
    reply window stay anchored on the FIRST request. An unreadable or
    non-open PR, or an unreadable head sha, re-posts nothing and records
    nothing; the next poll retries. Drafts, moved heads, and moved bases are
    recorded once as ``chatgpt_repost_skipped``."""
    task_repo = request["repo"]
    if not task_repo:
        return
    pull = gh.pull(task_repo, pr_number)
    if not isinstance(pull, dict) or str(pull.get("state") or "").lower() != "open":
        return
    head_sha = str((pull.get("head") or {}).get("sha") or "")
    if pull.get("draft"):
        detail = "draft"
    elif not _SHA_RE.fullmatch(head_sha):
        return  # head unreadable: no decision, the next poll retries
    elif head_sha.lower() != sha.lower():
        detail = f"PR head moved {sha} -> {head_sha}; not re-posting a stale request"
    elif (pull.get("base") or {}).get("sha") != request["base_sha"]:
        detail = "PR base moved since dispatch"
    else:
        detail = None
    if detail:
        queue.patch_context(task.task_id, {"chatgpt_reposted_at": now,
                                           "chatgpt_repost_skipped": detail})
        _notice(queue, task.task_id, "chatgpt_review_repost_skipped", detail)
        return
    if gh.pull_files(task_repo, pr_number) is None:
        return
    # Reserve the single reminder before network I/O, even if two polls raced.
    with queue._review_write() as conn:
        _, stored, binding = queue._review_state_on(conn, task.task_id, sha)
        row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task.task_id,)).fetchone()
        live = TaskQueue._task_from_row(row)
        if (live.status != "in_progress" or _pinned(live) != (pr_number, sha)
                or stored != request or binding.get("thread") != thread
                or any(live.context.get(k) != v for k, v in _projection(request, binding).items())
                or "chatgpt_reposted_at" in live.context):
            return
        conn.execute("UPDATE tasks SET context=json_set(context,'$.chatgpt_reposted_at',?) "
                     "WHERE task_id=?", (now, task.task_id))
    body = request["body"]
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
