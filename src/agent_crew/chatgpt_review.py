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
_ENV_ALERT_S = "AGENT_CREW_CHATGPT_REVIEW_ALERT_S"
_ENV_DISPATCH_GRACE_S = "AGENT_CREW_CHATGPT_REVIEW_DISPATCH_GRACE_S"
DEFAULT_CARRIER = "intake"
DEFAULT_POLL_SECONDS = 300.0
DEFAULT_TIMEOUT_SECONDS = 43200.0
DEFAULT_REPOST_SECONDS = 10800.0
DEFAULT_ALERT_SECONDS = 3600.0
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


def alert_seconds() -> float:
    """How long an unanswered request waits before emitting one alert (#1261).

    Shorter than the 12 h timeout by default (1 h) and configurable via
    ``AGENT_CREW_CHATGPT_REVIEW_ALERT_S``."""
    return _positive_env(_ENV_ALERT_S, DEFAULT_ALERT_SECONDS)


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

    def pull_reviews(self, repo: str, number: int) -> Optional[list[dict]]:
        out = self._api(["--paginate", f"repos/{_github._repo_slug(repo)}/pulls/{number}/reviews",
                         "--jq", ".[] | {id: .id, state: .state, body: .body, html_url: .html_url, "
                         "submitted_at: .submitted_at, commit_id: .commit_id, user: .user.login}"])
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
_ACCEPTANCE_MAX_CHARS = 32000
_COMMENT_LIMIT = 65536
_TERMINAL_RESULT_STATUSES = frozenset(("completed", "failed", "needs_human", "blocked"))
_PRODUCER_LIFECYCLE_EVENTS = frozenset((
    "claimed", "dispatched", "result", "dispatcher_failed", "requeued", "cancelled",
))
_COMMENT_URL_ID_RE = re.compile(r"(?:#issuecomment-|/comments/)([1-9][0-9]*)\b")
_CHECKLIST_LINE_RE = re.compile(r"(?i)\b(?:CLASS[-_ ]?SWEEP|RT[1-6])\b")
_CHECKLIST_BLOCK_HEAD_RE = re.compile(
    r"(?i)^(?:#{1,6}\s*|\*{1,2})?(?:CLASS[-_ ]?SWEEP|RT[1-6](?:\s*(?:\.\.|-|–|to)\s*RT[1-6])?)\b.*:\s*$"
    r"|^(?:#{1,6}\s+)(?:CLASS[-_ ]?SWEEP|RT[1-6])\b",
)


def _utc_time(ts: object) -> datetime | None:
    if type(ts) not in (int, float) or ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _utc_iso(ts: object) -> str:
    instant = _utc_time(ts)
    if instant is None:
        return "(not recorded)" if ts is None else "(invalid)"
    return instant.strftime("%Y-%m-%dT%H:%M:%SZ")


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
        "- producer family UNKNOWN (not recorded) vs reviewer family UNKNOWN (no actual review claim) (unverified)",
    ]


def build_request_comment(*, rid=None, project: str, task_id: str, pr_number: int, pr_url: str,
                          head_sha: str, base_sha: str, issue_link: str, acceptance: str,
                          files: list, suite_counts: list[str], root_task_id: str = "",
                          correction: Optional[list[str]] = None,
                          coordinator_scope: Optional[tuple[str, str]] = None,
                          provenance: Optional[list[str]] = None,
                          acceptance_verbatim: str = "",
                          prior_findings: Optional[list[str]] = None,
                          check_list: Optional[list[str]] = None,
                          sources: Optional[list[str]] = None,
                          shortened: bool = False) -> str:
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
    # Keep generated headings and both identity slots outside the variable
    # sections. Fit the whole template, accounting for the final sealed RID.
    limit = _COMMENT_LIMIT - (2 * (16 - len(_SLOT)) if rid == _SLOT else 0)
    shortened |= (len(prior_findings or []) > _PRIOR_FINDINGS_MAX_LINES
                   or len(check_list or []) > _CHECKLIST_MAX_LINES)
    fields = {
        "links": f"PR: {pr_url}\nIssue: {issue_link or '(none recorded)'}",
        "diff": "\n".join(_format_diff_stat(files)),
        "explicit": acceptance_verbatim.strip(),
        "scope": (coordinator_scope[1].strip() or "(empty)") if coordinator_scope else "",
        "correction": "\n".join(correction or []),
        "root": acceptance.strip() or "(none recorded)",
        "counts": "\n".join(suite_counts or ["(not found in the PR body)"]),
        "findings": "\n".join(findings_body),
        "checks": "\n".join(checklist_body),
    }
    lines = [
        f"{REQUEST_PREFIX}[crew:{project}] task={task_id} pr=#{pr_number} "
        f"sha={head_sha} base={base_sha}" + (f" req={rid}" if rid else ""),
        "",
        "links",
        "",
        "## Provenance (from crew tasks.db)",
        "\n".join(prov),
        "",
        "## WHAT CHANGED",
        "diff",
        "",
    ]
    if acceptance_verbatim and acceptance_verbatim.strip():
        lines += [
            "### Acceptance criteria (verbatim)",
            "explicit",
            "",
        ]
    if coordinator_scope is not None:
        lines += [f"## Coordinator scope for this review (task {coordinator_scope[0]})",
                  "scope", ""]
    if correction:
        lines += ["## This correction", "correction", ""]
    lines += [
        f"## Root acceptance (lineage root {root_task_id or 'unknown'})",
        "root",
        "",
        ("## Full-suite counts from the PR body (may predate this head)" if correction
         else "## Full-suite counts (from the PR body)"),
        "counts",
        "",
        "## PRIOR FINDINGS (for each item answer: closed / still open / regressed)",
        "findings",
        "",
        "## CHECK LIST (implementer CLASS-SWEEP & RT1..RT6 — try to break each item)",
        "checks",
        "",
        "## ASK",
        "coverage",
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

    def render():
        raw = "\n".join(fields.get(line, line) for line in lines
                        if line != "coverage" or line in fields)
        return "\n".join(line.rstrip() for line in raw.replace("\r\n", "\n").split("\n")).rstrip()

    body = render()
    if not shortened and len(body) <= limit:
        return body
    fallback = (f"tasks.db project={project} review={task_id}: follow ancestry to root description, "
                "context.acceptance_verbatim, same-root review findings and producer summary")
    refs = "; ".join(sources or [fallback])
    if len(refs) > limit // 4:
        refs = fallback
    fields["coverage"] = (
        "- Incomplete coverage. Verify ancestry and reconcile unresolved history before PASS. "
        "Retrieve and reconcile every omitted criterion, finding and checklist "
        "item before PASS. If unavailable, report incomplete coverage and do not approve. "
        f"Sources: {refs}; PR #{pr_number} body and files at {head_sha}. "
        f"Full evidence sha256={_digest(_canonical([fields, prior_findings, check_list]))}"
    )
    # Measure normalized text so discarded trailing whitespace cannot
    # consume the space reserved for recovery instructions.
    for key, value in fields.items():
        fields[key] = "\n".join(line.rstrip() for line in value.split("\n"))
    body = render()
    # Reduce the largest remaining block first. Never slice generated protocol
    # lines or re-interpret supplied text as a marker.
    remaining = [key for key in fields if key != "coverage"]
    while len(body) > limit and remaining:
        key = max(remaining, key=lambda k: len(fields[k]))
        remaining.remove(key)
        value = fields[key]
        room = max(128, len(value) - (len(body) - limit))
        fields[key] = _truncate_text_explicit(value, room, key)
        body = render()
    if len(body) > limit:
        raise RequestBindingConflict("review identity and required instructions exceed comment limit")
    return body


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


@dataclass(frozen=True)
class _Lineage:
    #: the verified canonical root supplying the spec
    root: Optional[TaskRequest] = None
    #: the newest implement ancestor: the change under review
    nearest: Optional[TaskRequest] = None
    #: reviewed_sha of the newest review older than ``nearest``
    prev_reviewed_sha: str = ""


def _historical_task(row) -> tuple[Optional[TaskRequest], str]:
    """Identify a historical row without trusting it (#1261, c7785583182).

    A quarantined or otherwise unreadable root, predecessor or contributor is
    returned as ``(None, reason)``: callers keep its task id and comment id
    and send it down the incomplete-coverage path. Its findings, scope and
    description are never read. The live task keeps the strict read."""
    field = row["quarantine_field"] if "quarantine_field" in row.keys() else None
    if field:
        return None, f"quarantined {field}"
    try:
        return TaskQueue._task_from_row(row), ""
    except (TypeError, ValueError):  # MalformedStoredRow is a ValueError
        return None, "unreadable stored row"


def _clock(value: object) -> Optional[float]:
    """A stored clock usable for ordering, else None. Text is never coerced."""
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _row_order_key(row) -> tuple:
    """Typed, deterministic order for historical rows. A row whose
    ``created_at`` is not a number sorts after every dated row, by task id;
    no timestamp is invented for it."""
    created = row["created_at"]
    if created is None:
        return (0, 0.0, row["task_id"])
    clock = _clock(created)
    return (0, clock, row["task_id"]) if clock is not None else (1, 0.0, row["task_id"])


def _review_order(row) -> tuple[tuple, bool]:
    """Sort key for a prior review and whether its stored clocks are uncertain."""
    posted, created = row["result_posted_at"], row["created_at"]
    uncertain = any(v is not None and _clock(v) is None for v in (posted, created))
    primary = _clock(posted) or _clock(created)
    if primary is None and uncertain:
        return (1, 0.0, 0.0, row["task_id"]), True
    return (0, primary or 0.0, _clock(created) or 0.0, row["task_id"]), uncertain


def _lineage(task: TaskRequest, evidence, rows) -> _Lineage:
    """Only the canonical root supplies the spec. Follow the predecessor
    chain separately for the latest correction and its previous review.
    An unreadable root supplies nothing; an unreadable predecessor ends the
    walk, so no older row is promoted in its place."""
    if not evidence:
        return _Lineage()
    by_id = {row["task_id"]: row for row in rows}
    root_row = by_id.get(evidence["root"])
    root = _historical_task(root_row)[0] if root_row is not None else None
    nearest = None
    current = task.task_id
    while current in evidence["edges"]:
        edge = evidence["edges"][current]
        current = edge.get("prev_task_id") or edge.get("retry_of")
        if current not in by_id:
            break
        parent = _historical_task(by_id[current])[0]
        if parent is None:
            break
        if parent.task_type == "implement" and nearest is None:
            nearest = parent
        elif parent.task_type == "review" and nearest is not None:
            previous = parent.context.get("reviewed_sha")
            if isinstance(previous, str) and previous:
                return _Lineage(root, nearest, previous)
    return _Lineage(root, nearest)


def _truncate_text_explicit(text: str, max_chars: int, label: str) -> str:
    """Bound ``text`` to ``max_chars`` without silent loss: append an explicit
    dropped-character notice and full-text digest whenever truncation occurs."""
    if len(text) <= max_chars:
        return text
    digest = _digest(text)[:16]
    # Reserve room for the truncation notice; converge in at most 2 passes.
    keep = max(0, max_chars - 96)
    for _ in range(3):
        dropped = len(text) - keep
        note = f"\n(... {dropped} char(s) of {label} truncated; full_sha256={digest})"
        if keep + len(note) <= max_chars:
            keep = max_chars - len(note)
            dropped = len(text) - keep
            note = f"\n(... {dropped} char(s) of {label} truncated; full_sha256={digest})"
            if keep + len(note) <= max_chars:
                return text[:keep] + note
        keep = max(0, max_chars - len(note) - 4)
    note = f"(... {len(text)} char(s) of {label} truncated; full_sha256={digest})"
    return note[:max_chars]


def _correction_lines_on(conn, lineage: _Lineage, head_sha: str) -> list[str]:
    """What a fix-round successor changed, read from the caller's ``conn``
    snapshot so correction evidence cannot diverge from Provenance / Lineage.

    ⛔The result is evidence for ``head_sha`` only when it reports that exact
      commit as completed. Anything else is shown as historical/UNBOUND, never
      as current (review of PR #1208: RCA4's stale evidence, one section down).
      Preserves canonical ``TaskQueue.get_result`` (queue.py:9958-9972) status
      and ``RESULT_COMMIT_CONTEXT_KEY`` semantics, and ``submit_result``
      (queue.py:6822-6825) ``result`` vs ``dispatcher_failed`` distinction.
      The dispatch record says who was *sent* the task; nothing stored proves
      which attempt produced the result, so that stays UNKNOWN rather than
      being inferred from requested identities in the context (#1179)."""
    fix = lineage.nearest
    if fix is None or lineage.root is None or fix.task_id == lineage.root.task_id:
        return []
    row = conn.execute(
        "SELECT task_id, status, summary, dispatch_attempt, dispatch_agent, context "
        "FROM tasks WHERE task_id=? AND project=?",
        (fix.task_id, fix.project),
    ).fetchone()
    if row is None:
        attempt, dispatch_agent = None, ""
        has_result = False
        summary = commit = status = ""
    else:
        attempt = row["dispatch_attempt"]
        dispatch_agent = row["dispatch_agent"] or ""
        status = row["status"] or ""
        has_result = status in _TERMINAL_RESULT_STATUSES
        if has_result:
            ctx = _safe_json_dict(row["context"])
            commit = _producer_commit(ctx)
            summary = (row["summary"] or "").strip()
        else:
            commit = ""
            summary = ""
    if not has_result:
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
        end_rows = conn.execute(
            "SELECT event, fields FROM task_exec_events "
            "WHERE task_id=? AND event IN ('result', 'dispatcher_failed') "
            "ORDER BY event_id DESC LIMIT 1",
            (fix.task_id,),
        ).fetchone()
        if end_rows is not None:
            end_event = end_rows["event"]
            end_fields = _safe_json_dict(end_rows["fields"])
            if end_event == "dispatcher_failed":
                binding = ("UNBOUND: the task ended with dispatcher_failed, "
                           "not a completed worker result")
            elif (end_fields.get("status") != "completed"
                  or (end_fields.get("outcome") is not None
                      and end_fields.get("outcome") != "completed")):
                binding = (
                    f"UNBOUND: the result event records "
                    f"status={end_fields.get('status') or '(not recorded)'}, "
                    f"outcome={end_fields.get('outcome') or '(not recorded)'}"
                )
            else:
                binding = "bound: the completed result reports the current head"
        else:
            binding = "bound: the completed result reports the current head"
    return [
        f"- task: {fix.task_id}",
        f"- recorded dispatch: attempt {attempt if attempt is not None else 'UNKNOWN'}, "
        f"agent {dispatch_agent or 'UNKNOWN'}",
        "- result-producing attempt/agent: UNKNOWN (not recorded with the result)",
        f"- result: status {(status if has_result else '') or 'UNKNOWN'}, "
        f"commit {commit or '(none reported)'}",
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
        summary or "(no result summary recorded)",
    ]


def _correction_lines(queue: TaskQueue, lineage: _Lineage, head_sha: str) -> list[str]:
    """Read-only wrapper for callers outside ``_request_body``'s transaction."""
    with closing(queue._connect()) as conn:
        conn.execute("BEGIN")
        return _correction_lines_on(conn, lineage, head_sha)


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
        return task.task_id, _truncate_text_explicit(
            description, _ACCEPTANCE_MAX_CHARS, "coordinator scope")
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
    if len(body) > _COMMENT_LIMIT:
        raise RequestBindingConflict("sealed review request exceeds comment limit")
    return dict(identity, payload_digest=payload_digest, identity_digest=digest,
                rid=rid, body=body, body_digest=_digest(body))


def _valid_request(request):
    lines = request["body"].split("\n")
    rid = request["rid"]
    if (len(request["body"]) > _COMMENT_LIMIT or len(lines) < 5
            or lines[-4] != reply_header(request["task_id"], request["sha"], rid)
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
    if any(edge.get("external_operation_id") and edge["external_operation_id"] != intents.get(node)
           for node, edge in edges.items()):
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


def _clean_agent(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _producer_commit(ctx: dict) -> str:
    """Authoritative result commit only (queue.py:9971); never fall back to head_sha."""
    raw = ctx.get(RESULT_COMMIT_CONTEXT_KEY)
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
    other_lifecycle: list[dict] = []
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
            other_lifecycle.append(ev)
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
        "other_lifecycle": other_lifecycle,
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
        extras: list[str] = []
        if fields.get("agent"):
            extras.append(f"agent={fields['agent']}")
        if fields.get("attempt") is not None:
            extras.append(f"attempt={fields['attempt']}")
        suffix = (" " + " ".join(extras)) if extras else ""
        return f"- {tag}event result: {iso} status={status} outcome={outcome}{suffix}"
    extras = []
    if fields.get("status"):
        extras.append(f"status={fields['status']}")
    if fields.get("outcome"):
        extras.append(f"outcome={fields['outcome']}")
    if fields.get("reason"):
        extras.append(f"reason={fields['reason']}")
    suffix = (" " + " ".join(extras)) if extras else ""
    return f"- {tag}event {name}: {iso}{suffix}"


def _lineage_member_rows(conn, live: TaskRequest, parsed, evidence) -> list:
    """Discover diagnostic rows only. Never cross a sibling into its other parents."""
    parents = {row["task_id"]: links - {row["task_id"]} for row, _, links, _ in parsed}
    children = {}
    for node, links in parents.items():
        for parent in links & parents.keys():
            children.setdefault(parent, set()).add(node)

    def reachable(start, graph, blocked=()):
        seen = set()
        todo = list(start)
        while todo:
            node = todo.pop()
            if node not in seen and node in parents and node not in blocked:
                seen.add(node)
                todo.extend(graph.get(node, ()))
        return seen

    ancestors = reachable([live.task_id], parents) - {live.task_id}
    if not ancestors:
        return []
    roots = {evidence["root"]} if evidence else ancestors
    descendants = reachable([live.task_id], children, ancestors)
    discovered = reachable(roots, children) - descendants
    if not discovered:
        return []
    placeholders = ",".join("?" for _ in discovered)
    rows = conn.execute(
        f"SELECT * FROM tasks WHERE project=? AND task_id IN ({placeholders})",
        (live.project, *sorted(discovered)),
    ).fetchall()
    return sorted(rows, key=_row_order_key)


def _provenance_section_bytes(lines: list[str]) -> int:
    text = "\n".join(["## Provenance (from crew tasks.db)", *lines])
    return len(text.encode("utf-8"))


def _event_truncation_note(dropped_total: int, dropped_unmatched: int) -> list[str]:
    if dropped_total <= 0:
        return []
    if dropped_unmatched > 0:
        return [
            f"- (... {dropped_total} event(s) truncated, including "
            f"{dropped_unmatched} unmatched result event(s), to stay under 1.5 KB)"
        ]
    return [f"- (... {dropped_total} event(s) truncated to stay under 1.5 KB)"]


def _fit_provenance_events(
    producer_header: list[str],
    event_lines: list[str],
    review_header: list[str],
    family_header: list[str],
) -> Optional[list[str]]:
    """Fit ``producer_header + event_lines + review_header + family_header``
    within ``_PROVENANCE_MAX_BYTES``, returning ``None`` if even the headers
    alone do not fit."""
    base = [*producer_header, *review_header, *family_header]
    if _provenance_section_bytes(base) > _PROVENANCE_MAX_BYTES:
        return None
    if not event_lines:
        return base
    full = [*producer_header, *event_lines, *review_header, *family_header]
    if _provenance_section_bytes(full) <= _PROVENANCE_MAX_BYTES:
        return full

    unmatched = [line for line in event_lines if "unmatched result event:" in line]
    routine = [line for line in event_lines if "unmatched result event:" not in line]
    prioritized = unmatched + routine
    unmatched_ids = {id(line) for line in unmatched}
    kept: list[str] = []
    for idx in range(len(prioritized)):
        candidate = prioritized[:idx + 1]
        dropped_lines = prioritized[idx + 1:]
        dropped_unmatched = sum(1 for line in dropped_lines if id(line) in unmatched_ids)
        note = _event_truncation_note(len(dropped_lines), dropped_unmatched)
        trial = [*producer_header, *candidate, *note, *review_header, *family_header]
        if _provenance_section_bytes(trial) <= _PROVENANCE_MAX_BYTES:
            kept = candidate
        else:
            break
    dropped_lines = prioritized[len(kept):]
    dropped_unmatched = sum(1 for line in dropped_lines if id(line) in unmatched_ids)
    note = _event_truncation_note(len(dropped_lines), dropped_unmatched)
    kept_ids = {id(line) for line in kept}
    ordered_kept = [line for line in event_lines if id(line) in kept_ids]
    final = [*producer_header, *ordered_kept, *note, *review_header, *family_header]
    if _provenance_section_bytes(final) <= _PROVENANCE_MAX_BYTES:
        return final
    only_note = _event_truncation_note(len(prioritized), len(unmatched))
    trial_note = [*producer_header, *only_note, *review_header, *family_header]
    if _provenance_section_bytes(trial_note) <= _PROVENANCE_MAX_BYTES:
        return trial_note
    return None


def _clamp_provenance_lines(lines: list[str]) -> list[str]:
    """Final safety net guaranteeing the Provenance section never exceeds 1.5 KB."""
    if _provenance_section_bytes(lines) <= _PROVENANCE_MAX_BYTES:
        return lines
    trimmed: list[str] = []
    for line in lines:
        if len(line.encode("utf-8")) > 160:
            raw = line.encode("utf-8")[:140].decode("utf-8", errors="ignore").rstrip()
            trimmed.append(raw + "... (truncated)")
        else:
            trimmed.append(line)
    if _provenance_section_bytes(trimmed) <= _PROVENANCE_MAX_BYTES:
        return trimmed
    kept: list[str] = []
    for idx, line in enumerate(trimmed):
        rem = len(trimmed) - (idx + 1)
        note = [f"- (... {rem} provenance line(s) truncated to stay under 1.5 KB)"] if rem else []
        if _provenance_section_bytes([*kept, line, *note]) <= _PROVENANCE_MAX_BYTES:
            kept.append(line)
        else:
            rem = len(trimmed) - len(kept)
            note = [f"- (... {rem} provenance line(s) truncated to stay under 1.5 KB)"]
            if _provenance_section_bytes([*kept, *note]) <= _PROVENANCE_MAX_BYTES:
                return [*kept, *note]
            break
    return kept


def _assemble_provenance_budget(
    producer_header: list[str],
    event_lines: list[str],
    review_header: list[str],
    family_header: list[str],
    *,
    candidate_infos: Optional[list[dict]] = None,
    sha: str = "",
) -> list[str]:
    """Keep the entire Provenance section strictly under 1.5 KB (<= 1535 bytes)
    while preserving candidate identities (or an explicit omission/count) and
    unmatched event visibility."""
    if candidate_infos and len(candidate_infos) > 1:
        head_lines = [
            "### Producer receipt",
            f"- producer attempt binding: UNKNOWN (ambiguous: {len(candidate_infos)} "
            f"lineage members report head {sha})",
        ]
        # Tier 0: verbose 3-line candidate detail (only if it fits without dropping unmatched events).
        verbose_lines = list(head_lines)
        for info in candidate_infos:
            verbose_lines += [
                f"- candidate task: {info['task_id']} | task_type: {info['task_type']} | status: {info['status']}",
                f"  claimed agent: {info['claimed_agent']} | claim_source: {info['claim_source']} | build_commit: {info['build_commit']}",
                f"  attempt: {info['attempt']} | dispatch channel: {info['channel']} | dispatched_at: {info['dispatched_at']} | result_at: {info['result_at']} | HEAD: {info['artifact_head']}",
            ]
        unmatched_count = sum(1 for line in event_lines if "unmatched result event:" in line)
        fitted = _fit_provenance_events(verbose_lines, event_lines, review_header, family_header)
        if fitted is not None and (
            unmatched_count == 0
            or sum(1 for line in fitted if "unmatched result event:" in line) == unmatched_count
        ):
            return fitted

        # Tier 1: compact 1-line per candidate preserving every candidate identity.
        compact_lines = list(head_lines)
        for info in candidate_infos:
            u_cnt = len(info["analysis"]["unmatched_results"])
            u_tag = f" | unmatched={u_cnt}" if u_cnt else ""
            compact_lines.append(
                f"- candidate: {info['task_id']} | {info['task_type']} | {info['status']} | "
                f"agent={info['claimed_agent']} | att={info['attempt']}{u_tag}"
            )
        fitted = _fit_provenance_events(compact_lines, event_lines, review_header, family_header)
        if fitted is not None:
            return fitted

        # Tier 2: ultra-compact ID list with explicit recoverable omission/count.
        all_ids = [info["task_id"] for info in candidate_infos]
        ev_note = _event_truncation_note(len(event_lines), unmatched_count)
        for keep_n in range(len(all_ids), -1, -1):
            omitted = len(all_ids) - keep_n
            if keep_n == len(all_ids):
                id_line = f"- candidates ({len(all_ids)}): {', '.join(all_ids)}"
            elif keep_n > 0:
                id_line = (
                    f"- candidates ({len(all_ids)}): {', '.join(all_ids[:keep_n])} "
                    f"(+ {omitted} more candidate(s) omitted to stay under 1.5 KB)"
                )
            else:
                id_line = (
                    f"- candidates: {len(all_ids)} candidate(s) omitted to stay under 1.5 KB"
                )
            tier2_header = [*head_lines, id_line]
            fitted = _fit_provenance_events(tier2_header, event_lines, review_header, family_header)
            if fitted is not None:
                return fitted
            trial = [*tier2_header, *ev_note, *review_header, *family_header]
            if _provenance_section_bytes(trial) <= _PROVENANCE_MAX_BYTES:
                return trial
        # Last resort if extreme task IDs still overflow.
        fallback = [
            *head_lines,
            f"- candidates: {len(all_ids)} candidate(s) omitted to stay under 1.5 KB",
            *ev_note,
            *review_header,
            *family_header,
        ]
        return _clamp_provenance_lines(fallback)

    fitted = _fit_provenance_events(producer_header, event_lines, review_header, family_header)
    if fitted is not None:
        return fitted
    unmatched_count = sum(1 for line in event_lines if "unmatched result event:" in line)
    ev_note = _event_truncation_note(len(event_lines), unmatched_count)
    return _clamp_provenance_lines([*producer_header, *ev_note, *review_header, *family_header])


def _producer_fields_from_row(conn, prod_row, sha: str) -> dict:
    prod_ctx = _safe_json_dict(prod_row["context"])
    events = _task_exec_events(conn, prod_row["task_id"])
    analysis = _analyze_producer_events(events)
    claims = analysis["claims"]
    dispatches = analysis["dispatches"]
    results = analysis["results"]
    matched_results = analysis["matched_results"]
    unmatched_results = analysis["unmatched_results"]
    other_lifecycle = analysis["other_lifecycle"]

    if len(claims) == 1:
        c_ev = claims[0]
        claimed_agent = _clean_agent(c_ev["fields"].get("agent")) or _clean_agent(prod_row["claimed_by_agent"]) or "(not recorded)"
        claim_source = (c_ev["fields"].get("via") or prod_row["claim_source"]
                        or prod_row["claimed_via"] or "(not recorded)")
        build_commit = c_ev["fields"].get("build_commit") or prod_row["claim_build_commit"] or "(not recorded)"
    elif len(claims) > 1:
        claimed_agent = f"UNKNOWN ({len(claims)} claims; see events)"
        claim_source = f"UNKNOWN ({len(claims)} claims; see events)"
        build_commit = f"UNKNOWN ({len(claims)} claims; see events)"
    else:
        claimed_agent = _clean_agent(prod_row["claimed_by_agent"]) or "(not recorded)"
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
    if other_lifecycle:
        names = sorted({ev["event"] for ev in other_lifecycle})
        reasons.append(f"other lifecycle event(s): {', '.join(names)}")

    bound_agent = ""
    if (len(claims) == 1 and len(dispatches) == 1 and len(results) == 1
            and len(matched_results) == 1 and not unmatched_results and not other_lifecycle):
        c_ev, d_ev, r_ev = matched_results[0]
        c_agent = _clean_agent(c_ev["fields"].get("agent"))
        d_agent = _clean_agent(d_ev["fields"].get("agent"))
        r_agent = _clean_agent(r_ev["fields"].get("agent"))
        row_c_agent = _clean_agent(prod_row["claimed_by_agent"])
        row_d_agent = _clean_agent(prod_row["dispatch_agent"])
        if not c_agent or not d_agent:
            reasons.append("missing agent on claim/dispatch event")
        elif c_agent.lower() != d_agent.lower():
            reasons.append(f"agent mismatch: claimed={c_agent} vs dispatched={d_agent}")
        else:
            bound_agent = d_agent
            if r_agent and r_agent.lower() != bound_agent.lower():
                reasons.append(f"agent mismatch: dispatched={bound_agent} vs result={r_agent}")
            if row_c_agent and row_c_agent.lower() != bound_agent.lower():
                reasons.append(f"agent mismatch: claimed_by_agent={row_c_agent} vs {bound_agent}")
            if row_d_agent and row_d_agent.lower() != bound_agent.lower():
                reasons.append(f"agent mismatch: dispatch_agent={row_d_agent} vs {bound_agent}")

        d_att = d_ev["fields"].get("attempt")
        c_att = c_ev["fields"].get("attempt")
        r_att = r_ev["fields"].get("attempt")
        row_att = prod_row["dispatch_attempt"]
        if not _is_positive_int(d_att) or d_att != 1:
            reasons.append(f"invalid single-attempt dispatch attempt={d_att!r}")
        else:
            if row_att is not None and (type(row_att) is not int or row_att != d_att):
                reasons.append(f"attempt mismatch: row={row_att!r} vs dispatched={d_att}")
            if c_att is not None and (type(c_att) is not int or c_att != d_att):
                reasons.append(f"attempt mismatch: claimed={c_att!r} vs dispatched={d_att}")
            if r_att is not None and (type(r_att) is not int or r_att != d_att):
                reasons.append(f"attempt mismatch: result={r_att!r} vs dispatched={d_att}")

        r_status = r_ev["fields"].get("status")
        r_outcome = r_ev["fields"].get("outcome")
        if r_status != "completed" or r_outcome != "completed":
            reasons.append(
                f"non-completed result event (status={r_status or '(not recorded)'}, "
                f"outcome={r_outcome or '(not recorded)'})"
            )
        r_commit = _clean_agent(
            r_ev["fields"].get(RESULT_COMMIT_CONTEXT_KEY) or r_ev["fields"].get("commit")
        )
        if r_commit and r_commit.lower() != sha.lower():
            reasons.append(f"result event commit {r_commit} != {sha}")

        c_at, d_at, r_at = c_ev["at"], d_ev["at"], r_ev["at"]
        if any(_utc_time(ts) is None for ts in (c_at, d_at, r_at)):
            reasons.append("invalid or missing lifecycle timestamp")
        if (isinstance(c_at, (int, float)) and isinstance(d_at, (int, float)) and c_at > d_at):
            reasons.append("non-monotonic lifecycle timestamps (claimed > dispatched)")
        if (isinstance(d_at, (int, float)) and isinstance(r_at, (int, float)) and d_at > r_at):
            reasons.append("non-monotonic lifecycle timestamps (dispatched > result)")

    is_bound = not reasons and bool(bound_agent)
    if is_bound:
        binding_str = "bound (1 claim + 1 dispatch preceded completed result)"
        bound_family = provider_family(bound_agent)
        if bound_family:
            family_str = bound_family
        else:
            is_bound = False
            binding_str = f"UNKNOWN (unrecognized provider family for agent={bound_agent})"
            family_str = "UNKNOWN"
    else:
        binding_str = "UNKNOWN (" + ("; ".join(reasons) or "unverified attempt") + ")"
        family_str = "UNKNOWN"

    unmatched_ids = {ev["event_id"] for ev in unmatched_results}
    event_lines: list[str] = []
    if not is_bound or unmatched_results:
        for ev in analysis["lifecycle"]:
            event_lines.append(_format_lifecycle_event(ev, unmatched=ev["event_id"] in unmatched_ids))

    return {
        "task_id": prod_row["task_id"],
        "task_type": prod_row["task_type"] or "(not recorded)",
        "status": prod_row["status"] or "(not recorded)",
        "is_bound": is_bound,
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


def _verify_review_claim(conn, live_row, live, artifact, thread, now):
    """Bind only the current claim/dispatch pair, in queue event order.

    Dispatch uses the caller's clock while dequeue timestamps its own claim.
    Compare each timestamp to its persisted row, not to the other clock.
    """
    lifecycle = _PRODUCER_LIFECYCLE_EVENTS | TERMINAL_TASK_STATUSES | {
        "force_failed", "duplicate_review_refused", "requeue_refused_no_receipt", "codex_quota_parked",
    }
    events = [e for e in _task_exec_events(conn, live.task_id) if e["event"] in lifecycle]
    claim = next((e for e in reversed(events) if e["event"] == "claimed"), None)
    fields = claim["fields"] if claim else {}
    agent = fields.get("agent")
    result = dict(verified=False, family="", family_display="UNKNOWN (no actual review claim)",
                  agent=_clean_agent(agent) or live_row["claimed_by_agent"] or "(not recorded)",
                  build_commit=fields.get("build_commit") or live_row["claim_build_commit"] or "(not recorded)",
                  claimed_at=_utc_iso(claim["at"] if claim else live_row["claimed_at"]),
                  attempt="UNKNOWN")
    if (not claim or len(events) < 2 or events[-2] is not claim
            or events[-1]["event"] != "dispatched"):
        return result
    dispatch = events[-1]
    sent = dispatch["fields"]
    attempt = sent.get("attempt")
    expires = live_row["lease_expires_at"]
    for label, ts in (("dispatched_at", dispatch["at"]), ("lease_expires_at", expires)):
        if _utc_time(ts) is None:
            result["time_error"] = f"- {label}: {_utc_iso(ts)}"
            return result
    if (_utc_time(claim["at"]) is None or not _is_positive_int(attempt)
            or ("attempt" in fields and (not _is_positive_int(fields["attempt"])
                                         or fields["attempt"] != attempt))
            or fields.get("via") != live_row["claimed_via"]
            or live_row["result_posted_at"] is not None
            or not agent or agent != live_row["claimed_by_agent"]
            or agent != sent.get("agent") or agent != live_row["dispatch_agent"]
            or claim["at"] != live_row["claimed_at"] or dispatch["at"] != live_row["dispatched_at"]
            or fields.get("role") != "reviewer" or live_row["claimed_by_role"] != "reviewer"
            or fields.get("build_commit") != live_row["claim_build_commit"]
            or sent.get("channel") != live_row["dispatch_channel"]
            or sent.get("target") != live_row["dispatch_target"]
            or sent.get("lease_owner") != live_row["lease_owner"]
            or live_row["lease_owner"] != f"chatgpt:{live.task_id}"
            or expires <= now
            or sent.get("lease_expires_at") != expires):
        return result
    try:
        TaskQueue._review_dispatch_on(conn, live.task_id, artifact["sha"], attempt, artifact,
                                      {"thread": thread})
    except (StaleDispatch, RequestBindingConflict):
        return result
    family = provider_family(agent)
    if family:
        result.update(verified=True, family=family, family_display=family, attempt=str(attempt))
    return result


def _build_provenance_lines(
    conn, live_row, live: TaskRequest, sha: str,
    lineage: _Lineage, lineage_rows: list, *, validated, artifact, thread, now,
) -> tuple[list[str], Optional[object], bool, bool]:
    """Build ``## Provenance (from crew tasks.db)`` inside ``_request_body``'s
    single read transaction. Never reads ``/health`` or ``provenance.build()``."""
    rev = _verify_review_claim(conn, live_row, live, artifact, thread, now)
    review_header = [
        "### Review claim",
        f"- review task: {live.task_id} | claimed agent: {rev['agent']} | build_commit: {rev['build_commit']}",
        f"- claimed_at: {rev['claimed_at']} | attempt: {rev['attempt']}",
    ]

    if "time_error" in rev:
        review_header.append(rev["time_error"])

    live_ctx = live.context if isinstance(live.context, dict) else {}
    has_any_link = bool(gate._lineage_links(live_ctx)[0] - {live.task_id})
    unique_producer_row = None
    producer_ambiguous = False
    producer_is_bound = False
    producer_family_val = ""
    candidate_infos: Optional[list[dict]] = None
    event_lines: list[str] = []

    if not has_any_link and not lineage_rows:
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
            if unique_producer_row["task_id"] not in validated:
                info.update(binding="UNKNOWN (invalid or incomplete lineage)", is_bound=False,
                            family="UNKNOWN")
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
            producer_is_bound = bool(info["is_bound"])
            producer_family_val = info["family"] if producer_is_bound else ""
            producer_family_str = info["family"]
        elif len(candidates) > 1:
            producer_ambiguous = True
            producer_family_str = "UNKNOWN (ambiguous producer)"
            producer_header = [
                "### Producer receipt",
                f"- producer attempt binding: UNKNOWN (ambiguous: {len(candidates)} lineage members report head {sha})",
            ]
            candidate_infos = []
            for row in candidates:
                info = _producer_fields_from_row(conn, row, sha)
                candidate_infos.append(info)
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
                producer_family_str = "UNKNOWN"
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
                producer_family_str = "UNKNOWN"

    if producer_is_bound and rev["verified"] and producer_family_val and rev["family"]:
        if producer_family_val != rev["family"]:
            family_line = f"- producer family {producer_family_val} != reviewer family {rev['family']}"
        else:
            family_line = f"- producer family {producer_family_val} == reviewer family {rev['family']} (SAME FAMILY)"
    else:
        p_disp = producer_family_val if (producer_is_bound and producer_family_val) else producer_family_str
        r_disp = rev["family"] if (rev["verified"] and rev["family"]) else rev["family_display"]
        family_line = f"- producer family {p_disp or 'UNKNOWN'} vs reviewer family {r_disp} (unverified)"
    family_header = ["### Family", family_line]

    provenance_lines = _assemble_provenance_budget(
        producer_header, event_lines, review_header, family_header,
        candidate_infos=candidate_infos, sha=sha)
    return provenance_lines, unique_producer_row, producer_ambiguous, producer_is_bound


def _resolve_review_comment_id(conn, row, ctx: dict) -> str:
    """Resolve a prior review's stored comment ID strictly from tasks.db."""
    cid = ctx.get("chatgpt_reply_comment_id")
    if type(cid) is int and cid > 0:
        return str(cid)
    ev_row = conn.execute(
        "SELECT event, fields FROM task_exec_events WHERE task_id=? AND event IN (?, ?) "
        "ORDER BY event_id DESC LIMIT 1",
        (row["task_id"], REVIEW_REPLY_ACCEPTED_EVENT, SIBLING_ADOPTED_EVENT),
    ).fetchone()
    if ev_row is not None:
        ev_fields = _safe_json_dict(ev_row["fields"])
        for key in ("reply_comment_id", "comment_id"):
            ev_cid = ev_fields.get(key)
            if type(ev_cid) is int and ev_cid > 0:
                return str(ev_cid)
    adopted = ctx.get("chatgpt_sibling_reply_adopted")
    if isinstance(adopted, dict) and type(adopted.get("comment_id")) is int and adopted["comment_id"] > 0:
        return str(adopted["comment_id"])
    for url_key in ("chatgpt_reply_url", "evidence_rereview_comment_url"):
        url = ctx.get(url_key)
        if isinstance(url, str):
            match = _COMMENT_URL_ID_RE.search(url)
            if match:
                return match.group(1)
    return "(not recorded)"


def _flatten_finding_entry(entry: object) -> str:
    """Flatten one finding entry (including multiline findings and code fences)
    into a single line without silently dropping any non-empty content."""
    if isinstance(entry, dict):
        text = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    else:
        text = str(entry or "")
    parts: list[str] = []
    for raw_line in text.splitlines():
        clean = " ".join(raw_line.strip().split())
        if clean:
            parts.append(clean)
    if not parts:
        return ""
    if len(parts) == 1 and parts[0].startswith(("- ", "* ")):
        stripped = parts[0][2:].strip()
        if stripped:
            parts[0] = stripped
    return " | ".join(parts)


def _build_prior_findings_lines(conn, live: TaskRequest, lineage_rows: list, sources) -> list[str]:
    """Every earlier VERDICT finding in this lineage, one line and one answer
    slot per finding (including multiline findings), with review task id and
    comment id. Read strictly from tasks.db (no GitHub call)."""
    review_rows = [
        row for row in lineage_rows
        if row["task_id"] != live.task_id
        and row["task_type"] == "review"
        and row["verdict"]
    ]
    ordered = sorted((_review_order(row) + (row,) for row in review_rows), key=lambda o: o[0])
    items: list[str] = []
    for _, uncertain, row in ordered:
        raw_col = row["findings"]
        if not raw_col:
            continue
        try:
            parsed_findings = json.loads(raw_col)
        except ValueError:
            parsed_findings = [str(raw_col)]
        if isinstance(parsed_findings, list):
            raw_findings = parsed_findings
        elif parsed_findings:
            raw_findings = [parsed_findings]
        else:
            continue
        if not raw_findings:
            continue
        ctx = _safe_json_dict(row["context"])
        cid_str = _resolve_review_comment_id(conn, row, ctx)

        sources.append(f"{row['task_id']}.findings (all {len(raw_findings)}, comment={cid_str})")
        order = " | order UNKNOWN: invalid stored clock" if uncertain else ""
        for entry in raw_findings:
            flattened = _flatten_finding_entry(entry)
            if not flattened:
                continue
            items.append(
                f"- [{row['task_id']} | comment={cid_str}{order}] {flattened} "
                f"-> answer: [closed / still open / regressed]"
            )
    return items


def _build_checklist_lines(
    unique_producer_row, *, ambiguous: bool = False, bound: bool = False,
) -> list[str]:
    if ambiguous:
        return [
            "(implementer reported none) — producer is ambiguous (see Provenance); "
            "treat missing unambiguous CLASS-SWEEP / RT1..RT6 evidence as a finding prompt."
        ]
    if unique_producer_row is None:
        return []
    if not bound:
        return [
            "(implementer reported none) — producer provenance is UNKNOWN (see Provenance); "
            "treat missing bound CLASS-SWEEP / RT1..RT6 evidence as a finding prompt."
        ]
    return _extract_checklist_lines(unique_producer_row["summary"] or "")


def _acceptance_source(live: TaskRequest, lineage: _Lineage):
    for candidate in (live, lineage.nearest, lineage.root):
        if candidate is None or not isinstance(candidate.context, dict):
            continue
        raw = candidate.context.get("acceptance_verbatim")
        if isinstance(raw, str) and raw.strip():
            return candidate.task_id, raw.strip()
    return "", ""


def _request_body(queue, task, task_repo, pr_number, sha, pull, files, thread, producer, now):
    with closing(queue._connect()) as conn:
        conn.execute("BEGIN")
        live_row = conn.execute(
            "SELECT * FROM tasks WHERE task_id=?", (task.task_id,)).fetchone()
        live = TaskQueue._task_from_row(live_row)
        parsed = gate._project_rows(conn, live.project)
        evidence = _lineage_evidence(conn, live, parsed)
        lineage_rows = _lineage_member_rows(conn, live, parsed, evidence)
        lineage = _lineage(live, evidence, lineage_rows)
        # Discovery is deliberately wider than proof. Validate each contributing
        # row independently, including its secondary links and admitted intent.
        validated = set()
        diagnostics = []
        if not evidence:
            # Include unresolved edge targets even when they have no stored row.
            parents = {row["task_id"]: links for row, _, links, _ in parsed}
            candidates = set()
            pending = {live.task_id}
            while pending:
                node = pending.pop()
                candidates.add(node)
                pending.update(parents.get(node, set()) - candidates)
            diagnostics.append("candidate tasks: " + ", ".join(sorted(candidates)))
        for row in lineage_rows:
            historical, unreadable = _historical_task(row)
            if historical is None:
                # Identified, not trusted: keep the safe refs, withhold the rest.
                ref = row["task_id"]
                if row["task_type"] == "review":
                    ref += " | comment=" + _resolve_review_comment_id(
                        conn, row, _safe_json_dict(row["context"]))
                diagnostics.append(f"{ref} | {unreadable}; contents not used")
                continue
            if not (row["verdict"] or
                    _producer_commit(_safe_json_dict(row["context"])).lower() == sha.lower()):
                continue
            member = evidence and _lineage_evidence(conn, historical, parsed)
            if member:
                if member["root"] == evidence["root"]:
                    validated.add(row["task_id"])
            elif row["task_type"] == "review" and row["verdict"]:
                cid = _resolve_review_comment_id(conn, row, _safe_json_dict(row["context"]))
                diagnostics.append(f"{row['task_id']} | comment={cid}")
        artifact = _artifact_snapshot(task, sha)
        provenance_lines, unique_producer_row, producer_ambiguous, producer_bound = _build_provenance_lines(
            conn, live_row, live, sha, lineage, lineage_rows, validated=validated,
            artifact=artifact, thread=thread, now=now)
        sources = [f"tasks.db {live.project}/{live.task_id}.description"]
        prior_findings_lines = _build_prior_findings_lines(
            conn, live, [row for row in lineage_rows if row["task_id"] in validated], sources)
        if diagnostics:
            sources.extend(diagnostics)
            prior_findings_lines[:0] = [
                "- incomplete coverage / UNKNOWN (diagnostic only): " + ref for ref in diagnostics
            ]
        check_list_lines = _build_checklist_lines(
            unique_producer_row, ambiguous=producer_ambiguous, bound=producer_bound)
        correction = _correction_lines_on(conn, lineage, sha) if evidence else []

    acceptance_full = (lineage.root.description if lineage.root else "").strip()
    acceptance_id, verbatim_full = _acceptance_source(live, lineage)
    # Explicit review or correction criteria can supplement the root's own
    # verbatim requirements. Keep both in the sealed scope when they differ.
    if lineage.root and acceptance_id != lineage.root.task_id:
        root_criteria = lineage.root.context.get("acceptance_verbatim")
        if isinstance(root_criteria, str) and root_criteria.strip() not in ("", verbatim_full):
            acceptance_full += "\n\nRoot criteria (verbatim)\n" + root_criteria.strip()
            sources.append(f"{lineage.root.task_id}.context.acceptance_verbatim")
    acceptance = _truncate_text_explicit(
        acceptance_full, _ACCEPTANCE_MAX_CHARS, "root acceptance") if acceptance_full else ""
    if acceptance_id:
        sources.append(f"{acceptance_id}.context.acceptance_verbatim")
    if lineage.root:
        sources.append(f"{lineage.root.task_id}.description")
    if unique_producer_row is not None and producer_bound:
        sources.append(f"{unique_producer_row['task_id']}.summary (all checklist items)")
    if correction:
        sources.append(f"{lineage.nearest.task_id}.summary (correction)")
    verbatim = _truncate_text_explicit(
        verbatim_full, _ACCEPTANCE_MAX_CHARS, "acceptance_verbatim") if verbatim_full else ""
    coordinator = _coordinator_scope(task)
    issue = _issue_link(task, task_repo)
    base = pull["base"]["sha"]
    template = build_request_comment(
        rid=_SLOT, project=task.project or "", task_id=task.task_id, pr_number=pr_number,
        pr_url=pull.get("html_url") or f"https://github.com/{task_repo}/pull/{pr_number}",
        head_sha=sha, base_sha=base, issue_link=issue,
        acceptance=acceptance or ("UNKNOWN (unverified lineage)"
                                  if not evidence or lineage.root is None else ""),
        root_task_id=lineage.root.task_id if lineage.root else "", correction=correction,
        coordinator_scope=coordinator, files=files,
        suite_counts=suite_count_lines(pull.get("body") or ""),
        provenance=provenance_lines, acceptance_verbatim=verbatim,
        prior_findings=prior_findings_lines, check_list=check_list_lines, sources=sources,
        shortened=(bool(diagnostics) or acceptance != acceptance_full or verbatim != verbatim_full
                   or bool(coordinator and coordinator[1] != (task.description or "").strip())))
    description = (task.description or "").strip()
    explicit = None if _generic_review(task) else description
    effective_acceptance_full = verbatim_full or acceptance_full
    effective_acceptance_display = verbatim or acceptance
    scope = dict(sha=sha, pr_number=pr_number, repo=task_repo, base_sha=base,
                 kind=artifact["kind"], scope=artifact["scope"], issue_link=issue,
                 root_known=bool(not diagnostics and evidence and lineage.root and effective_acceptance_full
                                 and lineage.root.task_id == evidence["root"]),
                 coordinator=explicit,
                 acceptance_digest=_digest(_canonical([
                     effective_acceptance_display,
                     effective_acceptance_full,
                     acceptance,
                     acceptance_full,
                     verbatim,
                     verbatim_full,
                     correction[1:],
                     explicit,
                 ])))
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


def _review_epoch(row: dict) -> Optional[float]:
    """GitHub PR review ``submitted_at`` (or ``created_at`` fallback) as epoch seconds."""
    for key in ("submitted_at", "created_at"):
        raw = row.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
                if parsed.tzinfo:
                    return parsed.timestamp()
            except (ValueError, OSError, OverflowError):
                continue
    return None


def _is_other_protocol_comment(body: str, task_id: str) -> bool:
    """True for crew protocol comments that belong to another task or are
    request/disposition messages rather than an off-format reply to ``task_id``."""
    lines = (body or "").strip().splitlines()
    first = lines[0].strip() if lines else ""
    if not first:
        return False
    if first.startswith(REQUEST_PREFIX) or first.startswith(DISPOSITION_PREFIX):
        return True
    if first.startswith(REPLY_PREFIX):
        header = _HEADER_RE.fullmatch(first)
        if header is not None and header.group(1) != task_id:
            return True
        if any(tok.startswith("task=") and tok != f"task={task_id}" for tok in first.split()):
            return True
    return False


def _read_thread_pull_reviews(
    gh: GhClient, thread: dict, pr_number: Optional[int], request: Optional[dict], context: dict,
) -> list[dict]:
    """Read ``pulls/N/reviews`` on the request's thread when that thread is the PR (#1261).

    Returns ``[]`` on an intake issue thread, when a test double omits
    ``pull_reviews``, or when the endpoint is unavailable (never blocks
    issue-comment verdict processing)."""
    pull_reviews_fn = getattr(gh, "pull_reviews", None)
    if not callable(pull_reviews_fn) or pr_number is None:
        return []
    task_repo = str((request or {}).get("repo") or context.get("repo") or "")
    thread_repo = str(thread.get("repo") or "")
    if int(thread.get("number") or 0) != pr_number:
        return []
    if task_repo and _github._repo_slug(thread_repo) != _github._repo_slug(task_repo):
        return []
    rows = pull_reviews_fn(thread_repo, int(thread["number"]))
    return rows if isinstance(rows, list) else []


def _find_offformat_reply(
    *, later: list[dict], reviews: list[dict], task_id: str,
    request_created_at: float, deadline: float,
) -> Optional[dict]:
    """Return the earliest off-format reply after the request within ``deadline`` (#1261).

    Covers both PR reviews in any submitted state (COMMENTED is never PASS) and
    issue comments after ``request_id`` that lack a valid protocol header.
    """
    candidates: list[tuple[float, int, int, dict]] = []
    for row in reviews:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            continue
        state = str(row.get("state") or "").upper()
        if state == "PENDING":
            continue
        submitted = _review_epoch(row)
        if submitted is None or submitted < request_created_at or submitted > deadline:
            continue
        candidates.append((submitted, 0, row["id"], {
            "id": row["id"],
            "url": str(row.get("html_url") or ""),
            "kind": "pull_review",
            "state": state,
        }))
    for row in later:
        body = str(row.get("body") or "")
        if _is_other_protocol_comment(body, task_id):
            continue
        created = _created_epoch(row)
        if created is None:
            continue
        candidates.append((created, 1, row["id"], {
            "id": row["id"],
            "url": str(row.get("html_url") or ""),
            "kind": "issue_comment",
            "state": "",
        }))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3]


def _record_offformat_reply(
    queue: TaskQueue, task: TaskRequest, context: dict, candidate: dict, now: float,
) -> bool:
    """Record ``chatgpt_offformat_reply`` once on the row and emit one alert (#1261).

    Leaves the row ``in_progress``, records no verdict (COMMENTED is never PASS),
    and creates no duplicate review task.
    """
    if "chatgpt_offformat_reply" in context:
        return False
    reply_id = int(candidate["id"])
    reply_url = str(candidate.get("url") or "")
    kind = str(candidate.get("kind") or "issue_comment")
    state = str(candidate.get("state") or "")
    record = {
        "id": reply_id,
        "url": reply_url,
        "kind": kind,
        **({"state": state} if state else {}),
        "detected_at": now,
    }

    def _reserve() -> bool:
        with queue._review_write() as conn:
            row = conn.execute("SELECT status, context FROM tasks WHERE task_id=?",
                               (task.task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                return False
            live_ctx = json.loads(row["context"] or "{}")
            if not isinstance(live_ctx, dict) or "chatgpt_offformat_reply" in live_ctx:
                return False
            conn.execute(
                "UPDATE tasks SET context=json_set(context, '$.chatgpt_offformat_reply', json(?)) "
                "WHERE task_id=?",
                (json.dumps(record), task.task_id),
            )
            return True

    if not retry_on_sqlite_lock(_reserve):
        return False
    link = reply_url or f"{'review' if kind == 'pull_review' else 'comment'} {reply_id}"
    if kind == "pull_review":
        state_part = f" state={state}" if state else ""
        detail = (
            f"off-format PR review{state_part} id={reply_id} ({link}): "
            f"missing {REPLY_PREFIX} header; not a verdict (COMMENTED is never PASS)"
        )
    else:
        detail = (
            f"off-format reply comment id={reply_id} ({link}): "
            f"missing {REPLY_PREFIX} header; not a verdict"
        )
    logger.warning("chatgpt_review: %s off-format reply detected — %s", task.task_id, detail)
    _notice(queue, task.task_id, "chatgpt_review_offformat_reply", detail)
    return True


def _alert_no_verdict(
    queue: TaskQueue, task: TaskRequest, context: dict, thread: dict,
    requested_at: float, deadline: float, now: float,
) -> bool:
    """Emit at most one alert per request when no verdict arrives by ``alert_seconds()`` (#1261).

    Leaves the row ``in_progress``, creates no duplicate review task, and keeps
    the existing timeout path unchanged.
    """
    if "chatgpt_alert_sent_at" in context:
        return False

    def _reserve() -> bool:
        with queue._review_write() as conn:
            row = conn.execute("SELECT status, context FROM tasks WHERE task_id=?",
                               (task.task_id,)).fetchone()
            if row is None or row["status"] != "in_progress":
                return False
            live_ctx = json.loads(row["context"] or "{}")
            if not isinstance(live_ctx, dict) or "chatgpt_alert_sent_at" in live_ctx:
                return False
            conn.execute(
                "UPDATE tasks SET context=json_set(context, '$.chatgpt_alert_sent_at', ?) "
                "WHERE task_id=?",
                (now, task.task_id),
            )
            return True

    if not retry_on_sqlite_lock(_reserve):
        return False
    elapsed = int(max(0.0, now - requested_at))
    timeout_total = int(max(0.0, deadline - requested_at))
    req_url = str(context.get("chatgpt_request_url")
                  or f"{thread.get('repo')}#{thread.get('number')}")
    detail = (
        f"no terminal verdict after {elapsed}s (alert_deadline={int(alert_seconds())}s, "
        f"timeout={timeout_total}s) for {req_url}; row remains in_progress, no duplicate task"
    )
    logger.warning("chatgpt_review: %s alert deadline reached — %s", task.task_id, detail)
    _notice(queue, task.task_id, "chatgpt_review_no_verdict_alert", detail)
    return True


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
    offformat_candidate: Optional[dict] = None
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
        if not hold and not timed_out:
            reviews = _read_thread_pull_reviews(gh, thread, pr_number, request, context)
            orig_row = next((r for r in comments if isinstance(r, dict) and r.get("id") == request_id), None)
            req_created = _created_epoch(orig_row) if orig_row else None
            if req_created is None:
                req_created = float(math.floor(requested_at))
            offformat_candidate = _find_offformat_reply(
                later=later,
                reviews=reviews,
                task_id=task.task_id,
                request_created_at=req_created,
                deadline=deadline,
            )
    if offformat_candidate is not None and not timed_out:
        _record_offformat_reply(queue, task, context, offformat_candidate, now)
    if (not timed_out and now - requested_at >= alert_seconds()
            and "chatgpt_alert_sent_at" not in context):
        _alert_no_verdict(queue, task, context, thread, requested_at, deadline, now)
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
        sibling = _historical_task(row)[0]
        if sibling is None:
            return None, ""  # its verdict may stand: adopt nothing
        if _pinned(sibling) != (pr, sha):
            continue
        posted = _clock(row["result_posted_at"])
        if posted is None:
            return None, ""  # the standing verdict's time is unknown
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
    if len(request["body"]) > _COMMENT_LIMIT:
        detail = "frozen request exceeds comment limit"
    elif pull.get("draft"):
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
