"""#239 — task-scoped Context Pack retrieval over project memory.

Agent Crew preserves long provider conversations and ships a task prompt, but
it had no layer that assembles *only* the project context relevant to the
claimed issue. That forced a bad trade: keep full history (token/quota growth,
stale material — the #232/#236 failure mode) or compact hard (lose acceptance
criteria, prior decisions, rejected approaches).

This module takes the other route. Provider chat history stops being the
project memory; a bounded pack is built from durable sources at dispatch.

## The three memory classes, kept separate on purpose

- **Authoritative** — current git code/config, ADR/spec, the issue body and its
  acceptance criteria, linked PRs/reviews, tests. Source of truth.
- **Episodic** — what previous attempts actually did: terminal outcomes, review
  rejections, approaches abandoned, validation results.
- **Working** — the live provider conversation. Not our business here.

⛔Any index is a retrieval *aid*. Every item in a pack carries a `uri` and a
  `revision` that resolve back to a durable git/GitHub/telemetry artifact, so a
  reader can always go check. Nothing here is allowed to become the truth.

## Determinism first

A lexical baseline ships with no embeddings, so semantic retrieval can later be
*measured* against it rather than assumed better. `RetrievalProvider` is a
versioned protocol: a semantic or hybrid backend is added by registering
another provider, with no change to the dispatcher contract.
"""

import hashlib
import math
import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# A timed-out synchronous Forge call may still be stuck in DNS or a response
# read. Keep at most one such daemon worker alive instead of accumulating one
# per dispatch while the optional provider is unhealthy.
_FORGE_HTTP_SLOT = threading.BoundedSemaphore(1)
_FORGE_LOGGED_URLS: set[str] = set()
_FORGE_DEFAULT_URL = "http://127.0.0.1:8769"

#: Bump only for breaking changes to the pack/artifact field contract.
CONTEXT_PACK_SCHEMA_VERSION = 1

# ── artifact taxonomy ─────────────────────────────────────────────────
# `issue` and `acceptance_criteria` are MANDATORY: the planner never drops
# them, even when the budget is blown. A pack without the AC is worse than
# no pack, because it looks authoritative while omitting the requirement.
TYPE_ISSUE = "issue"
TYPE_AC = "acceptance_criteria"
TYPE_ADR = "adr"
TYPE_SPEC = "spec"
TYPE_CODE = "code"
TYPE_TEST = "test"
TYPE_REVIEW = "pr_review"
TYPE_EPISODE = "episode"
TYPE_FAILURE_PATTERN = "failure_pattern"
#: #240 derived governance. Ranked below every authoritative type on
#: purpose: a procedure may require a check, never overrule current code
#: or the acceptance criteria.
TYPE_PROCEDURE = "procedure"
TYPE_EVIDENCE = "evidence"

MANDATORY_TYPES = frozenset({TYPE_ISSUE, TYPE_AC})

FRESH, STALE, UNKNOWN = "fresh", "stale", "unknown"

MODE_LEXICAL, MODE_SEMANTIC, MODE_HYBRID = "lexical", "semantic", "hybrid"

#: Default budgets per role. Authoritative material outranks recollection, so
#: a reviewer gets the original AC plus implementation context and only a thin
#: episodic tail; a tester leans on tests and prior failure evidence.
DEFAULT_ROLE_BUDGETS: dict = {
    "implementer": {"max_tokens": 6000, "max_items": 24,
                    "type_caps": {TYPE_EPISODE: 4, TYPE_CODE: 8, TYPE_TEST: 4}},
    "reviewer":    {"max_tokens": 5000, "max_items": 20,
                    "type_caps": {TYPE_EPISODE: 2, TYPE_CODE: 8, TYPE_REVIEW: 6}},
    "tester":      {"max_tokens": 4000, "max_items": 16,
                    "type_caps": {TYPE_EPISODE: 3, TYPE_TEST: 8, TYPE_CODE: 4}},
}
DEFAULT_BUDGET = {"max_tokens": 4000, "max_items": 16, "type_caps": {}}
FAILURE_PATTERN_FLOOR = 2

#: Rank order when scores tie. Authoritative beats episodic by construction —
#: "relevant ADR/spec decisions outrank provider conversation recollection".
_TYPE_RANK = {
    TYPE_ISSUE: 0, TYPE_AC: 1, TYPE_ADR: 2, TYPE_SPEC: 3,
    TYPE_TEST: 4, TYPE_CODE: 5, TYPE_REVIEW: 6,
    TYPE_EVIDENCE: 7, TYPE_PROCEDURE: 8, TYPE_EPISODE: 9,
    TYPE_FAILURE_PATTERN: 10,
}


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (~4 chars/token).

    ⛔Deliberately not a real tokenizer: the budget must be reproducible on any
      host without pulling a model-specific dependency, and every consumer must
      compute the same number for the same pack.
    """
    return max(1, (len(text or "") + 3) // 4)


@dataclass
class Artifact:
    """One retrieved item, always resolvable back to a durable source."""

    artifact_id: str
    uri: str
    artifact_type: str
    revision: str = ""
    score: float = 0.0
    score_components: dict = field(default_factory=dict)
    provenance: str = ""
    freshness: str = UNKNOWN
    stale_reason: str = ""
    subject_key: str = ""
    excerpt: str = ""
    est_tokens: int = 0
    # Mandatory regardless of type: a fix round's linked review is the bar the
    # round is judged against, so it must not be budget-dropped (#1048).
    required: bool = False

    def __post_init__(self):
        if not self.est_tokens:
            self.est_tokens = estimate_tokens(self.excerpt)
        if not self.subject_key:
            self.subject_key = self.uri or self.artifact_id

    @property
    def mandatory(self) -> bool:
        return self.required or self.artifact_type in MANDATORY_TYPES


@dataclass
class RetrievalQuery:
    task_id: str = ""
    task_type: str = ""
    role: str = ""
    repo: str = ""
    project: str = ""
    repo_path: str = ""
    issue_number: Optional[int] = None
    issue_title: str = ""
    issue_body: str = ""
    branch: str = ""
    keywords: list = field(default_factory=list)
    limit: int = 40
    retry_of: str = ""
    fix_round: int = 0
    # The task's own description. Implement specs carry an "Acceptance" block
    # even when the issue body has none in a recognised form (#1048).
    description: str = ""
    review_task_id: str = ""
    review_findings: list = field(default_factory=list)
    pr_number: Optional[int] = None


@dataclass
class ContextPack:
    """A bounded, provenance-linked set of artifacts for one task."""

    task_id: str
    role: str
    mode: str
    items: list = field(default_factory=list)
    schema_version: int = CONTEXT_PACK_SCHEMA_VERSION
    budget: dict = field(default_factory=dict)
    candidate_count: int = 0
    stale_count: int = 0
    conflicts: list = field(default_factory=list)
    latency_ms: float = 0.0
    degraded: bool = False
    degraded_reason: str = ""
    provider_errors: list = field(default_factory=list)
    tail_bytes: int = 0
    forge_timeout: int = 0
    forge_error: str = ""

    @property
    def selected_count(self) -> int:
        return len(self.items)

    @property
    def total_tokens(self) -> int:
        return sum(a.est_tokens for a in self.items)

    def tokens_by_category(self) -> dict:
        out: dict = {}
        for a in self.items:
            key = "mandatory" if a.mandatory else (
                "procedural" if a.artifact_type == TYPE_PROCEDURE else
                "episodic" if a.artifact_type in (TYPE_EPISODE, TYPE_FAILURE_PATTERN)
                else "authoritative")
            out[key] = out.get(key, 0) + a.est_tokens
        return out

    @property
    def pack_hash(self) -> str:
        """Content hash over the *identity* of what was included, in order.

        Excerpt text is deliberately excluded so the hash is stable when only
        formatting changes, and so it can be logged without leaking content.
        """
        basis = json.dumps(
            [[a.artifact_id, a.artifact_type, a.revision] for a in self.items],
            sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(basis.encode()).hexdigest()[:16]

    @property
    def pack_id(self) -> str:
        return f"cp{self.schema_version}-{self.pack_hash}"

    def telemetry(self) -> dict:
        """Privacy-safe telemetry. Identifiers and counts only — no content.

        ⛔Agent Crew emits neutral numbers here and does not import, or reason
          about, any external economics system (#239 non-goal).
        """
        return {
            "context_pack_id": self.pack_id,
            "context_pack_hash": self.pack_hash,
            "context_pack_schema_version": self.schema_version,
            "mode": self.mode,
            "role": self.role,
            "candidate_count": self.candidate_count,
            "selected_count": self.selected_count,
            "forge_items": sum(a.artifact_id.startswith("forge:") for a in self.items),
            "tail_bytes": self.tail_bytes,
            "forge_timeout": self.forge_timeout,
            "forge_error": self.forge_error,
            "total_tokens": self.total_tokens,
            "tokens_by_category": self.tokens_by_category(),
            "stale_count": self.stale_count,
            "conflict_count": len(self.conflicts),
            "latency_ms": round(self.latency_ms, 1),
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "budget": dict(self.budget or {}),
            "result_ids": [a.artifact_id.removeprefix("memory:") for a in self.items
                           if a.artifact_type == TYPE_FAILURE_PATTERN][:20],
        }

    def to_prompt_block(self, inject_gate: Optional["InjectGate"] = None) -> str:
        """Render the pack for the task prompt.

        Every item states its type, provenance and revision so the agent can
        weigh it — and conflicts are printed as conflicts rather than being
        silently resolved in favour of whichever scored higher.
        """
        if not self.items and not self.degraded and inject_gate is None:
            return ""
        lines = [f"=== CONTEXT PACK {self.pack_id} (mode={self.mode}, "
                 f"{self.selected_count} items, ~{self.total_tokens} tok) ==="]
        if inject_gate is not None and not inject_gate.ok:
            lines.append("⚠️ INJECT WARNING (ok=False):")
            lines.extend(f"  - {signal}" for signal in inject_gate.missing_signals)
        if self.degraded:
            lines.append(
                f"!! DEGRADED: {self.degraded_reason} — this pack is incomplete. "
                f"Treat absence of an artifact as unknown, not as absence of fact.")
        for a in self.items:
            head = f"[{a.artifact_type}] {a.uri}"
            if a.revision:
                head += f" @{a.revision}"
            if a.freshness == STALE:
                head += f"  (STALE: {a.stale_reason or 'older than current head'})"
            lines.append(f"\n--- {head}\n    why: {a.provenance}")
            if a.excerpt:
                lines.append(a.excerpt.rstrip())
        if self.conflicts:
            lines.append("\n!! CONFLICTING ARTIFACTS — resolve explicitly, "
                         "do not average them:")
            for c in self.conflicts:
                lines.append(f"  - {c}")
        lines.append("=== END CONTEXT PACK ===")
        return "\n".join(lines)


@dataclass
class InjectGate:
    ok: bool
    missing_signals: list = field(default_factory=list)


def is_sufficient(pack: ContextPack, *, task_type: str = "", retry_of: str = "",
                  fix_round: int = 0) -> InjectGate:
    """Describe missing context for a fresh session; never block injection."""
    signals = []
    types = {item.artifact_type for item in pack.items}
    if TYPE_ISSUE not in types:
        signals.append("issue artifact missing — agent cannot identify what it is fixing")
    no_ac = any(item.artifact_type == TYPE_ISSUE and
                "no_ac=true" in (item.provenance or "") for item in pack.items)
    if TYPE_AC not in types and not no_ac:
        signals.append("AC artifact missing — acceptance bar unknown; "
                       "annotate no_ac=true in IssueProvider if issue has none")
    if type(fix_round) is int and fix_round > 0 and TYPE_REVIEW not in types:
        signals.append("fix round requires linked_review — prior findings unknown; "
                       "reviewer may re-raise same issues")
    if retry_of and not any(item.artifact_type == TYPE_EPISODE and
                            retry_of in item.artifact_id for item in pack.items):
        signals.append(f"retry of {retry_of} but no episodic record — "
                       "prior failure reason unknown")
    return InjectGate(ok=not signals, missing_signals=signals)


# ── retrieval providers ───────────────────────────────────────────────


class RetrievalProvider:
    """Versioned retrieval contract (#239 scope 1).

    A backend implements `retrieve()` and declares its `mode`. Adding a
    semantic or hybrid provider therefore requires no dispatcher change — the
    planner consumes providers, not implementations.
    """

    name = "base"
    version = 1
    mode = MODE_LEXICAL

    def retrieve(self, query: RetrievalQuery) -> list:  # pragma: no cover
        raise NotImplementedError


class IssueProvider(RetrievalProvider):
    """The mandatory half: the issue body and its acceptance criteria.

    Split into two artifacts on purpose — the AC is what the work is judged
    against, so it must survive budget pressure independently of a long issue
    body.
    """

    name = "issue"
    version = 1

    # Form 1: a heading — `## Acceptance`, `## Acceptance criteria`,
    # `## Done when`, `## Done (...)` — running to the next heading.
    _AC_RE = re.compile(
        r"^#{1,4}[ \t]*(?:acceptance(?:[ \t]+criteria|[ \t]+tests?)?"
        r"|done(?:[ \t]+when)?(?:[ \t]*\([^)\n]*\))?)"
        r"[ \t]*:?[ \t]*$(.*?)(?=^#{1,4}\s|\Z)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL)
    # Form 2: a label line — `**Acceptance:** text`, `**Done when**:`,
    # `Acceptance (all required):`. A colon is required, so prose that merely
    # starts with the word does not count (#1048).
    _AC_NAME = (r"(?:acceptance(?:[ \t]+criteria|[ \t]+tests?)?|done[ \t]+when)"
                r"(?:[ \t]*\([^)\n]*\))?")
    _AC_LABEL_RE = re.compile(
        r"^[ \t>]*(?:\*\*" + _AC_NAME + r"[ \t]*(?::[ \t]*\*\*|\*\*[ \t]*:)"
        r"|" + _AC_NAME + r"[ \t]*:)[ \t]*(.*)$",
        re.IGNORECASE | re.MULTILINE)
    _HEADING_RE = re.compile(r"^#{1,6}\s")
    _BOLD_LABEL_RE = re.compile(r"^[ \t>]*\*\*[^*\n]+\*\*")
    _LIST_OR_INDENT_RE = re.compile(r"^(\s+\S|\s*([-*+]|\d+[.)]|[A-Za-z][.)])\s)")

    def retrieve(self, query: RetrievalQuery) -> list:
        num = query.issue_number
        uri = (f"https://github.com/{query.repo}/issues/{num}"
               if query.repo and num else f"issue://{num or query.task_id}")
        body = query.issue_body or ""
        out = []
        if body or query.issue_title:
            out.append(Artifact(
                artifact_id=f"issue-{num or query.task_id}", uri=uri,
                artifact_type=TYPE_ISSUE, revision="",
                score=1.0, score_components={"mandatory": 1.0},
                provenance="the claimed issue itself — mandatory",
                freshness=FRESH,
                excerpt=f"# {query.issue_title}\n\n{self._strip_ac(body)}".strip(),
            ))
        ac = self.extract_ac(body)
        provenance = "acceptance criteria — the bar this task is judged against"
        if not ac:
            ac = self.extract_ac(query.description)
            provenance = ("acceptance criteria from the task description (the issue "
                          "body has none in a recognised form) — the bar this task "
                          "is judged against")
        if ac:
            out.append(Artifact(
                artifact_id=f"issue-{num or query.task_id}-ac", uri=uri + "#acceptance-criteria",
                artifact_type=TYPE_AC, revision="",
                score=1.0, score_components={"mandatory": 1.0},
                provenance=provenance,
                freshness=FRESH, excerpt=ac,
            ))
        return out

    @classmethod
    def _find_ac(cls, text: str):
        """``(start, end, criteria)`` of the first AC section, or ``None``.

        A heading wins over a label line, so a body that has both is read the
        way it was before #1048.
        """
        text = text or ""
        m = cls._AC_RE.search(text)
        if m:
            return m.start(), m.end(), m.group(1).strip()
        m = cls._AC_LABEL_RE.search(text)
        if not m:
            return None
        # The label's block: its inline text, then following lines until a
        # heading, another bold label, or a blank line that is not followed
        # by a list item or indented continuation.
        lines = text[m.end():].split("\n")[1:]
        pos, kept = m.end(), []
        for i, line in enumerate(lines):
            if cls._HEADING_RE.match(line) or cls._BOLD_LABEL_RE.match(line):
                break
            if not line.strip():
                nxt = next((x for x in lines[i + 1:] if x.strip()), "")
                if not cls._LIST_OR_INDENT_RE.match(nxt):
                    break
            kept.append(line)
            pos += 1 + len(line)
        criteria = "\n".join([m.group(1)] + kept).strip()
        return (m.start(), pos, criteria) if criteria else None

    @classmethod
    def extract_ac(cls, body: str) -> str:
        found = cls._find_ac(body)
        return found[2] if found else ""

    @classmethod
    def extract_ac_block(cls, body: str) -> str:
        """The AC section *including* its heading.

        `extract_ac` returns the criteria alone, which is what the artifact
        excerpt wants. Capping wants the heading too, so that whatever reads
        the stored text later — including `extract_ac` itself — can still find
        the section it was carried across the cap to preserve.
        """
        found = cls._find_ac(body)
        return (body or "")[found[0]:found[1]].strip() if found else ""

    @classmethod
    def _strip_ac(cls, body: str) -> str:
        body = body or ""
        if cls._AC_RE.search(body):
            return cls._AC_RE.sub("", body).strip()
        found = cls._find_ac(body)
        return (body[:found[0]] + body[found[1]:]).strip() if found else body.strip()


def _ctx_int(value) -> int:
    """A non-negative int from a ctx value; task rows store some as strings."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return 0


def _ctx_findings(value) -> list:
    """`review_findings` as ``list[str]``; rows store a JSON-encoded list."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = [value]
    if not isinstance(value, list):
        return []
    return [str(f) for f in value if str(f).strip()]


class LinkedReviewProvider(RetrievalProvider):
    """The review a fix round answers, from the fix task's own context (#1048).

    Every fix round carries `review_findings`, `prev_task_id` and `pr_number`,
    yet no provider turned them into a `pr_review` artifact, so `is_sufficient`
    R3 fired on every fix round. Nothing is fetched: the context already holds
    the findings the round was dispatched with.
    """

    name = "linked_review"
    version = 1
    _MAX_CHARS = 6000

    def retrieve(self, query: RetrievalQuery) -> list:
        if query.fix_round <= 0 or not query.review_findings:
            return []
        review = query.review_task_id or "unknown-review"
        text = "\n".join(f"- {f}" for f in query.review_findings)
        if len(text) > self._MAX_CHARS:
            text = (text[:self._MAX_CHARS].rstrip()
                    + f"\n[... truncated; full text in review task {review}]")
        uri = (f"https://github.com/{query.repo}/pull/{query.pr_number}"
               if query.repo and query.pr_number else f"task://{review}")
        return [Artifact(
            artifact_id=f"review:{review}", uri=uri, artifact_type=TYPE_REVIEW,
            revision="", score=1.0, score_components={"mandatory": 1.0},
            provenance=(f"findings of review task {review} that fix round "
                        f"{query.fix_round} must address — mandatory"),
            freshness=FRESH, subject_key=f"review:{review}", required=True,
            excerpt=f"review task: {review}\n{text}",
        )]


class FailurePatternProvider(RetrievalProvider):
    """Live ADR-001 failure patterns, bounded and scoped to this project."""

    name = "adr001_failure_pattern"
    version = 1

    def __init__(self, storage):
        self.storage = storage

    def retrieve(self, query: RetrievalQuery) -> list:
        if not query.project:
            return []
        from agent_crew.memory_runtime import MemoryScope, SQLiteMemoryStorage

        storage = (SQLiteMemoryStorage.existing(self.storage)
                   if isinstance(self.storage, str) else self.storage)
        records = [record for record in storage.retrieve(
            MemoryScope(project=query.project), query=" ".join(query.keywords),
            layers={TYPE_FAILURE_PATTERN})
            if record.layer == TYPE_FAILURE_PATTERN]
        local = [record for record in records if record.scope.project == query.project]
        fleet = [record for record in records if not record.scope.project
                 and record.scope.fleet]
        # Reserve evidence from both scopes before recency or another layer
        # can take every slot. The planner reserves the corresponding pack slots.
        chosen = fleet[:1] + local[:1] + fleet[1:2] + local[1:2]
        chosen += [record for record in records if record not in chosen][:2]
        return [Artifact(
            artifact_id=f"memory:{record.key}",
            uri=str(record.value.get("source_ref") or record.value.get("link")
                    or f"memory://{record.layer}/{record.key}"),
            artifact_type=TYPE_FAILURE_PATTERN, revision=str(record.version),
            score=float(len(chosen) - index),
            score_components={"memory_rank": float(len(chosen) - index)},
            provenance=("ADR-001 fleet ancestor" if not record.scope.project
                        else f"ADR-001 project {query.project}"),
            freshness=FRESH, subject_key=f"memory:{record.key}",
            excerpt=str(record.value.get("text") or record.value.get("pattern")
                        or record.value.get("topic") or record.value.get("rule") or "")[:800],
        ) for index, record in enumerate(chosen)]


class LexicalRepoProvider(RetrievalProvider):
    """Deterministic code/doc retrieval over the working tree (#239 scope 3).

    Uses git's own grep so results are reproducible and scoped to tracked
    files at the current revision — no index to go stale, no embeddings, and
    the revision is the commit the agent will actually be working on.
    """

    name = "lexical_repo"
    version = 1
    mode = MODE_LEXICAL

    _DOC_DIRS = ("docs/", "adr/", "doc/", "spec/")

    def __init__(self, runner=None, max_files: int = 40, excerpt_lines: int = 12):
        self._run = runner or self._git_grep
        self._max_files = max_files
        self._excerpt_lines = excerpt_lines

    @staticmethod
    def _git_grep(repo_path: str, term: str) -> list:
        try:
            r = subprocess.run(
                ["git", "-C", repo_path, "grep", "-l", "-i", "-F", term],
                capture_output=True, text=True, timeout=10)
            if r.returncode not in (0, 1):
                return []
            return [l for l in r.stdout.splitlines() if l.strip()]
        except Exception:  # noqa: BLE001 — retrieval must never break dispatch
            return []

    @staticmethod
    def _revision(repo_path: str) -> str:
        try:
            r = subprocess.run(["git", "-C", repo_path, "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, timeout=5)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    def _classify(self, path: str) -> str:
        low = path.lower()
        if low.startswith("tests/") or "/test_" in low or low.endswith("_test.py"):
            return TYPE_TEST
        if any(low.startswith(d) for d in self._DOC_DIRS):
            return TYPE_ADR if "adr" in low else TYPE_SPEC
        return TYPE_CODE

    def retrieve(self, query: RetrievalQuery) -> list:
        if not query.repo_path or not query.keywords:
            return []
        rev = self._revision(query.repo_path)
        hits: dict = {}
        for kw in query.keywords:
            for path in self._run(query.repo_path, kw)[: self._max_files]:
                entry = hits.setdefault(path, {"terms": set()})
                entry["terms"].add(kw)
        out = []
        for path, meta in hits.items():
            atype = self._classify(path)
            n = len(meta["terms"])
            # Score is a transparent sum of named components, never a magic
            # number — #239 requires score_components.
            comps = {"term_matches": float(n),
                     "type_weight": 1.5 if atype in (TYPE_ADR, TYPE_SPEC) else 1.0}
            out.append(Artifact(
                artifact_id=f"repo:{path}", uri=path, artifact_type=atype,
                revision=rev, score=comps["term_matches"] * comps["type_weight"],
                score_components=comps,
                provenance=f"lexical match on {sorted(meta['terms'])} at {rev or 'HEAD'}",
                freshness=FRESH,
                excerpt=self._excerpt(query.repo_path, path),
            ))
        return out

    def _excerpt(self, repo_path: str, path: str) -> str:
        try:
            full = os.path.join(repo_path, path)
            with open(full, errors="replace") as f:
                head = [next(f, "") for _ in range(self._excerpt_lines)]
            return "".join(head).rstrip()
        except Exception:  # noqa: BLE001
            return ""


class ForgeProvider(RetrievalProvider):
    """Optional crew-domain retrieval; a failed request only degrades the pack."""

    name = "forge_crew"
    version = 1
    mode = MODE_HYBRID

    def __init__(self, forge_url: Optional[str] = None,
                 timeout_s: Optional[float] = None):
        self._url = (forge_url or os.getenv("AGENT_CREW_FORGE_URL") or
                     _FORGE_DEFAULT_URL).rstrip("/")
        if timeout_s is None:
            raw = os.getenv("AGENT_CREW_FORGE_TIMEOUT_MS", "300")
            try:
                timeout_s = float(raw) / 1000
                if not math.isfinite(timeout_s) or timeout_s <= 0:
                    raise ValueError(raw)
            except ValueError:
                logger.warning("context_pack: invalid Forge timeout %r; using 300 ms", raw)
                timeout_s = 0.3
        self._timeout = timeout_s
        self.last_error = ""
        self.last_timeout = False
        self.last_tail_bytes = 0
        self.last_mode = ""
        self.last_model_id = ""
        if self._url not in _FORGE_LOGGED_URLS:
            _FORGE_LOGGED_URLS.add(self._url)
            logger.info("context_pack: Forge URL=%s", self._url)

    def retrieve(self, query: RetrievalQuery) -> list:
        self.last_error = ""
        self.last_timeout = False
        self.last_tail_bytes = 0
        self.last_mode = ""
        self.last_model_id = ""
        payload = {
            "query": f"{query.issue_title} {' '.join(query.keywords[:4])}".strip()
                     or "task context",
            "repo": query.repo or "unknown/unknown",
            "project": query.repo.split("/")[-1] if query.repo else "unknown",
            "role": query.role or "implementer",
            "issue": query.issue_number,
            "byte_budget": 8000,
            "situation": {
                "project": query.repo.split("/")[-1] if query.repo else "*",
                "task_type": query.task_type or "implement",
                "fix_round": query.fix_round > 0,
            },
        }
        if not _FORGE_HTTP_SLOT.acquire(blocking=False):
            self.last_error = "previous Forge request still in progress"
            logger.warning("context_pack: %s", self.last_error)
            return []

        done = threading.Event()
        result: dict = {}

        def fetch() -> None:
            try:
                request = urllib.request.Request(
                    self._url + "/get_context", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    body = json.load(response)
                if not isinstance(body, dict):
                    raise ValueError("Forge response is not an object")
                if isinstance(body.get("items"), list):
                    items = body["items"]
                    if any(not isinstance(item, dict) or
                           not all(isinstance(item.get(key), str) and item[key]
                                   for key in ("source_path", "repo", "commit_sha",
                                               "content_sha", "text")) or
                           not isinstance(item.get("bytes"), int) or item["bytes"] < 0 or
                           not isinstance(item.get("score"), (int, float))
                           for item in items):
                        raise ValueError("Forge response contains an incomplete item")
                    result["items"] = [self._to_live_artifact(item) for item in items]
                elif isinstance(body.get("context_items"), list):
                    items = body["context_items"]
                    if any(not isinstance(item, dict) or
                           not isinstance(item.get("chunk_id"), str) or not item["chunk_id"] or
                           not isinstance(item.get("source_file"), str) or not item["source_file"] or
                           not isinstance(item.get("content"), str) or "score" not in item
                           for item in items):
                        raise ValueError("Forge response contains an incomplete context item")
                    result["items"] = [self._to_artifact(item) for item in items]
                else:
                    raise ValueError("Forge response has no items list")
                size = body.get("tail_bytes", 0)
                if not isinstance(size, int) or size < 0:
                    raise ValueError("Forge response has invalid tail_bytes")
                result["tail_bytes"] = size
                result["mode"] = str(body.get("mode") or "")
                result["model_id"] = str(body.get("model_id") or "")
            except Exception as exc:  # noqa: BLE001 — optional provider degrades
                result["error"] = f"{type(exc).__name__}: {exc}"
                result["timed_out"] = isinstance(exc, TimeoutError)
            finally:
                _FORGE_HTTP_SLOT.release()
                done.set()

        try:
            threading.Thread(target=fetch, name="forge-context-fetch", daemon=True).start()
        except Exception as exc:  # noqa: BLE001 — failed spawn also degrades
            _FORGE_HTTP_SLOT.release()
            result["error"] = f"{type(exc).__name__}: {exc}"
            done.set()
        if not done.wait(self._timeout):
            self.last_error = f"Forge request timeout after {self._timeout}s"
            self.last_timeout = True
        else:
            self.last_error = result.get("error", "")
            self.last_timeout = bool(result.get("timed_out"))
        if self.last_error:
            logger.warning("context_pack: Forge retrieval failed: %s", self.last_error)
            return []
        self.last_tail_bytes = result.get("tail_bytes", 0)
        self.last_mode = result.get("mode", "")
        self.last_model_id = result.get("model_id", "")
        return result.get("items", [])

    @staticmethod
    def _to_live_artifact(item: dict) -> Artifact:
        identity = "\0".join((item["repo"], item["source_path"], item["content_sha"]))
        return Artifact(
            artifact_id=f"forge:{hashlib.sha256(identity.encode()).hexdigest()[:16]}",
            uri=item["source_path"], artifact_type=TYPE_EVIDENCE,
            revision=item["commit_sha"], score=float(item["score"]),
            score_components={"forge_score": float(item["score"])},
            provenance=f"Context Forge {item['repo']} at {item['commit_sha']}",
            freshness=FRESH, excerpt=item["text"],
        )

    @staticmethod
    def _to_artifact(item: dict) -> Artifact:
        source = str(item.get("source_file") or "")
        labels = " ".join(str(v) for v in (
            item.get("reliability_label", ""), item.get("tags", ""),
            item.get("metadata", "")))
        reliability = float(item.get("source_reliability") or 0)
        return Artifact(
            artifact_id=f"forge:{item['chunk_id']}", uri=source,
            artifact_type=TYPE_ADR if "adr" in (source + " " + labels).lower() else TYPE_SPEC,
            revision=str((item.get("metadata") or {}).get("revision", "")),
            score=float(item.get("score") or 0) * (1 + reliability),
            score_components={"forge_score": float(item.get("score") or 0),
                              "forge_reliability": reliability},
            provenance=(f"Forge crew domain ({item.get('reliability_label', '')}; "
                        f"{item.get('match_type', '')})"),
            freshness=FRESH, excerpt=str(item.get("content") or "")[:800],
        )


class EpisodicProvider(RetrievalProvider):
    """Prior attempts on this issue, from durable terminal task evidence.

    ⛔Episodes are evidence *about* work, never a substitute for the code. They
      rank below every authoritative type, and a retry gets its own prior
      failure surfaced first because that is the single most useful thing a
      second attempt can know.
    """

    name = "episodic"
    version = 1

    def __init__(self, episodes: Optional[list] = None):
        self._episodes = episodes or []

    def retrieve(self, query: RetrievalQuery) -> list:
        out = []
        for ep in self._episodes:
            if query.issue_number and ep.get("issue") != query.issue_number:
                continue
            is_prior_attempt = bool(query.retry_of) and ep.get("task_id") == query.retry_of
            comps = {"same_issue": 1.0, "prior_attempt": 2.0 if is_prior_attempt else 0.0}
            out.append(Artifact(
                artifact_id=f"episode:{ep.get('task_id')}",
                uri=f"episode://{ep.get('task_id')}",
                artifact_type=TYPE_EPISODE,
                revision=str(ep.get("completed_at") or ""),
                score=sum(comps.values()), score_components=comps,
                provenance=("prior attempt on this task — its exact failure"
                            if is_prior_attempt else "prior work on this issue"),
                freshness=FRESH,
                subject_key=f"episode:{ep.get('issue')}",
                excerpt=format_episode(ep),
            ))
        return out


# ── episodic summaries ────────────────────────────────────────────────


def build_episode(attribution: dict, result: Optional[dict] = None,
                  issue: Optional[int] = None) -> dict:
    """Compact, privacy-safe episode from durable terminal evidence (#239 §4).

    ⛔References and metadata only — no raw prompts or source content. What a
      later task needs is *what happened and where to look*, not a transcript.
    """
    result = result or {}
    return {
        "schema_version": CONTEXT_PACK_SCHEMA_VERSION,
        "task_id": attribution.get("task_id", ""),
        "issue": issue,
        "context_id": attribution.get("context_id", ""),
        "context_generation": attribution.get("context_generation", 0),
        "role": attribution.get("role", ""),
        "agent": attribution.get("agent", ""),
        "branch": attribution.get("git_branch", ""),
        "outcome": attribution.get("outcome", ""),
        "started_at": attribution.get("started_at", 0),
        "completed_at": attribution.get("completed_at", 0),
        "summary": (result.get("summary") or "")[:600],
        "failure_kind": ((result.get("error_info") or {}).get("kind")
                         if isinstance(result.get("error_info"), dict) else None),
        "findings": [str(f)[:300] for f in (result.get("findings") or [])[:8]],
        "pr_number": result.get("pr_number"),
        "retry_of": attribution.get("retry_of", ""),
        "fallback_of": attribution.get("fallback_of", ""),
    }


def format_episode(ep: dict) -> str:
    bits = [f"task {ep.get('task_id')} ({ep.get('role')}/{ep.get('agent')}) "
            f"-> {ep.get('outcome') or 'unknown'}"]
    if ep.get("branch"):
        bits.append(f"branch: {ep['branch']}")
    if ep.get("pr_number"):
        bits.append(f"PR #{ep['pr_number']}")
    if ep.get("summary"):
        bits.append(f"summary: {ep['summary']}")
    for f in ep.get("findings") or []:
        bits.append(f"finding: {f}")
    return "\n".join(bits)


def append_episode(path: str, episode: dict) -> None:
    """Append one episode line. Never raises — telemetry must not break a task."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(episode, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        logger.warning("context_pack: could not append episode to %s", path)


def load_episodes(path: str, limit: int = 200) -> list:
    try:
        if not os.path.exists(path):
            return []
        with open(path, errors="replace") as f:
            lines = f.readlines()[-limit:]
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
        return out
    except Exception:  # noqa: BLE001
        return []


# ── planner ───────────────────────────────────────────────────────────


def detect_conflicts(items: list) -> list:
    """Artifacts describing the same subject at different revisions.

    ⛔Surfaced, never merged. Silently preferring the higher-scoring one is how
      a stale document quietly overrides current code.
    """
    by_subject: dict = {}
    for a in items:
        by_subject.setdefault(a.subject_key, []).append(a)
    conflicts = []
    for subject, group in sorted(by_subject.items()):
        revs = {a.revision for a in group if a.revision}
        if len(revs) > 1:
            conflicts.append(
                f"{subject}: {len(group)} artifacts at differing revisions "
                f"{sorted(revs)} — confirm which is current before relying on either")
    return conflicts


def budget_for(role: str, overrides: Optional[dict] = None) -> dict:
    b = dict(DEFAULT_ROLE_BUDGETS.get(role, DEFAULT_BUDGET))
    b.setdefault("type_caps", {})
    if overrides:
        b.update(overrides)
    return b


def _sort_key(a: Artifact):
    # Deterministic total order: mandatory, then type rank, then score desc,
    # then id — so the same candidates always produce the same pack.
    # Forge labels describe remote content; they do not confer local ADR/spec authority.
    type_rank = (_TYPE_RANK[TYPE_EVIDENCE] if a.artifact_id.startswith("forge:")
                 else _TYPE_RANK.get(a.artifact_type, 99))
    return (0 if a.mandatory else 1, type_rank,
            -a.score, a.artifact_id)


def plan_pack(query: RetrievalQuery, providers: list, *,
              budget: Optional[dict] = None, mode: str = MODE_LEXICAL,
              timeout_s: float = 10.0) -> ContextPack:
    """Assemble a bounded, deterministic pack (#239 scope 2).

    Rules, in force order:
      1. issue + AC are mandatory and are never dropped for budget;
      2. authoritative types outrank episodic recollection;
      3. per-type caps stop one category crowding out the rest;
      4. conflicts are recorded, not resolved;
      5. a provider failing is *degradation*, reported as such — an empty pack
         must never be able to masquerade as a successful one.
    """
    started = time.time()
    pack = ContextPack(task_id=query.task_id, role=query.role, mode=mode,
                       budget=budget or budget_for(query.role))
    candidates: list = []
    lexical_paths: set = set()
    for p in providers:
        if time.time() - started > timeout_s:
            pack.degraded = True
            pack.degraded_reason = f"retrieval timeout after {timeout_s:.0f}s"
            break
        try:
            retrieved = p.retrieve(query) or []
            if isinstance(p, LexicalRepoProvider):
                for artifact in retrieved:
                    lexical_paths.update(_artifact_path_keys(artifact.uri, query.repo_path))
            elif isinstance(p, ForgeProvider):
                retrieved = [a for a in retrieved if not any(
                    key in lexical_paths for key in _artifact_path_keys(a.uri, query.repo_path))]
                pack.forge_timeout += int(p.last_timeout)
                pack.forge_error = p.last_error
                if p.last_error:
                    pack.degraded = True
                    pack.provider_errors.append(f"{p.name}: {p.last_error}")
                    pack.degraded_reason = "; ".join(pack.provider_errors)
            candidates.extend(retrieved)
        except Exception as exc:  # noqa: BLE001
            pack.degraded = True
            pack.provider_errors.append(f"{getattr(p, 'name', '?')}: {exc}")
            pack.degraded_reason = "; ".join(pack.provider_errors)
            logger.warning("context_pack: provider %s failed: %s",
                           getattr(p, "name", "?"), exc)
    pack.candidate_count = len(candidates)

    b = pack.budget
    max_tokens = int(b.get("max_tokens", DEFAULT_BUDGET["max_tokens"]))
    max_items = int(b.get("max_items", DEFAULT_BUDGET["max_items"]))
    caps = dict(b.get("type_caps") or {})

    selected, used, per_type, seen = [], 0, {}, set()
    ordered = sorted(candidates, key=_sort_key)
    reserved = [a for a in ordered if a.artifact_type == TYPE_FAILURE_PATTERN][
        :FAILURE_PATTERN_FLOOR]
    # The floor comes after mandatory issue/AC but before optional code and
    # episodes, which can otherwise fill the whole item budget first.
    for a in [x for x in ordered if x.mandatory] + reserved + ordered:
        if a.artifact_id in seen:
            continue
        if a.mandatory:
            # Never budget-dropped. A pack that omits the AC while looking
            # complete is worse than no pack at all.
            seen.add(a.artifact_id)
            selected.append(a)
            used += a.est_tokens
            per_type[a.artifact_type] = per_type.get(a.artifact_type, 0) + 1
            continue
        if len(selected) >= max_items or used + a.est_tokens > max_tokens:
            continue
        if per_type.get(a.artifact_type, 0) >= caps.get(a.artifact_type, max_items):
            continue
        seen.add(a.artifact_id)
        selected.append(a)
        used += a.est_tokens
        per_type[a.artifact_type] = per_type.get(a.artifact_type, 0) + 1

    pack.items = selected
    pack.tail_bytes = sum(len(a.excerpt.encode("utf-8")) for a in selected
                          if a.artifact_id.startswith("forge:"))
    # Hybrid attribution describes what reached the pack, not which optional
    # provider was queried. Keep failed Forge attempts in degraded telemetry.
    if (mode == MODE_HYBRID and any(isinstance(p, ForgeProvider) for p in providers)
            and not any(a.artifact_id.startswith("forge:") for a in selected)):
        pack.mode = MODE_LEXICAL
    pack.stale_count = sum(1 for a in selected if a.freshness == STALE)
    pack.conflicts = detect_conflicts(selected)
    pack.latency_ms = (time.time() - started) * 1000.0
    return pack


def _artifact_path_keys(uri: str, repo_path: str) -> set:
    """Match a Forge source to a lexical repo file, including absolute paths."""
    path = os.path.normpath(str(uri or ""))
    if repo_path and path.startswith(os.path.normpath(repo_path) + os.sep):
        path = os.path.relpath(path, repo_path)
    return {path} if path else set()


def keywords_from(query_title: str, body: str = "", extra: Optional[list] = None,
                  limit: int = 8) -> list:
    """Deterministic keyword extraction for the lexical baseline.

    Identifier-shaped tokens (`snake_case`, `dotted.path`, `#123`) are what
    actually locate code, so they are preferred over prose. Stable ordering
    keeps the whole pipeline reproducible.
    """
    text = f"{query_title}\n{body}"
    ident = re.findall(r"[A-Za-z_][A-Za-z0-9_]{4,}(?:\.[A-Za-z0-9_]+)*", text)
    stop = {"issue", "should", "which", "there", "these", "those", "where",
            "would", "could", "about", "agent", "crew", "context", "because"}
    seen, out = set(), list(extra or [])
    for tok in ident:
        low = tok.lower()
        if low in stop or low in seen:
            continue
        seen.add(low)
        out.append(tok)
        if len(out) >= limit:
            break
    return out


# ── dispatcher-facing builder ─────────────────────────────────────────

#: Opt-in. Off by default so existing prompt composition is untouched until
#: an operator turns it on and the benchmark says it helps (#239 asks for a
#: measured baseline, not an assumed improvement).
def enabled() -> bool:
    return os.getenv("AGENT_CREW_CONTEXT_PACK", "").lower() in ("1", "true", "yes", "on")


def shadow_enabled() -> bool:
    return os.getenv("AGENT_CREW_CONTEXT_PACK_SHADOW", "").lower() in ("1", "true", "yes", "on")


def inject_gate_enabled() -> bool:
    return os.getenv("AGENT_CREW_CONTEXT_PACK_INJECT_GATE", "").lower() in ("1", "true", "yes", "on")


def forge_enabled() -> bool:
    return os.getenv("AGENT_CREW_FORGE_PROVIDER", "").lower() in ("1", "true", "yes", "on")


#: Bounded `gh` lookup for an issue body the ingest path did not persist.
ISSUE_BODY_FETCH_TIMEOUT_S = 15.0

#: Cap on the *prose* of an issue body persisted into a task's context, so one
#: enormous issue cannot bloat every queue row. It bounds prose only: the
#: acceptance criteria are carried across it (see `cap_issue_body`).
ISSUE_BODY_MAX_CHARS = 20000

#: Truncation is never silent. This marker goes into the stored text itself,
#: so a reader — human or model — cannot mistake the retained part for the
#: whole issue.
ISSUE_BODY_TRUNCATION_MARK = "[... issue body truncated by agent_crew"


def _truncation_marker(omitted: int, url: str = "") -> str:
    where = f"; read the full issue at {url}" if url else ""
    return (f"{ISSUE_BODY_TRUNCATION_MARK}: {omitted} characters omitted"
            f"{where} ...]")


def cap_issue_body(body: str, *, limit: int = ISSUE_BODY_MAX_CHARS,
                   url: str = "") -> tuple:
    """Bound an issue body for storage. Returns ``(text, truncated)``.

    ⛔A blind `body[:limit]` is the defect this replaces (review of PR #241,
      round 2). An issue whose acceptance criteria sat past the cap was stored
      as a non-empty body containing no AC — and every downstream check read
      that as "this issue has no acceptance criteria". The one artifact #239
      promises never to drop was dropped, and the pack reported itself healthy.

    Two rules, and both are load-bearing:

      1. **The AC crosses the cap.** It outranks prose, so it is carried
         verbatim even when it sits past the limit. The limit therefore bounds
         the prose retained, not the criteria — an AC longer than the whole cap
         is still stored whole, because a truncated bar to be judged against is
         worse than a large task row.
      2. **What is dropped is announced in the text.** The marker names the
         number of characters removed and where to read the original, so the
         omission is visible to whoever consumes the body next.

    The AC is located with the same regex `IssueProvider` uses to extract it.
    That sharing is deliberate: two different definitions of "the acceptance
    criteria section" is exactly how one of them silently loses it.
    """
    text = body or ""
    if len(text) <= limit:
        return text, False
    ac = IssueProvider.extract_ac_block(text)
    # Remove the AC from the prose so carrying it over cannot duplicate it.
    prose = text.replace(ac, "", 1) if ac else text
    kept = prose[:max(0, limit - len(ac))].rstrip()
    omitted = len(text) - len(kept) - len(ac)
    parts = [kept, _truncation_marker(omitted, url)]
    if ac:
        parts.append(ac)
    return "\n\n".join(p for p in parts if p), True


def body_is_truncated(ctx: dict, body: str = "") -> bool:
    """Whether this task's stored issue body is known to be incomplete.

    The flag written at ingest is authoritative; the marker is the fallback for
    a row some other producer wrote, since a body that carries the marker is
    incomplete no matter who capped it.
    """
    ctx = ctx or {}
    if ctx.get("issue_body_truncated"):
        return True
    return ISSUE_BODY_TRUNCATION_MARK in (body or ctx.get("issue_body") or "")


def fetch_issue_body(repo: str, issue: Optional[int],
                     timeout_s: float = ISSUE_BODY_FETCH_TIMEOUT_S) -> str:
    """Fetch an issue body via `gh`. Returns "" on any failure.

    Only used when the body was not persisted at ingest — `crew run` and
    manual enqueues never went through the watcher, so they have no stored
    body. Bounded by `timeout_s`; the caller treats "" as a degradation when
    an issue number exists, never as "the issue has no criteria".
    """
    if not repo or not issue:
        return ""
    try:
        r = subprocess.run(
            ["gh", "issue", "view", str(issue), "--repo", repo, "--json", "body"],
            capture_output=True, text=True, timeout=timeout_s)
        if r.returncode != 0:
            return ""
        return (json.loads(r.stdout or "{}").get("body") or "")
    except Exception:  # noqa: BLE001 — never break a dispatch on a lookup
        return ""


def _lookup_body(ctx: dict, issue, issue_body_fn) -> str:
    """One bounded attempt at the authoritative body. "" on any failure."""
    if issue_body_fn is not None:
        try:
            return (issue_body_fn(ctx.get("repo", ""), issue) or "").strip()
        except Exception:  # noqa: BLE001 — a lookup never breaks a dispatch
            return ""
    if issue:
        return fetch_issue_body(ctx.get("repo", ""), issue).strip()
    return ""


def resolve_issue_body(ctx: dict, *, issue_body_fn=None) -> tuple:
    """``(body, source)`` for this task's issue.

    Order matters and is deliberate:
      1. `ctx["issue_body"]` — persisted by the watcher at discovery, so the
         common path costs no network call and survives a GitHub outage;
      2. an injected `issue_body_fn` (tests, or a caller with its own source);
      3. a bounded `gh` lookup, for tasks that never went through ingest.

    ⛔Returns the source so the caller can tell "no issue" from "issue whose
      body we could not read". Those must not look the same: the second one
      means the acceptance criteria are missing and the pack has to say so.

    A *truncated* stored body is a third case, and it is the one that shipped
    broken (review of PR #241, round 2). `cap_issue_body` carries the AC across
    the cap, so a truncated body normally still holds it. When it does not, the
    text is known-incomplete and its silence about acceptance criteria proves
    nothing — so we spend one bounded lookup on the full body rather than let
    "capped past the AC" masquerade as "this issue has no AC".
    """
    ctx = ctx or {}
    stored = (ctx.get("issue_body") or "").strip()
    issue = ctx.get("issue") if isinstance(ctx.get("issue"), int) else None
    if stored:
        if not body_is_truncated(ctx, stored):
            return stored, "ingest"
        if IssueProvider.extract_ac(stored):
            # Capped, but the part that is judged against survived the cap.
            return stored, "ingest_truncated"
        full = _lookup_body(ctx, issue, issue_body_fn)
        if full:
            # Authoritative: whatever it says about acceptance criteria now
            # holds, including that there are none.
            return full, "refetched_full"
        return stored, "ingest_truncated_no_ac"
    body = _lookup_body(ctx, issue, issue_body_fn)
    if body:
        return body, "injected" if issue_body_fn is not None else "github"
    if issue_body_fn is not None or issue:
        return "", "lookup_failed"
    return "", "no_issue"


def _procedure_triggers(episodes: list, issue: Optional[int]) -> tuple:
    """`(outcome_signature, findings)` from prior work on this issue.

    These are exactly the signals #240's procedures trigger on: a recurring
    terminal outcome, and review findings that keep coming back. Taking them
    from persisted episodes means a procedure fires on evidence rather than on
    a guess about what this task might do.
    """
    sig, findings = "", []
    for ep in episodes or []:
        if issue and ep.get("issue") != issue:
            continue
        if not sig and (ep.get("outcome") or "").startswith("failed"):
            sig = ep["outcome"]
        findings.extend(str(f) for f in (ep.get("findings") or []))
    return sig, findings


#: A path-looking token inside issue text: at least one directory segment and
#: a short extension. Deliberately strict — a loose pattern would manufacture
#: scope out of prose, and a wrong module is worse than no module.
#: Bound on how much explicit scope one task may claim.
MAX_RESOLVED_SCOPE = 40


def resolve_task_scope(ctx: dict) -> tuple:
    """``(paths, modules)`` this task is about, best-effort and bounded.

    Scope comes from `ctx["modules"]`, `ctx["paths"]`, and `ctx["files"]` only.

    ⛔Missing scope is a real answer. It resolves to an empty list, and an empty
      list makes `Scope.matches` REJECT every module- or path-scoped rule. An
      unresolvable task must not be treated as matching everything: that is
      precisely the defect this function was added to close (review of PR #242,
      round 2), where a module-scoped rule reached every task in the repo.
    """
    from agent_crew.procedural_memory import normalise_module

    ctx = ctx or {}

    def _tokens(value) -> list:
        if isinstance(value, str):
            return [t.strip() for t in value.replace(",", " ").split() if t.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(t).strip() for t in value if str(t).strip()]
        return []

    paths = _tokens(ctx.get("paths")) + _tokens(ctx.get("files"))

    modules = [normalise_module(m) for m in _tokens(ctx.get("modules"))]
    modules.extend(normalise_module(p) for p in paths)

    return (_dedupe(paths)[:MAX_RESOLVED_SCOPE],
            _dedupe(m for m in modules if m)[:MAX_RESOLVED_SCOPE])


def _dedupe(items) -> list:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_matching_procedures(procedures_path: str, *, repo: str, task_type: str,
                             role: str, episodes: Optional[list] = None,
                             issue: Optional[int] = None,
                             paths: Optional[list] = None,
                             modules: Optional[list] = None) -> list:
    """Active, in-scope, triggered procedures for this task (#240 §4).

    ⛔Imported lazily and wrapped: procedural memory is derived governance and
      must never be able to break a dispatch. A failure here yields no
      procedures, not an exception.
    """
    if not procedures_path or not os.path.exists(procedures_path):
        return []
    try:
        from agent_crew import procedural_memory as _pm

        sig, findings = _procedure_triggers(episodes or [], issue)
        return _pm.match_procedures(
            _pm.load_procedures(procedures_path),
            repo=repo, task_type=task_type, role=role,
            paths=paths or [""], modules=modules or [],
            outcome_signature=sig, findings=findings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("context_pack: procedure matching failed: %s", exc)
        return []


def _record_shadow(shadow_path: str, matched: list, task_id: str) -> None:
    """Append one shadow record per matched procedure. Never raises.

    ⛔Recorded, never applied. Hard enforcement is only justifiable once these
      show an acceptable false-positive rate (#240 §5).
    """
    try:
        from agent_crew import procedural_memory as _pm

        os.makedirs(os.path.dirname(shadow_path) or ".", exist_ok=True)
        with open(shadow_path, "a") as f:
            for proc, reason in matched:
                rec = _pm.shadow_record(
                    proc, task_id=task_id, triggered=True,
                    would=proc.required_action or proc.prohibited_action
                    or proc.rule)
                rec["reason"] = reason
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("context_pack: shadow record failed: %s", exc)


def assemble_task_context(task_context: dict, *, project: str = "", repo: str = "",
                          lineage_contexts=()) -> dict:
    """Fill only missing issue/repo evidence from this task's known lineage."""
    from agent_crew.github import _repo_slug

    ctx = dict(task_context or {})

    def issue_number(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, str) and value.isdecimal():
            return int(value) or None
        return None

    issue = issue_number(ctx.get("issue"))
    for parent in lineage_contexts:
        if not isinstance(parent, dict):
            continue
        inherited = issue_number(parent.get("issue"))
        if issue is None and inherited is not None:
            issue = inherited
        if issue is not None and inherited == issue:
            for field in ("issue_body", "issue_title"):
                if not ctx.get(field) and parent.get(field):
                    ctx[field] = parent[field]
    if issue is not None:
        ctx["issue"] = issue
    # The dispatch checkout is verified by the server; context.repo is only
    # a fallback when a caller has no checkout to bind this pack to.
    slug = _repo_slug(repo) or _repo_slug(ctx.get("repo"))
    if slug:
        ctx["repo"] = slug
    if project:
        ctx["project"] = project
    return ctx


def build_pack_for_task(task_context: dict, *, task_id: str, task_type: str,
                        role: str, repo_path: str = "", branch: str = "",
                        episodes_path: str = "", procedures_path: str = "",
                        shadow_path: str = "", issue_body_fn=None,
                        project: str = "", repo: str = "", lineage_contexts=(),
                        budget: Optional[dict] = None,
                        extra_providers: Optional[list] = None,
                        mode: str = MODE_LEXICAL,
                        timeout_s: float = 10.0,
                        description: str = "") -> ContextPack:
    """Assemble the pack for one dispatch. Never raises.

    ⛔Fail-soft by contract: any failure yields a *degraded* pack that says so,
      never a silent empty one. A caller must be able to tell "nothing was
      relevant" from "retrieval broke".
    """
    ctx = assemble_task_context(task_context, project=project, repo=repo,
                                lineage_contexts=lineage_contexts)
    issue = ctx.get("issue") if isinstance(ctx.get("issue"), int) else None
    body, body_source = resolve_issue_body(ctx, issue_body_fn=issue_body_fn)
    title = ctx.get("issue_title", "") or ""
    query = RetrievalQuery(
        task_id=task_id, task_type=task_type, role=role,
        repo=ctx.get("repo", "") or "", project=ctx.get("project", "") or "",
        repo_path=repo_path,
        issue_number=issue, issue_title=title, issue_body=body, branch=branch,
        keywords=keywords_from(title, body),
        retry_of=str(ctx.get("retry_of") or ""),
        fix_round=_ctx_int(ctx.get("fix_round")),
        description=str(description or ctx.get("description") or ""),
        review_task_id=str(ctx.get("prev_task_id") or ""),
        review_findings=_ctx_findings(ctx.get("review_findings")),
        pr_number=_ctx_int(ctx.get("pr_number")) or None,
    )
    providers = [IssueProvider(), LinkedReviewProvider(), LexicalRepoProvider()]
    memory_db = os.getenv("AGENT_CREW_SHADOW_MEMORY_DB", "").strip()
    if memory_db:
        providers.append(FailurePatternProvider(os.path.expanduser(memory_db)))
    if forge_enabled():
        providers.append(ForgeProvider())
    episodes = load_episodes(episodes_path) if episodes_path else []
    if episodes_path:
        providers.append(EpisodicProvider(episodes))
    # #240 (review-2016dcf3): actually load persisted procedures. Without this
    # the feature existed only in tests that instantiated the provider by
    # hand — no active procedure could reach a real dispatch and no shadow
    # telemetry ever accrued.
    # #240 (review-1d2e7467): resolve what this task is ABOUT before matching.
    # `modules` is a declared scope dimension; leaving it unresolved meant a
    # module-scoped rule was in scope for every task in the repo. Resolving
    # `paths` from the same signals fixes the mirror-image defect on that
    # dimension, which was dead rather than over-broad.
    _scope_paths, _scope_modules = resolve_task_scope(ctx)
    matched = load_matching_procedures(
        procedures_path, repo=ctx.get("repo", "") or "", task_type=task_type,
        role=role, episodes=episodes, issue=issue,
        paths=_scope_paths, modules=_scope_modules)
    if matched:
        providers.append(ProcedureProvider(matched))
    providers.extend(extra_providers or [])
    try:
        pack = plan_pack(query, providers,
                         budget=budget or budget_for(role),
                         mode=MODE_HYBRID if forge_enabled() else mode,
                         timeout_s=timeout_s)
        # ⛔The acceptance criteria are the one thing #239 promises never to
        #   drop. If this task HAS an issue but we could not read its body, the
        #   AC is missing and the pack must say so — a silently AC-less pack
        #   that reports itself healthy is exactly the failure this guard
        #   exists to prevent (review of PR #241).
        if issue and body_source == "lookup_failed":
            pack.degraded = True
            pack.degraded_reason = "; ".join(filter(None, [
                pack.degraded_reason,
                f"issue #{issue} body unavailable — acceptance criteria are "
                f"NOT in this pack; read the issue before relying on it",
            ]))
        elif body_source == "ingest_truncated_no_ac":
            # Known-incomplete text with no AC in it, and the full body could
            # not be read. "The issue has no acceptance criteria" is exactly
            # the conclusion we are NOT entitled to draw here, so the pack says
            # what it actually knows instead of implying completeness.
            pack.degraded = True
            pack.degraded_reason = "; ".join(filter(None, [
                pack.degraded_reason,
                f"issue #{issue} body was truncated at ingest and the retained "
                f"text has no acceptance-criteria section; the AC may exist "
                f"beyond the cap — read the issue before relying on this pack",
            ]))
        elif issue and body and not any(a.artifact_type == TYPE_AC
                                        for a in pack.items):
            # Body present but no AC heading found. Not a failure — many
            # issues have none — so it is stated, not flagged as degraded.
            logger.info("context_pack: issue #%s has no acceptance-criteria "
                        "section", issue)
            if not IssueProvider.extract_ac(body) and not body_is_truncated(ctx, body):
                for artifact in pack.items:
                    if artifact.artifact_type == TYPE_ISSUE:
                        artifact.provenance += "; no_ac=true"
        if matched and shadow_path:
            _record_shadow(shadow_path, matched, task_id)
        return pack
    except Exception as exc:  # noqa: BLE001
        pack = ContextPack(task_id=task_id, role=role, mode=mode,
                           budget=budget or budget_for(role))
        pack.degraded = True
        pack.degraded_reason = f"pack build failed: {exc}"
        logger.warning("context_pack: build failed for %s: %s", task_id, exc)
        return pack


class ProcedureProvider(RetrievalProvider):
    """Active procedures from #240, matched to this task.

    Two separate mechanisms keep a rule from overruling the truth, and they
    are worth not confusing:
      - the issue and its AC are **mandatory**, and mandatory items sort ahead
        of everything else regardless of type rank;
      - `_TYPE_RANK` is what puts procedures below the *non-mandatory*
        authoritative types (ADR, spec, code, test).
    Together they deliver #240's non-goal: derived governance never outranks
    current code or the acceptance criteria. Each item states why it matched;
    an inclusion without a stated reason is not allowed in.
    """

    name = "procedural"
    version = 1

    def __init__(self, matched: Optional[list] = None):
        # (procedure, reason) pairs, already scoped and triggered by
        # procedural_memory.match_procedures().
        self._matched = matched or []

    def retrieve(self, query: RetrievalQuery) -> list:
        out = []
        for proc, reason in self._matched:
            hard = proc.enforcement == "hard"
            out.append(Artifact(
                artifact_id=f"procedure:{proc.key}",
                uri=f"procedure://{proc.procedure_id}/v{proc.version}",
                artifact_type=TYPE_PROCEDURE,
                revision=str(proc.version),
                score=1.0 + (1.0 if hard else 0.0),
                score_components={"matched": 1.0, "hard": 1.0 if hard else 0.0},
                provenance=f"procedure {proc.key}: {reason}",
                freshness=FRESH,
                subject_key=f"procedure:{proc.procedure_id}",
                excerpt=proc.render(),
            ))
        return out
