"""Select and quote review history at dispatch."""
import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing, nullcontext
from time import monotonic

from agent_crew import github, limits
from agent_crew.github import _repo_slug
from agent_crew.memory_capture import _redact
from agent_crew.protocol import normalize_pr_number
from agent_crew.queue import is_sqlite_locked_error

_LIMIT = 12_000
_CUT = "\n> [truncated]"

REVIEW_CONTRACT = (
    "Review the whole PR at this commit against its issue and design, not only the delta. "
    "In proportion to the risk of the change, check:\n"
    "1. Purpose: does it do what the issue asks, all of it, and nothing else?\n"
    "2. Invariants: which rules must always hold here, and does each still hold?\n"
    "3. State changes: every state it writes, including interruption, retry, repeat and two runs at once.\n"
    "4. Failure cases: bad or missing input, a dependency that fails or is slow, a partial write.\n"
    "5. Regressions: callers, stored data and settings that worked before.\n"
    "6. End to end: follow one real case from the entry point to the final effect.\n"
    "For each defect name the cause, look for the same cause on the other paths of this change, "
    "and list those places in the same finding.\n"
    "Report ALL findings in this ONE verdict, each with file:line and the expected fix. "
    "Check all prior findings on this PR. Later rounds may raise only issues introduced by later commits, "
    "or must state why they were not visible. On approve, state that no known findings remain.\n"
    "End every finding with exactly one label:\n"
    "[origin: INTRODUCED] this PR brought it in (first review), or a commit after the last review did\n"
    "[origin: MISSED] it was already in a commit that was reviewed before, and no review named it\n"
    "[origin: NEW_EVIDENCE] older, but only a new test result, live reading or reproduction shows it\n"
    "[origin: SCOPE_CHANGE] the issue, design or request changed\n"
    "[origin: UNKNOWN] none of these can be shown\n"
    "The label is only recorded. It never changes the verdict."
)


def review_findings(queue, task, repo, *, conn=None, before=None, pull=None, files=None,
                    file_seconds=0, lookup_seconds=None):
    """Return (optional prompt block, event fields). Never require history to dispatch."""
    absent = {"prior_review_task_id": None}
    try:
        repo = _repo_slug(repo).lower()
        pr = normalize_pr_number(task.context.get("pr_number") or task.pr_number)
        if not repo:
            return None, dict(absent, reason="unknown_repo")
        if pr is None:
            return None, dict(absent, reason="unknown_pr")

        # ChatGPT already holds a read snapshot. Pane dispatch uses the timestamp
        # recorded with its nonce, never a later wall-clock sample.
        with nullcontext(conn) if conn is not None else closing(queue._connect()) as db:
            rows = db.execute("""
                SELECT t.task_id, t.verdict, t.findings, json_extract(t.context, '$.repo'),
                       a.repo_url, max(coalesce(t.result_posted_at, 0),
                                       coalesce(t.status_changed_at, 0)) AS ended
                FROM tasks t LEFT JOIN task_attribution a USING (task_id)
                WHERE t.task_type='review' AND t.status='completed' AND t.task_id != :id
                  AND json_valid(t.context)
                  AND trim(coalesce(json_extract(t.context, '$.pr_number'), t.pr_number),
                           '# ') = :pr
                  AND ended > 0 AND ended < coalesce(:before,
                      (SELECT dispatched_at FROM tasks WHERE task_id=:id))
                ORDER BY ended DESC, t.rowid DESC
            """, {"id": task.task_id, "pr": str(pr), "before": before})
            for source, verdict, raw, declared, remote, _ in rows:
                if _repo_slug(str(declared or remote or "")).lower() == repo:
                    break
            else:
                event = dict(absent, reason="no_prior_review")
                if task.context.get("fix_round"):
                    return None, event
                block, event["same_file"] = _same_file(
                    db, task, repo, pr, before, pull, files, file_seconds,
                    lookup_seconds or same_file_limit(queue))
                return block, event

        if verdict != "request_changes":
            return None, dict(absent, reason="approved" if verdict == "approve" else "no_verdict")
        findings = json.loads(raw) if raw is not None else None
        if isinstance(findings, str):
            findings = [findings]
        if findings is None:
            return None, dict(absent, reason="empty")
        if not isinstance(findings, list) or not all(isinstance(f, str) for f in findings):
            return None, dict(absent, reason="malformed")
        lines = [line for f in findings if f.strip() for line in ("- " + _redact(f)).splitlines()]
        if not lines:
            return None, dict(absent, reason="empty")
        round_no = task.context.get("fix_round")
        label = f"round {round_no}, " if round_no else ""
        block = (f"PRIOR REVIEW FINDINGS ({label}from {source}) - verify each is resolved at the "
                 "current head; state per finding resolved/unresolved:\n"
                 + "\n".join("> " + line for line in lines))
        block.encode()  # Reject unpaired surrogates before either sender encodes the prompt.
        reason = "shown"
        if len(block) > _LIMIT:
            block, reason = block[:_LIMIT - len(_CUT)] + _CUT, "truncated"
        return block, {"prior_review_task_id": source, "reason": reason}
    except (ValueError, TypeError):
        return None, dict(absent, reason="malformed")
    except Exception as exc:  # noqa: BLE001 - optional history must never abort dispatch
        return None, dict(absent, reason="locked" if is_sqlite_locked_error(exc) else "read_error")


def same_file_enabled():
    return os.getenv("AGENT_CREW_SAME_FILE_FINDINGS", "on").strip().lower() not in {
        "0", "no", "off", "false"}


def same_file_limit(queue):
    return (limits.get_limit(os.path.dirname(queue.db_path), "same_file_lookup_seconds")
            if same_file_enabled() else None)


def _candidates(db, task, repo, pr, before):
    rows = db.execute("""
        SELECT t.task_id, coalesce(json_extract(t.context, '$.pr_number'), t.pr_number),
               t.findings, json_extract(t.context, '$.repo'), a.repo_url,
               max(coalesce(t.result_posted_at, 0), coalesce(t.status_changed_at, 0)) AS ended
        FROM tasks t LEFT JOIN task_attribution a USING (task_id)
        WHERE t.task_type='review' AND t.status='completed' AND t.verdict='request_changes'
          AND json_valid(t.context) AND t.task_id != :id AND ended > 0
          AND ended < coalesce(:before, (SELECT dispatched_at FROM tasks WHERE task_id=:id))
        ORDER BY ended DESC, t.rowid DESC
    """, {"id": task.task_id, "before": before})
    for source, number, raw, declared, remote, _ in rows:
        if _repo_slug(str(declared or remote or "")).lower() != repo:
            continue
        try:
            other = normalize_pr_number(number)
            if not other or other == pr:
                continue
            items = json.loads(raw)
            if isinstance(items, str):
                items = [items]
            if isinstance(items, list) and all(isinstance(f, str) for f in items):
                "".join(items).encode()  # Reject malformed Unicode before ranking the row.
                for finding in items:
                    yield other, source, finding
        except (TypeError, ValueError, RecursionError, OverflowError):
            continue


def _terms(text):
    return set(re.findall(r"\w{3,}", text.lower()))


def _unique_names(repo, sha, files, deadline):
    """Only a complete tree at this head can establish basename uniqueness."""
    if not sha or monotonic() >= deadline:
        return set()
    tree = github._landing_api(f"repos/{repo}/git/trees/{sha}?recursive=1", deadline - monotonic())
    if not tree or tree.get("truncated") is not False:
        return set()
    blobs = {item["path"] for item in tree["tree"] if item["type"] == "blob"}
    counts = Counter(path.rsplit("/", 1)[-1] for path in blobs)
    return {name for path in blobs.intersection(files)
            if counts[name := path.rsplit("/", 1)[-1]] == 1}


def _same_file(db, task, repo, pr, before, pull, files, file_seconds, lookup_seconds):
    def skip(reason):
        return None, {"reason": reason, "review_task_ids": []}

    if lookup_seconds is None:
        return skip("disabled")
    if file_seconds >= lookup_seconds:
        return skip("timeout")
    deadline = monotonic() + lookup_seconds - file_seconds
    try:
        candidates = list(_candidates(db, task, repo, pr, before))
        if monotonic() >= deadline:
            return skip("timeout")
        if not candidates:
            return skip("no_match")
        if pull is None:  # Pane. ChatGPT already read both for the request.
            pull = github._landing_api(f"repos/{repo}/pulls/{pr}", deadline - monotonic())
            files = []
            for page in github._pull_file_pages(repo, pr, lookup_seconds, deadline=deadline):
                if page is None:
                    files = None
                    break
                files.extend(entry["filename"] for entry in page)
        if monotonic() >= deadline:
            return skip("timeout")
        if not files or not pull or pull.get("changed_files", len(files)) != len(files):
            return skip("files_unavailable")
        sha = (pull.get("head") or {}).get("sha")
        if task.context.get("reviewed_sha") and task.context["reviewed_sha"] != sha:
            return skip("head_mismatch")

        paths = {path for path in files if "/" in path}
        names = {path.rsplit("/", 1)[-1] for path in files}
        names -= {"__init__.py", "README.md", "conftest.py"}
        if not paths and not names:
            return skip("no_match")
        pattern = re.compile(r"(?<![\w./\\-])(?:\./)?(" +
                             "|".join(map(re.escape, sorted(paths | names))) +
                             r")(?![\w/\\-]|\.[\w.])")
        queries = [_terms(text or "") for text in (pull.get("title"), pull.get("body"), " ".join(files))]
        unique = None
        best = {}
        for other, source, finding in candidates:
            if monotonic() >= deadline:
                return skip("timeout")
            matches = set(pattern.findall(finding))
            if not matches & paths:
                if not matches & names:
                    continue
                if unique is None:
                    unique = _unique_names(repo, sha, files, deadline)
                if not matches & unique:
                    continue
            # Score each field separately so a long PR body cannot drown out the title.
            words = _terms(finding)
            score = sum(len(q & words) / max(1, len(q) * len(words)) ** 0.5 for q in queries)
            if other not in best or score > best[other][0]:
                best[other] = score, source, finding

        if monotonic() >= deadline:
            return skip("timeout")
        if not best:
            return skip("no_match")
        lines = ["PAST FINDINGS ON THESE FILES (other PRs, check whether the same defect exists here)"]
        ids = []
        for other in sorted(best, key=lambda n: -best[n][0])[:3]:
            _, source, finding = best[other]
            ids.append(source)
            text = _redact(finding)
            lines.extend("> " + line for line in f"PR #{other} ({source})\n{text[:4000]}".splitlines())
            if len(text) > 4000:
                lines.append("> [truncated]")
        return "\n".join(lines), {"reason": "shown", "review_task_ids": ids}
    except sqlite3.Error:
        return skip("read_error")
    except Exception:  # noqa: BLE001 - optional history cannot prevent dispatch
        return skip("timeout" if monotonic() >= deadline else "files_unavailable")
