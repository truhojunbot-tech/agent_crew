"""Render the most recent completed review of this repository and PR at dispatch."""
import json
from contextlib import closing, nullcontext

from agent_crew.github import _repo_slug
from agent_crew.memory_capture import _redact
from agent_crew.protocol import normalize_pr_number
from agent_crew.queue import is_sqlite_locked_error

_LIMIT = 12_000
_CUT = "\n> [truncated]"


def prior_review_findings(queue, task, repo, *, conn=None, before=None):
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
                return None, dict(absent, reason="no_prior_review")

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
