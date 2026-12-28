"""Capture terminal evidence into ADR-001's existing store.

This module only writes observations. It does not promote procedures or enable
``AGENT_CREW_ADR001_MEMORY_ENABLED``. Callers decide whether capture is enabled.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import threading
from collections import deque
from contextlib import closing, nullcontext
from datetime import datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

from agent_crew.context_identity import record_context_event
from agent_crew.memory_runtime import (
    MemoryRecord,
    MemoryScope,
    SQLiteMemoryStorage,
    ingest_blackboard_entry,
    shadow_sqlite_timeout_seconds,
)

logger = logging.getLogger(__name__)


CANONICAL_PROJECTS = frozenset({
    "alfred", "agent_crew", "quota-ops", "quota-core", "alpha_engine", "halla",
    "btc-quant-engine",
    "agent_council", "apify-forge", "claude_autonomous_trader", "ht-8004",
})
_WARNED_UNKNOWN_PROJECTS: set[str] = set()
_ALIASES = {"agent-crew": "agent_crew", "agent crew": "agent_crew",
            "truhojunbot-tech/agent_crew": "agent_crew",
            "alpha-engine": "alpha_engine", "alpha engine": "alpha_engine",
            "quota_ops": "quota-ops", "quota ops": "quota-ops",
            "quota_core": "quota-core", "quota core": "quota-core"}
_REPO_DISAMBIGUATION = {"quota": frozenset({"quota-ops", "quota-core"})}


def _project_catalog() -> tuple[frozenset[str], dict[str, str], dict[str, frozenset[str]]]:
    """Read an optional complete project catalog; preserve fleet defaults if unset/invalid.

    AGENT_CREW_MEMORY_PROJECTS_JSON accepts an object with ``projects`` (list),
    ``aliases`` (name-to-project object), and ``repo_disambiguation``
    (name-to-list-of-projects object). A configured catalog replaces the defaults.
    """
    raw = (os.environ.get("AGENT_CREW_MEMORY_PROJECTS_JSON") or "").strip()
    defaults = (CANONICAL_PROJECTS, _ALIASES, _REPO_DISAMBIGUATION)
    if not raw:
        return defaults
    try:
        config = json.loads(raw)
        if not isinstance(config, dict):
            raise ValueError("catalog must be an object")
        names = config["projects"]
        aliases = config["aliases"]
        disambiguation = config["repo_disambiguation"]
        if (not isinstance(names, list) or not names or
                not all(isinstance(name, str) and name.strip() for name in names) or
                not isinstance(aliases, dict) or not isinstance(disambiguation, dict)):
            raise ValueError("invalid projects, aliases, or repo_disambiguation")
        projects = frozenset(name.strip().lower() for name in names)
        if not all(isinstance(key, str) and key.strip() and isinstance(value, str)
                   and value.strip().lower() in projects for key, value in aliases.items()):
            raise ValueError("alias target is not a configured project")
        mapped = {key.strip().lower(): value.strip().lower()
                  for key, value in aliases.items()}
        choices = {}
        for key, values in disambiguation.items():
            if (not isinstance(key, str) or not key.strip() or not isinstance(values, list)
                    or not values or not all(isinstance(value, str) and value.strip().lower()
                                              in projects for value in values)):
                raise ValueError("invalid repository disambiguation")
            choices[key.strip().lower()] = frozenset(value.strip().lower()
                                                       for value in values)
        return projects, mapped, choices
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("invalid AGENT_CREW_MEMORY_PROJECTS_JSON; using defaults: %s", exc)
        return defaults


def _optional_generation(value) -> int | None:
    """Zero is the existing context identity sentinel for an unknown generation."""
    try:
        generation = int(value)
        return generation if generation > 0 else None
    except (TypeError, ValueError):
        return None


def _optional_issue(value) -> str:
    """Only an existing scalar issue identifier can become scope identity."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    return str(value).strip()


def canonical_project(name: str, *, repo: str = "", own_project: str = "") -> str:
    """Resolve one owner/bot name; ambiguous Quota requires a repository.

    ``own_project`` is the calling server's configured identity. It is accepted
    without a catalog entry (#1504); every other name is still checked. The
    catalog is consulted first, so an alias keeps its one canonical spelling,
    and a name that needs disambiguation stays ambiguous even as an own name.
    """
    token = str(name or "").strip().lower()
    projects, aliases, disambiguation = _project_catalog()
    if token in projects:
        return token
    if token in aliases:
        return aliases[token]
    if token in disambiguation:
        parts = [part.lower().removesuffix(".git")
                 for part in urlparse(str(repo or "")).path.split("/") if part]
        matches = {part for part in parts if part in disambiguation[token]}
        if len(matches) == 1:
            return matches.pop()
    elif token and token == str(own_project or "").strip().lower():
        return token
    raise ValueError(f"unknown or ambiguous memory project: {name!r} (repo={repo!r})")


def capture_task_outcome(storage: SQLiteMemoryStorage, *, project: str, repo: str,
                         task_id: str, status: str, summary: str,
                         verdict: str = "", pr_number: int | None = None,
                         predecessor_task_ids: tuple[str, ...] = (),
                         issue: str = "", worktree: str = "",
                         provider_session: str = "",
                         context_generation: int | None = None,
                         own_project: str = "") -> list[MemoryRecord]:
    """Idempotent raw outcome and optional decision/failure evidence."""
    canonical = canonical_project(project, repo=repo, own_project=own_project)
    if not task_id or status not in {"completed", "failed", "needs_human", "timed_out"}:
        raise ValueError("task outcome requires a terminal task id and status")
    value = {"task_id": task_id, "status": status, "summary": (summary or "")[:600],
             "verdict": verdict or "", "pr_number": pr_number,
             "project": canonical, "predecessor_task_ids": list(predecessor_task_ids),
             "source_ref": f"crew-task:{canonical}:{task_id}"}
    layers = ["episodic", "decision"]
    if status in {"failed", "needs_human", "timed_out"}:
        layers.append("failure_pattern")
    scope = MemoryScope(project=canonical, task_id=task_id, issue=_optional_issue(issue),
                        worktree=str(worktree or ""),
                        provider_session=str(provider_session or ""),
                        context_generation=_optional_generation(context_generation))
    records = [MemoryRecord(layer, f"task:{task_id}:{layer}", value, scope)
               for layer in layers]
    storage.put_many_shadow(records, retire_keys=(f"task:{task_id}:failure_pattern",)
                            if status == "completed" else ())
    return records


def _task_context(raw: object) -> dict:
    """Legacy task contexts may be malformed; shadow recall must stay optional."""
    try:
        context = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return context if isinstance(context, dict) else {}


def task_lineage(db_path: str, task_id: str, *,
                 include_same_pr: bool = True) -> tuple[tuple[str, ...], int | None]:
    """Read the causal predecessor chain, optionally adding earlier PR tasks."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=shadow_sqlite_timeout_seconds())) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT rowid, project, context, pr_number FROM tasks WHERE task_id=?",
            (task_id,),
        ).fetchone()
        if row is None:
            return (), None
        context = _task_context(row["context"])
        pr_number = row["pr_number"] or context.get("pr_number")
        predecessors: list[str] = []
        seen = {task_id}
        parent = context.get("prev_task_id")
        while isinstance(parent, str) and parent and parent not in seen:
            seen.add(parent)
            previous = db.execute(
                "SELECT project, context FROM tasks WHERE task_id=?", (parent,),
            ).fetchone()
            if previous is None:
                # A declared predecessor that has disappeared is still required
                # context; recall must observe a miss instead of reporting NULL.
                predecessors.append(parent)
                break
            if previous["project"] != row["project"]:
                break
            predecessors.append(parent)
            parent = _task_context(previous["context"]).get("prev_task_id")
        if pr_number and include_same_pr:
            # rowid is insertion order; it excludes this task and later work
            # even when several tasks have the same created_at timestamp.
            for previous in db.execute(
                "SELECT task_id FROM tasks WHERE project=? "
                "AND COALESCE(pr_number,CASE WHEN json_valid(context) "
                "THEN json_extract(context,'$.pr_number') END)=? "
                "AND rowid<? AND status IN ('completed','failed','needs_human','timed_out') "
                "ORDER BY rowid DESC",
                (row["project"], pr_number, row["rowid"]),
            ):
                if previous["task_id"] not in seen:
                    seen.add(previous["task_id"])
                    predecessors.append(previous["task_id"])
        return tuple(predecessors), pr_number


# Match the ADR-001 owner-channel token shapes before truncating excerpts.
_SECRET = re.compile(
    r"ghp_[A-Za-z0-9]{36}(?![A-Za-z0-9])|github_pat_[A-Za-z0-9_]{22,}"
    r"|sk-(?:ant|proj)-[A-Za-z0-9_-]{20,}|(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"
    r"|xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}(?![0-9A-Z])"
    r"|(?<![0-9])\d{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"
    r"|-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"
    r"(?:[\s\S]*?-----END (?:[A-Z0-9]+ )?PRIVATE KEY-----)?"
)


def _redact(value):
    if isinstance(value, str):
        return _SECRET.sub("[REDACTED]", value)
    if isinstance(value, dict):
        return {_redact(k): _redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def capture_task_outcome_record(storage: SQLiteMemoryStorage, db_path: str,
                                task_id: str, *, write: bool = True,
                                source_db: sqlite3.Connection | None = None,
                                own_project: str = "") -> MemoryRecord | None:
    """Store one terminal crew outcome as project-wide, retrievable evidence.

    The task database is read only here. The key identifies the observation,
    so replaying a backfill cannot create duplicate memory rows.
    """
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    connection = (nullcontext(source_db) if source_db is not None else
                  closing(sqlite3.connect(uri, uri=True,
                                          timeout=shadow_sqlite_timeout_seconds())))
    with connection as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT task_id,task_type,description,context,status,project,summary,"
            "verdict,findings,pr_number FROM tasks WHERE task_id=?", (task_id,),
        ).fetchone()
        if row is None or row["status"] not in {
                "completed", "failed", "needs_human", "timed_out"}:
            return None
        context = _task_context(row["context"])
        lineage = [row]
        seen = {task_id}
        parent = context.get("prev_task_id")
        while isinstance(parent, str) and parent and parent not in seen:
            seen.add(parent)
            previous = db.execute(
                "SELECT task_id,task_type,description,context,status,project,summary,"
                "verdict,findings,pr_number FROM tasks WHERE task_id=?", (parent,),
            ).fetchone()
            if previous is None or canonical_project(
                    previous["project"] or Path(db_path).parent.name,
                    own_project=own_project) != canonical_project(
                    row["project"] or Path(db_path).parent.name, own_project=own_project):
                break
            lineage.append(previous)
            parent = _task_context(previous["context"]).get("prev_task_id")
        root = lineage[-1]
        root_context = _task_context(root["context"])
        issue = _optional_issue(context.get("issue") or root_context.get("issue")
                                or context.get("issue_number") or root_context.get("issue_number"))
        pr_number = row["pr_number"] or context.get("pr_number") or root["pr_number"]
        try:
            pr_number = int(pr_number) if pr_number else None
        except (TypeError, ValueError):
            pr_number = None
        merge_state = ""
        if pr_number:
            try:
                merged = db.execute(
                    "SELECT state FROM external_op WHERE op_key=?",
                    (f"merge:pr:{pr_number}",),
                ).fetchone()
                if merged and merged["state"] == "done":
                    merge_state = "merged"
            except sqlite3.OperationalError:
                pass  # Older crew databases have no merge receipts.
        if row["task_type"] != "review" and merge_state != "merged":
            return None
    project = canonical_project(row["project"] or Path(db_path).parent.name,
                                repo=str(context.get("repo") or ""), own_project=own_project)
    try:
        findings = json.loads(row["findings"] or "[]")
    except (TypeError, ValueError):
        findings = row["findings"] or []
    value = {
        "kind": "task_outcome", "task_id": task_id, "task_type": row["task_type"],
        "status": row["status"], "description": row["description"],
        "summary": row["summary"] or "", "verdict": row["verdict"] or "",
        "findings": findings, "project": project,
        "lineage_root_task_id": root["task_id"], "issue": issue,
        "pr_number": pr_number, "merge_state": merge_state,
        "pr_title": str(context.get("pr_title") or root_context.get("pr_title") or ""),
        "source_refs": ([f"{project} issue #{issue}"] if issue else []) +
                       ([f"{project} PR #{pr_number}"] if pr_number else []),
        "source_ref": f"crew-task:{project}:{task_id}",
    }
    if _SECRET.search(task_id):
        raise ValueError("secret in task identity")
    record = MemoryRecord("episodic", f"task_outcome:{project}:{task_id}", _redact(value),
                          MemoryScope(project=project))
    if write:
        storage.put_many_shadow([record])
    return record


# Leave half a second of the five-second lock budget for commit or rollback.
_BACKFILL_WRITE_SECONDS = 4.5


def backfill_task_outcomes(storage: SQLiteMemoryStorage,
                           task_dbs: list[str], *, batch_size: int = 100,
                           own_project: str = "") -> int:
    """Replay terminal tasks from explicit crew DB paths; return changed rows."""
    storage._require_writable("backfill_task_outcomes")
    changed = 0
    for db_path in task_dbs:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db, closing(
                sqlite3.connect(storage.path)) as memory:
            storage._ensure_revision_columns(memory)
            storage._revision_columns = True
            memory.commit()
            meta = storage._family_meta(memory)
            db.row_factory = sqlite3.Row
            task_ids = [row[0] for row in db.execute(
                "SELECT task_id FROM tasks WHERE status IN "
                "('completed','failed','needs_human','timed_out') ORDER BY rowid")]
            batches: dict[str, list[MemoryRecord]] = {}
            for task_id in task_ids:
                try:
                    record = capture_task_outcome_record(storage, db_path, task_id,
                                                         write=False, source_db=db,
                                                         own_project=own_project)
                    if record is None:
                        continue
                    project = record.scope.project
                    heads = storage._family_rows(memory, record.key, layer=record.layer,
                                                 project=project, meta=meta)
                except ValueError as exc:
                    logger.warning("task outcome backfill skipped %s: %s", _redact(task_id), exc)
                    continue
                if not heads or json.loads(heads[0][2]) != record.value:
                    changed += 1
                    batch = batches.setdefault(record.scope.project, [])
                    batch.append(record)
                    if len(batch) >= batch_size:
                        storage.put_many_shadow(batch, write_budget_seconds=_BACKFILL_WRITE_SECONDS)
                        batch.clear()
            for batch in batches.values():
                if batch:
                    storage.put_many_shadow(batch, write_budget_seconds=_BACKFILL_WRITE_SECONDS)
    return changed


def _pointer_text(text: str, limit: int) -> str:
    """Trim a UTF-8 field without splitting a multibyte character."""
    return text.encode("utf-8")[:max(limit, 0)].decode("utf-8", errors="ignore")


def capture_document_pointer(storage: SQLiteMemoryStorage, *, repo: str,
                             project: str, path: str, commit: str,
                             content: str, write: bool = True,
                             source_state: str = "committed",
                             own_project: str = "") -> MemoryRecord:
    """Write a small decision-document pointer, not the source contents."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("document repo must be an owner/repo slug")
    if (not path or path.startswith("/") or ".." in Path(path).parts or
            len(path.encode("utf-8")) > 300):
        raise ValueError("document path must be a short repository-relative path")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("document commit must be a full Git SHA")
    canonical = canonical_project(project, repo=repo, own_project=own_project)
    if _SECRET.search(repo) or _SECRET.search(path):
        raise ValueError("secret in document identity")
    clean = _redact(content)
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    heading = next((line.lstrip("# ").strip() for line in lines
                    if line.startswith("#")), "")
    title = _pointer_text(heading or Path(path).stem.replace("_", " "),
                          min(100, 398 - len(path.encode("utf-8"))))
    summary = next((line for line in lines if line != heading and not line.startswith("#")), "")
    if path.endswith(".json"):
        try:
            document = _redact(json.loads(content))
            summary = str(next((document[key] for key in ("summary", "decision", "verdict", "pass_if")
                                if key in document), summary)) if isinstance(document, dict) else summary
        except (TypeError, ValueError):
            pass
    summary = _pointer_text(" ".join(summary.split()), 200)
    allowance = 400 - len(path.encode("utf-8")) - len(title.encode("utf-8")) - 2
    body = f"{title}\n{_pointer_text(summary, allowance)}\n{path}"
    value = {"kind": "doc_pointer", "project": canonical, "repo": repo,
             "path": path, "commit": commit, "title": title,
             "summary": _pointer_text(summary, allowance), "body": body,
             "source_ref": f"{repo}:{path}@{commit}", "source_state": source_state,
             "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    record = MemoryRecord("episodic", f"doc:{repo}:{path}@{commit}", value,
                          MemoryScope(project=canonical))
    if write:
        storage.put_many_shadow([record])
    return record


def _decision_document_path(path: str, patterns: tuple[str, ...] = ()) -> bool:
    """Select committed governance, ADR, spec, prereg, and verdict sources."""
    return (path == "CLAUDE.md" or any(fnmatchcase(path, p) for p in patterns) or
            (path.startswith(("governance/adr/", "docs/decisions/", "docs/specs/"))
             and path.endswith(".md")) or
            (path.startswith("docs/research/") and "prereg" in path.lower()
             and path.endswith(".md")) or
            (path.startswith("research/verdicts/") and path.endswith(".json")))


def backfill_document_pointers(storage: SQLiteMemoryStorage,
                               repos: list[tuple[str, str]],
                               explicit_files: dict[str, set[str]] | None = None,
                               historic_files: dict[str, list[tuple[str, str]]] | None = None,
                               *, doc_patterns: dict[str, list[str]] | None = None,
                               batch_size: int = 100, own_project: str = "") -> int:
    """Idempotently scan explicit Git repositories and capture committed docs.

    A later committed file revision gets its own key. Explicit untracked files
    use the repo snapshot commit and are marked as working files; unchanged
    content keeps its existing pointer across unrelated commits. Sources are
    only read.
    """
    storage._require_writable("backfill_document_pointers")
    changed = 0
    with closing(sqlite3.connect(storage.path)) as memory:
        storage._ensure_revision_columns(memory)
        storage._revision_columns = True
        memory.commit()
        for repo, root in repos:
            root_path = Path(root).expanduser().resolve()
            def git(*args: str, root=root_path) -> str:
                return subprocess.check_output(
                    ["git", "-C", str(root), *args], text=True,
                    stderr=subprocess.DEVNULL, timeout=30).strip()

            # Pin the published snapshot for the entire scan, even if another
            # worktree fetches while we read individual file revisions.
            for candidate in ("origin/HEAD", "origin/main", "origin/master", "HEAD"):
                try:
                    ref = git("rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}")
                    break
                except subprocess.CalledProcessError:
                    continue
            else:
                raise ValueError(f"no committed Git ref in {root_path}")
            project = canonical_project(repo.rsplit("/", 1)[-1], repo=repo,
                                        own_project=own_project)
            tracked = set(git("ls-tree", "-r", "--name-only", ref).splitlines())
            patterns = tuple((doc_patterns or {}).get(repo, ()))
            paths = sorted({path for path in tracked if _decision_document_path(path, patterns)} |
                           (explicit_files or {}).get(repo, set()))
            sources = [(path, ref) for path in paths]
            sources.extend((path, revision) for path, revision in
                           (historic_files or {}).get(repo, []))
            batch: list[MemoryRecord] = []
            for path, source_ref in sources:
                if (not path or path.startswith("/") or ".." in Path(path).parts):
                    raise ValueError(f"invalid explicit document path: {path!r}")
                source_state = "committed" if source_ref != ref or path in tracked else "working_file"
                if source_state == "committed":
                    if source_ref == ref:
                        commit = git("log", "-1", "--format=%H", ref, "--", path)
                    else:
                        commit = git("rev-parse", "--verify", "--end-of-options", f"{source_ref}^{{commit}}")
                    if not commit:
                        continue
                    content = subprocess.check_output(
                        ["git", "-C", str(root_path), "show", f"{commit}:{path}"],
                        text=True, stderr=subprocess.DEVNULL, timeout=30)
                else:
                    # Explicit local verdicts can be untracked. Anchor the
                    # pointer to the repo snapshot and record their content
                    # digest; never pretend that HEAD contains the file.
                    commit = ref
                    local = (root_path / path).resolve()
                    if not local.is_relative_to(root_path):
                        raise ValueError("working document escapes repository")
                    content = local.read_text(encoding="utf-8")
                record = capture_document_pointer(
                    storage, repo=repo, project=project, path=path,
                    commit=commit, content=content, write=False,
                    source_state=source_state, own_project=own_project)
                if source_state == "working_file":
                    # HEAD is only an anchor for an untracked file. An
                    # unrelated commit must not create another pointer to
                    # identical bytes, and changed bytes replace the old
                    # working-file pointer rather than accumulating forever.
                    previous = memory.execute(
                        "SELECT key,value FROM adr001_memory "
                        "WHERE json_extract(value,'$.kind')='doc_pointer' "
                        "AND json_extract(value,'$.source_state')='working_file' "
                        "AND json_extract(scope,'$.project')=? "
                        "AND json_extract(value,'$.repo')=? "
                        "AND json_extract(value,'$.path')=? "
                        "AND superseded_by IS NULL",
                        (project, repo, path)).fetchall()
                    if any(json.loads(value).get("content_sha256") ==
                           record.value["content_sha256"] for _, value in previous):
                        continue
                    storage.put_many_shadow(
                        [record], allow_natural_revival=True, write_budget_seconds=_BACKFILL_WRITE_SECONDS,
                        supersede_keys=tuple(key for key, _ in previous))
                    changed += 1
                    continue
                heads = storage._family_rows(
                    memory, record.key, layer=record.layer, project=project)
                before = (heads[0][2],) if heads else None
                if before is not None and json.loads(before[0]) == record.value:
                    continue
                batch.append(record)
                changed += 1
                if len(batch) >= batch_size:
                    storage.put_many_shadow(batch, write_budget_seconds=_BACKFILL_WRITE_SECONDS)
                    batch.clear()
            if batch:
                storage.put_many_shadow(batch, write_budget_seconds=_BACKFILL_WRITE_SECONDS)
    return changed


def capture_blackboard_result(storage: SQLiteMemoryStorage, frontmatter: dict) -> MemoryRecord:
    """Map the Blackboard bot name, then use the existing ingest function."""
    source = str(frontmatter.get("repo") or frontmatter.get("link") or "")
    mapped = {**frontmatter, "source_from": frontmatter.get("from", ""),
              "from": canonical_project(frontmatter.get("from", ""), repo=source)}
    return ingest_blackboard_entry(storage, mapped)


def capture_episode(storage: SQLiteMemoryStorage, episode: dict, *, project: str,
                    repo: str = "") -> list[MemoryRecord]:
    """Import one procedural_memory JSONL episode as evidence, never a rule."""
    canonical = canonical_project(project, repo=repo)
    task_id = str(episode.get("task_id") or "").strip()
    if not task_id:
        raise ValueError("episode has no task_id")
    outcome = str(episode.get("outcome") or "")
    value = {"task_id": task_id, "status": outcome,
             "summary": str(episode.get("summary") or "")[:600],
             "source_ref": f"episodes.jsonl:{canonical}:{task_id}"}
    layers = ["episodic", "decision"]
    if episode.get("verdict"):
        value["verdict"] = episode["verdict"]
    if outcome.startswith("failed") or outcome == "needs_human":
        layers.append("failure_pattern")
    scope = MemoryScope(project=canonical, task_id=task_id,
                        issue=_optional_issue(episode.get("issue")),
                        worktree=str(episode.get("worktree") or ""),
                        provider_session=str(episode.get("provider_session")
                                             or episode.get("provider_session_id") or ""),
                        context_generation=_optional_generation(episode.get("context_generation")))
    records = [MemoryRecord(layer, f"episode:{task_id}:{layer}", value, scope)
               for layer in layers]
    storage.put_many_shadow(records, retire_keys=(f"episode:{task_id}:failure_pattern",)
                            if outcome == "completed" else ())
    return records


def _record_refusal(events_path: str, task_id: str, exc: Exception, started: float,
                    **fields) -> None:
    record_context_event(events_path, "shadow_memory_capture",
                         task_id=task_id, outcome="rejected",
                         error_type=type(exc).__name__, reason=_redact(str(exc))[:200],
                         latency_ms=round((perf_counter() - started) * 1000, 3), **fields)


class CaptureRefusals:
    """Refused captures of the last 24 h, read from the context event log (#1504).

    The log, not process memory, is the source: it survives a server swap and
    also holds refusals from the separate stdio MCP process. Each call reads
    only the bytes appended since the previous one, and never more than
    ``tail_bytes``. ``truncated`` means older bytes that may belong to the
    window were skipped, so the count is then a lower bound.
    """

    WINDOW = timedelta(hours=24)

    def __init__(self, events_path: str, *, tail_bytes: int = 8 * 1024 * 1024,
                 max_refusals: int = 10_000) -> None:
        self._path = events_path
        self._tail_bytes = tail_bytes
        self._refusals: deque[tuple[datetime, str]] = deque(maxlen=max_refusals)
        self._offset = 0
        self._gap_until: datetime | None = None
        self._lock = threading.Lock()

    def _read_new(self) -> None:
        try:
            handle = open(self._path, "rb")
        except FileNotFoundError:
            return
        with handle:
            size = os.fstat(handle.fileno()).st_size
            if size < self._offset:  # Rotated or truncated: this is a new log.
                self._offset = 0
            start = max(self._offset, size - self._tail_bytes)
            skipped = start > self._offset
            handle.seek(start)
            data = handle.read(size - start)
        # A concurrent writer may have flushed only part of the last line.
        end = data.rfind(b"\n") + 1
        self._offset = start + end
        lines = data[:end].splitlines()
        if skipped:
            lines = lines[1:]  # The cut usually lands inside a line.
            # Everything skipped is older than the first event that was kept.
            self._gap_until = datetime.utcnow()
            for line in lines:
                try:
                    self._gap_until = datetime.fromisoformat(json.loads(line)["ts"])
                    break
                except (KeyError, TypeError, ValueError):
                    continue
        for line in lines:
            if b'"shadow_memory_capture"' not in line or b'"rejected"' not in line:
                continue
            try:
                event = json.loads(line)
                if (event["event_type"] == "shadow_memory_capture"
                        and event["outcome"] == "rejected"):
                    self._append(datetime.fromisoformat(event["ts"]),
                                 str(event.get("reason") or event.get("error_type") or ""))
            except (KeyError, TypeError, ValueError):
                continue

    def _append(self, at: datetime, reason: str) -> None:
        if len(self._refusals) == self._refusals.maxlen:
            self._gap_until = max(self._gap_until or datetime.min, self._refusals[0][0])
        self._refusals.append((at, reason))

    def snapshot(self) -> dict:
        """``refused_24h``, the last reason and time, and ``truncated``."""
        with self._lock:
            self._read_new()
            cutoff = datetime.utcnow() - self.WINDOW
            while self._refusals and self._refusals[0][0] < cutoff:
                self._refusals.popleft()
            last = self._refusals[-1] if self._refusals else None
            return {"refused_24h": len(self._refusals),
                    "last_refusal_reason": last[1] if last else None,
                    "last_refusal_at": last[0].isoformat() + "Z" if last else None,
                    "truncated": self._gap_until is not None and self._gap_until >= cutoff}


def capture_result_best_effort(db_path: str, task_id: str, result, *,
                               own_project: str = "") -> None:
    """Observe a committed result on any transport without changing its answer."""
    events_path = None
    started = 0.0
    try:
        started = perf_counter()
        shadow_db = os.getenv("AGENT_CREW_SHADOW_MEMORY_DB", "").strip()
        if (not shadow_db or os.getenv("AGENT_CREW_SHADOW_MEMORY_CAPTURE_ENABLED", "1").lower()
                in {"0", "false", "no", "off"} or result.status not in {
                    "completed", "failed", "needs_human", "timed_out"}):
            return
        events_path = str(Path(db_path).resolve().parent / "context_events.jsonl")
        path = Path(shadow_db).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        timeout_seconds = shadow_sqlite_timeout_seconds(capture=True)
        with closing(sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True,
                                     timeout=timeout_seconds)) as db:
            row = db.execute("SELECT project,context,pr_number FROM tasks WHERE task_id=?",
                             (task_id,)).fetchone()
            try:
                attribution = db.execute(
                    "SELECT worktree_path,provider_session_id,context_generation "
                    "FROM task_attribution WHERE task_id=?", (task_id,)).fetchone()
            except sqlite3.OperationalError:
                # Older task databases may not have the optional attribution table.
                attribution = None
        context = json.loads(row[1] or "{}") if row else {}
        if not isinstance(context, dict):
            context = {}
        predecessors, lineage_pr_number = task_lineage(db_path, task_id)
        records = capture_task_outcome(
            SQLiteMemoryStorage.existing(str(path)), project=row[0] if row else "",
            repo=str(context.get("repo") or context.get("target_repo") or ""),
            task_id=task_id, status=result.status, summary=result.summary,
            verdict=result.verdict or "",
            pr_number=result.pr_number or (row[2] if row else None) or lineage_pr_number,
            predecessor_task_ids=predecessors,
            issue=context.get("issue") or "",
            worktree=attribution[0] if attribution else "",
            provider_session=attribution[1] if attribution else "",
            context_generation=attribution[2] if attribution else None,
            own_project=own_project,
        )
        # A project-wide outcome can be recalled by later tasks. The older
        # task-scoped rows above remain for compatibility and attribution.
        capture_task_outcome_record(SQLiteMemoryStorage.existing(str(path)),
                                    db_path, task_id, own_project=own_project)
        record_context_event(events_path, "shadow_memory_capture",
                             task_id=task_id, outcome="stored",
                             layers=[record.layer for record in records],
                             latency_ms=round((perf_counter() - started) * 1000, 3),
                             over_budget=(perf_counter() - started) > timeout_seconds)
    except Exception as exc:
        unknown = isinstance(exc, ValueError) and "unknown or ambiguous memory project" in str(exc)
        warning_key = row[0] if unknown and "row" in locals() and row else ""
        if not unknown or warning_key not in _WARNED_UNKNOWN_PROJECTS:
            logger.warning("shadow memory capture failed for %s: %s", task_id, exc)
            if unknown:
                _WARNED_UNKNOWN_PROJECTS.add(warning_key)
        try:
            if events_path:
                _record_refusal(events_path, task_id, exc, started)
        except Exception:
            logger.exception("shadow memory capture telemetry failed for %s", task_id)


def capture_merge_best_effort(db_path: str, review_task_id: str, *,
                              own_project: str = "") -> None:
    """Refresh a review outcome after its merge receipt is committed."""
    if not review_task_id:
        return
    started = perf_counter()
    try:
        shadow_db = os.getenv("AGENT_CREW_SHADOW_MEMORY_DB", "").strip()
        if (not shadow_db or os.getenv("AGENT_CREW_SHADOW_MEMORY_CAPTURE_ENABLED", "1").lower()
                in {"0", "false", "no", "off"}):
            return
        capture_task_outcome_record(SQLiteMemoryStorage.existing(str(Path(shadow_db).expanduser())),
                                    db_path, review_task_id, own_project=own_project)
    except Exception as exc:
        logger.exception("shadow merge outcome capture failed for %s", review_task_id)
        try:
            _record_refusal(str(Path(db_path).resolve().parent / "context_events.jsonl"),
                            review_task_id, exc, started, operation="merge")
        except Exception:
            logger.exception("shadow merge capture telemetry failed for %s", review_task_id)
