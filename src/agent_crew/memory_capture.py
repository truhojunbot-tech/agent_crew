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
from contextlib import closing, nullcontext
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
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
        refused: ValueError | None = None
        seen = {task_id}
        parent = context.get("prev_task_id")
        while isinstance(parent, str) and parent and parent not in seen:
            seen.add(parent)
            previous = db.execute(
                "SELECT task_id,task_type,description,context,status,project,summary,"
                "verdict,findings,pr_number FROM tasks WHERE task_id=?", (parent,),
            ).fetchone()
            if previous is None:
                break
            names = [item["project"] or Path(db_path).parent.name for item in (previous, row)]
            try:
                same = (canonical_project(names[0], own_project=own_project) ==
                        canonical_project(names[1], own_project=own_project))
            except ValueError as exc:
                # Refuse only below, once the row is known to be eligible.
                refused = refused or exc
                same = names[0] == names[1]
            if not same:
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
        if refused is not None:
            raise refused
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
                           own_project: str = "", events_path: str = "") -> int:
    """Replay terminal tasks from explicit crew DB paths; return changed rows.

    With ``events_path``, eligible rows that could not be stored are reported
    there (#1504). A failed write also ends the source, as before.
    """
    storage._require_writable("backfill_task_outcomes")
    changed = 0

    def put(batch: list[MemoryRecord], refusals: IngestRefusals) -> None:
        try:
            storage.put_many_shadow(batch, write_budget_seconds=_BACKFILL_WRITE_SECONDS)
        except Exception as exc:
            refusals.add(exc, len(batch))
            raise

    for db_path in task_dbs:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        with IngestRefusals(events_path, str(Path(db_path).resolve())) as refusals, closing(
                sqlite3.connect(uri, uri=True)) as db, closing(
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
                    logger.warning("task outcome backfill skipped %s: %s", _redact(task_id),
                                   _redact(str(exc)))
                    refusals.add(exc)
                    continue
                if not heads or json.loads(heads[0][2]) != record.value:
                    changed += 1
                    batch = batches.setdefault(record.scope.project, [])
                    batch.append(record)
                    if len(batch) >= batch_size:
                        put(batch, refusals)
                        batch.clear()
            for batch in batches.values():
                if batch:
                    put(batch, refusals)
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


_UNKNOWN_PROJECT = "unknown or ambiguous memory project"
_PROJECT_IN_REASON = re.compile(_UNKNOWN_PROJECT + r": '([\w./ -]{1,64})'", re.ASCII)
_REASON_CODE = re.compile(r"([A-Z]{2,32}(?:_[A-Z]{2,32}){1,5})(?::|$)")
_ERROR_TYPE = re.compile(r"[A-Z][A-Za-z]{2,63}")
_URL_CREDENTIALS = re.compile(r"://[^/\s@]+@")
# Fixed messages that carry no caller data, so they can be shown as they are.
_PLAIN_REASONS = (
    _UNKNOWN_PROJECT, "secret in task identity", "secret in document identity",
    "task outcome requires a terminal task id and status", "database is locked",
    "database disk image is malformed", "attempt to write a readonly database",
    "shadow batch write deadline exceeded",
)


def _safe_reason(reason: object, error_type: object = "") -> str:
    """Reduce refusal text to what ``/health`` may publish.

    Log rows from before #1504 hold raw exception text cut at 200 characters, so
    a pattern match alone could miss half a token. Only a known message, an
    upper-case reason code or an exception class name passes; the one caller
    value kept is a complete, plain project name.
    """
    text = reason if isinstance(reason, str) else ""
    named = _PROJECT_IN_REASON.match(text)
    if named and not _SECRET.search(named.group(1)):
        return named.group(0)
    for plain in _PLAIN_REASONS:
        if text.startswith(plain):
            return plain
    code = _REASON_CODE.match(text)
    if code:
        return code.group(1)
    if isinstance(error_type, str) and _ERROR_TYPE.fullmatch(error_type):
        return error_type
    return "unspecified"


def _record_refusal(events_path: str, task_id: str, exc: Exception, started: float,
                    **fields) -> None:
    reason = _URL_CREDENTIALS.sub("://[REDACTED]@", _redact(str(exc)))[:200]
    record_context_event(events_path, "shadow_memory_capture",
                         task_id=_redact(task_id), outcome="rejected",
                         error_type=type(exc).__name__, reason=reason,
                         latency_ms=round((perf_counter() - started) * 1000, 3), **fields)


class IngestRefusals:
    """Refused rows of one ingest source, written as one event per reason (#1504).

    Every tick replays the whole source, so a row that stays refused is refused
    again each time. That must neither grow the count nor flood the log: an
    event carries the number of rows (``refused``) and a ``refusal_key`` for the
    source and reason, and ``CaptureRefusals`` counts a key once per window.
    Scheduled and post-merge runs share the key. Rows that are not eligible or
    have not changed are never added.
    """

    MAX_REASONS = 20

    def __init__(self, events_path: str, source: str) -> None:
        self._events_path = events_path
        self._source = source
        self._rows: dict[tuple[str, str], int] = {}

    def add(self, exc: Exception, rows: int = 1) -> None:
        error_type = type(exc).__name__
        reason = _safe_reason(str(exc), error_type)
        if (reason, error_type) not in self._rows and len(self._rows) >= self.MAX_REASONS:
            reason = "other"
        key = (reason, error_type)
        self._rows[key] = self._rows.get(key, 0) + rows

    def __enter__(self) -> IngestRefusals:
        return self

    def __exit__(self, *_exc) -> None:
        """Write also when the source failed part way.

        Best effort: telemetry must not fail the source or hide its error.
        """
        if not self._events_path:
            return
        try:
            for (reason, error_type), rows in self._rows.items():
                identity = f"{self._source}\0{reason}\0{error_type}"
                record_context_event(
                    self._events_path, "shadow_memory_capture", task_id="",
                    outcome="rejected", operation="ingest", error_type=error_type,
                    reason=reason, refused=rows,
                    refusal_key=hashlib.sha256(identity.encode()).hexdigest()[:16])
        except Exception:
            logger.exception("shadow memory ingest telemetry failed")


class _Refusal(NamedTuple):
    at: datetime
    order: int
    key: object
    rows: int
    reason: str


class CaptureRefusals:
    """Refused captures of the last 24 h, read from the context event log (#1504).

    The log, not process memory, is the source: it survives a server swap and
    also holds refusals from the separate stdio MCP process. Several processes
    append to it, so an event's own timestamp decides whether it is in the
    window and which refusal is last, never its position.

    What counts: each refused result or merge capture is one refusal, including
    a retry. Ingest rows count once per window however often a tick replays
    them (see ``IngestRefusals``).

    Each call reads on from where the last one stopped, at most about
    ``scan_bytes``, and skips nothing. ``truncated`` means the numbers are a
    lower bound: part of the log is still unread, or within the last 24 h the
    log was replaced, a refusal had no usable timestamp (unreadable or in the
    future), or more than ``max_refusals`` had to be held. An edit in the
    middle of the log that arrives together with an append is not detected.
    """

    WINDOW = timedelta(hours=24)
    _ANCHOR_BYTES = 4096

    def __init__(self, events_path: str, *, scan_bytes: int = 64 * 1024 * 1024,
                 max_line_bytes: int = 1024 * 1024, max_refusals: int = 10_000) -> None:
        self._path = events_path
        self._scan_bytes = scan_bytes
        self._max_line_bytes = max_line_bytes
        self._max_refusals = max_refusals
        self._gap_until = datetime.min
        self._order = 0
        self._lock = threading.Lock()
        self._restart()

    def _restart(self) -> None:
        self._refusals: list[_Refusal] = []
        self._offset = 0
        self._stat: os.stat_result | None = None
        self._anchor = (b"", b"")
        self._in_long_line = False
        self._unread = False

    def _mark_gap(self, at: datetime | None = None) -> None:
        """Something at or before ``at`` (default: now) could not be counted."""
        now = datetime.utcnow()
        self._gap_until = max(self._gap_until, min(at or now, now))

    def _read_anchor(self, fd: int) -> tuple[bytes, bytes]:
        """The first and last bytes of the part already read."""
        size = min(self._ANCHOR_BYTES, self._offset)
        return os.pread(fd, size, 0), os.pread(fd, size, self._offset - size)

    def _replaced(self, fd: int, now: os.stat_result) -> bool:
        old = self._stat
        if old is None:
            return False
        return ((now.st_dev, now.st_ino) != (old.st_dev, old.st_ino)
                or now.st_size < max(old.st_size, self._offset)
                # An append always changes the size; a rewrite may not.
                or (now.st_size == old.st_size and now.st_mtime_ns != old.st_mtime_ns)
                or self._read_anchor(fd) != self._anchor)

    def _read_new(self) -> None:
        try:
            handle = open(self._path, "rb")
        except FileNotFoundError:
            if self._stat is not None:
                self._restart()
                self._mark_gap()
            return
        with handle:
            fd = handle.fileno()
            stat = os.fstat(fd)
            if self._replaced(fd, stat):
                # Refusals of the old log are gone, some perhaps never read.
                self._restart()
                self._mark_gap()
            self._stat = stat
            handle.seek(self._offset)
            budget = self._scan_bytes
            while budget > 0:
                line = handle.readline(self._max_line_bytes)
                complete = line.endswith(b"\n")
                too_long = not complete and len(line) >= self._max_line_bytes
                if not line or not (complete or too_long or self._in_long_line):
                    break  # The end, or a line another process is still writing.
                self._offset += len(line)
                budget -= len(line)
                if too_long or self._in_long_line:
                    self._mark_gap()
                    self._in_long_line = not complete
                elif b"shadow_memory_capture" in line:
                    self._add(line)
            self._anchor = self._read_anchor(fd)
            self._unread = os.fstat(fd).st_size > self._offset

    def _add(self, line: bytes) -> None:
        try:
            event = json.loads(line)
            if (event.get("event_type") != "shadow_memory_capture"
                    or event.get("outcome") != "rejected"):
                return
            stamp = event["ts"]
            at = datetime.fromisoformat(stamp[:-1] + "+00:00" if stamp.endswith("Z") else stamp)
            if at.tzinfo is not None:
                at = at.astimezone(timezone.utc).replace(tzinfo=None)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
            self._mark_gap()  # Perhaps a refusal, but it cannot be placed in time.
            return
        rows = event.get("refused", 1)
        if type(rows) is not int or not 1 <= rows <= 10_000_000:
            rows = 1
            self._mark_gap(at)
        if at > datetime.utcnow():
            self._mark_gap()  # Wrong clock: held back until its time, not counted now.
        self._order += 1
        key = event.get("refusal_key")
        self._refusals.append(_Refusal(
            at, self._order, key[:64] if isinstance(key, str) and key else self._order, rows,
            _safe_reason(event.get("reason"), event.get("error_type"))))
        if len(self._refusals) >= 2 * self._max_refusals:
            self._trim(datetime.utcnow() - self.WINDOW)

    def _trim(self, cutoff: datetime) -> None:
        """Drop expired refusals, then the oldest ones above the limit."""
        self._refusals = sorted(item for item in self._refusals if item.at >= cutoff)
        excess = len(self._refusals) - self._max_refusals
        if excess > 0:
            self._mark_gap(self._refusals[excess - 1].at)
            del self._refusals[:excess]

    def snapshot(self) -> dict:
        """``refused_24h``, the last reason and time, and ``truncated``."""
        with self._lock:
            self._read_new()
            now = datetime.utcnow()
            cutoff = now - self.WINDOW
            self._trim(cutoff)
            current = [item for item in self._refusals if item.at <= now]
            rows: dict[object, int] = {}
            for item in current:
                rows[item.key] = max(item.rows, rows.get(item.key, 0))
            last = current[-1] if current else None
            return {"refused_24h": sum(rows.values()),
                    "last_refusal_reason": last.reason if last else None,
                    "last_refusal_at": last.at.isoformat() + "Z" if last else None,
                    "truncated": self._unread or self._gap_until >= cutoff}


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
