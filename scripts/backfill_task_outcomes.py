#!/usr/bin/env python3
"""Backfill ADR-001 task outcomes and document pointers, then audit coverage.

Pass copies of crew databases when evaluating a live corpus. The command
never writes a task DB or an eval set; only --memory-db is writable.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

from agent_crew.memory_capture import backfill_document_pointers, backfill_task_outcomes, canonical_project
from agent_crew.memory_runtime import MemoryScope, SQLiteMemoryStorage


def count_available_refs(memory_db: str, eval_set: str) -> tuple[int, int, list[tuple[str, str]]]:
    cases = json.loads(Path(eval_set).read_text(encoding="utf-8"))["task_cases"]
    with sqlite3.connect(f"{Path(memory_db).resolve().as_uri()}?mode=ro", uri=True) as db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}
        active = [f"{name} IS NULL" for name in ("invalidated_at", "superseded_by")
                  if name in columns]
        where = " WHERE " + " AND ".join(active) if active else ""
        rows = [(key, json.loads(value)) for key, value in db.execute(
            "SELECT key,value FROM adr001_memory" + where)]
    missing = []
    hits = 0
    for case in cases:
        found = _matches(case, rows)
        if found:
            hits += 1
        else:
            missing.append((case["case_id"], "; ".join(e["ref"] for e in case["expected"])))
    return hits, len(cases), missing


def _matches(case, rows):
    found = False
    try:
        case_project = canonical_project(case["project"], repo=case.get("repo") or "")
    except ValueError:
        case_project = None
    for expected in case["expected"]:
        ref = expected["ref"]
        kind = expected["source_kind"]
        if kind == "issue_or_pr":
            match = re.match(
                r"^(?:(?:https?://)?github\.com/[^/]+/(?P<slug>[^/]+)/|"
                r"(?:(?:[\w.-]+/)?(?P<name>[\w.-]+)\s+)?)"
                r"(?P<kind>issues?|pr|pull)(?:/|\s*#?\s*)(?P<num>\d+)\b",
                ref.strip(), re.I)
            if not match:
                continue
            try:
                project = canonical_project(
                    match["slug"] or match["name"] or case["project"],
                    repo=case.get("repo") or "")
            except ValueError:
                continue
            field = "issue" if match["kind"].lower().startswith("issue") else "pr_number"
            found = any(value.get("kind") == "task_outcome"
                        and value.get("project") == project
                        and str(value.get(field) or "") == str(int(match["num"]))
                        for _, value in rows)
        elif kind == "lineage_finding":
            task_ids = re.findall(r"\b(?:review|impl|fix-review)-[\w-]+", ref)
            found = any(value.get("kind") == "task_outcome"
                        and value.get("task_id") in task_ids
                        and case_project and value.get("project") == case_project
                        for _, value in rows)
        elif kind in ("adr_spec", "blackboard_result") or (
                kind == "owner_directive" and "CLAUDE.md" in ref):
            revisions = re.findall(r"(?:commit|amendment)\s+([0-9a-f]{7,40})", ref, re.I)
            found = any(value.get("kind") == "doc_pointer"
                        and value.get("project") == case["project"]
                        and value.get("path") in ref
                        and (not revisions or any(str(value.get("commit") or "").startswith(rev)
                                                  for rev in revisions))
                        for _, value in rows)
        else:
            # Non-task sources must exist by their own exact identity.
            stored_key = ref.removeprefix("adr001:")
            found = any(key == stored_key or value.get("source_ref") == ref
                        for key, value in rows)
        if found:
            break
    return found


def ranked_outcome_audit(memory_db: str, eval_set: str):
    """Independent episodic diagnostic. Never build queries from expected answers."""
    storage = SQLiteMemoryStorage.existing(memory_db)
    with sqlite3.connect(Path(memory_db).resolve().as_uri() + "?mode=ro", uri=True) as db:
        has_fts = db.execute("SELECT 1 FROM sqlite_master WHERE name='adr001_fts'").fetchone()
    cases = json.loads(Path(eval_set).read_text(encoding="utf-8"))["task_cases"]
    for case in cases:
        expected = [e for e in case["expected"]
                    if e["source_kind"] in {"issue_or_pr", "lineage_finding"}]
        if not expected:
            continue
        query = case.get("query")
        if not isinstance(query, str) or not re.search(r"\w", query):
            yield case["case_id"], "UNKNOWN(no query)"
            continue
        if not has_fts:
            yield case["case_id"], "UNKNOWN(no FTS)"
            continue
        try:
            project = canonical_project(case["project"], repo=case.get("repo") or "")
        except ValueError:
            yield case["case_id"], "UNKNOWN(project)"
            continue
        result = storage.retrieve_layer_ranked(MemoryScope(project=project), "episodic",
                                               query, k=5, byte_budget=8192)
        if result["status"] != "AVAILABLE":
            yield case["case_id"], "UNKNOWN(" + result["reason"] + ")"
            continue
        rows = [(row.key, row.value) for row in result["rows"] if isinstance(row.value, dict)]
        hit = _matches(dict(case, expected=expected, project=project), rows)
        yield case["case_id"], "HIT" if hit else "MISS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-db", required=True, help="writable ADR-001 DB (use a copy)")
    parser.add_argument("--tasks-db", action="append", default=[],
                        help="crew tasks DB to read; repeat for each project (use copies)")
    parser.add_argument("--repo", action="append", default=[], metavar="OWNER/REPO=DIR",
                        help="committed decision-document repository to read; repeat per repo")
    parser.add_argument("--file", action="append", default=[], metavar="OWNER/REPO:PATH",
                        help="additional repo-relative document path; explicit working files carry a content hash")
    parser.add_argument("--historic", action="append", default=[], metavar="OWNER/REPO:PATH@REV",
                        help="capture a document at an explicitly named historical Git commit")
    parser.add_argument("--eval-set", required=True, help="frozen eval JSON (read only)")
    parser.add_argument("--ranked-outcomes", action="store_true",
                        help="report episodic task hits at k=5, 8192 bytes, using case.query")
    args = parser.parse_args()
    storage = SQLiteMemoryStorage.existing(args.memory_db)
    changed = backfill_task_outcomes(storage, args.tasks_db) if args.tasks_db else 0
    repos = []
    for spec in args.repo:
        slug, separator, root = spec.partition("=")
        if not separator or not slug or not root:
            parser.error("--repo requires OWNER/REPO=DIR")
        repos.append((slug, root))
    explicit_files: dict[str, set[str]] = {}
    for spec in args.file:
        slug, separator, path = spec.partition(":")
        if not separator or not slug or not path or slug not in dict(repos):
            parser.error("--file requires OWNER/REPO:PATH and a matching --repo")
        explicit_files.setdefault(slug, set()).add(path)
    historic_files: dict[str, list[tuple[str, str]]] = {}
    for spec in args.historic:
        slug, separator, rest = spec.partition(":")
        path, at, revision = rest.rpartition("@")
        if not separator or not at or not path or not revision or slug not in dict(repos):
            parser.error("--historic requires OWNER/REPO:PATH@REV and a matching --repo")
        historic_files.setdefault(slug, []).append((path, revision))
    doc_changed = backfill_document_pointers(
        storage, repos, explicit_files, historic_files) if repos else 0
    hits, total, missing = count_available_refs(args.memory_db, args.eval_set)
    print(f"task_changed={changed} doc_changed={doc_changed} expected refs available={hits}/{total}")
    if args.ranked_outcomes:
        for case_id, status in ranked_outcome_audit(args.memory_db, args.eval_set):
            print(f"episodic@5 {case_id} {status}")
    for case_id, refs in missing:
        print(f"missing {case_id}: {refs}")


if __name__ == "__main__":
    main()
