"""Run the ADR-001 backfills once, on a schedule, or after a merge."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import os
import sqlite3
import subprocess
import threading
from contextlib import closing, contextmanager
from pathlib import Path

from agent_crew.memory_capture import backfill_document_pointers, backfill_task_outcomes
from agent_crew.memory_runtime import SQLiteMemoryStorage

logger = logging.getLogger(__name__)


@contextmanager
def ingest_lock(path: str):
    """One writer across servers sharing a memory database."""
    with open(path, "a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_config(path: str) -> dict:
    def text(value):
        return isinstance(value, str) and bool(value.strip())

    def strings(items):
        return isinstance(items, list) and all(map(text, items))

    config = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not text(config.get("memory_db")):
        raise ValueError("memory ingest config requires memory_db")
    if not strings(config.get("task_dbs", [])):
        raise ValueError("memory ingest task_dbs must be a list of paths")
    repos = config.get("repos", {})
    if not isinstance(repos, dict) or any(not text(repo) or not text(root)
                                         for repo, root in repos.items()):
        raise ValueError("memory ingest repos must map repository names to paths")
    for field in ("explicit_files", "doc_patterns", "historic_files"):
        mapping = config.get(field, {})
        if not isinstance(mapping, dict) or not mapping.keys() <= repos.keys():
            raise ValueError(f"memory ingest {field} must map configured repositories to lists")
        for items in mapping.values():
            if field == "historic_files":
                if not isinstance(items, list) or any(
                        not strings(item) or len(item) != 2 for item in items):
                    raise ValueError("historic_files requires [path, revision] pairs")
            elif not strings(items):
                raise ValueError(f"memory ingest {field} requires a list of strings")
    interval = config.get("interval_seconds", 900)
    if (isinstance(interval, bool) or not isinstance(interval, (int, float))
            or not 60 <= interval <= 3600):
        raise ValueError("memory ingest interval_seconds must be between 60 and 3600")
    size = config.get("batch_size", 100)
    if type(size) is not int or size < 1:
        raise ValueError("memory ingest batch_size must be a positive integer")
    return config


def _sqlite_stamp(path: str) -> tuple:
    """Include uncheckpointed commits and file replacement in the change test."""
    path = os.path.realpath(path)
    stamps = []
    for suffix in ("", "-wal", "-journal"):
        try:
            stat = os.stat(path + suffix)
        except FileNotFoundError:
            if not suffix:
                raise
            stamps.append(None)
        else:
            stamps.append((stat.st_dev, stat.st_ino, stat.st_size,
                           stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


def _ingest_sources(storage: SQLiteMemoryStorage, config: dict, *,
                    own_project: str = "", task_stamps: dict | None = None) -> tuple[int, int]:
    batch_size = config.get("batch_size", 100)
    task_changed = doc_changed = 0
    failed_task_dbs, failed_repos = [], []
    for db in config.get("task_dbs", []):
        try:
            source = str(Path(db).expanduser())
            if task_stamps is not None:
                # Remember only successful passes, using the *pre-read* stamp
                # so concurrent commits, including edits to old tasks or merge
                # receipts, cause a replay. Also replay after destination edits.
                stamp = (_sqlite_stamp(source), _sqlite_stamp(storage.path),
                         own_project, os.getenv("AGENT_CREW_MEMORY_PROJECTS_JSON"))
                if task_stamps.get(source) == stamp:
                    continue
                task_stamps.pop(source, None)
            task_changed += backfill_task_outcomes(
                storage, [source], batch_size=batch_size,
                own_project=own_project)
            if task_stamps is not None:
                task_stamps[source] = stamp
        except Exception:
            failed_task_dbs.append(db)
            logger.exception("memory ingest: task DB %s failed", db)

    explicit = {repo: set(paths) for repo, paths in config.get("explicit_files", {}).items()}
    historic = {repo: [tuple(pair) for pair in pairs]
                for repo, pairs in config.get("historic_files", {}).items()}
    for repo, root in config.get("repos", {}).items():
        try:
            root = str(Path(root).expanduser())
            # Dispatch worktrees can be detached. Refresh published refs without
            # touching the checkout or another fetch's FETCH_HEAD.
            git = ["git", "-C", root]
            remotes = subprocess.check_output([*git, "remote"], text=True, timeout=5,
                                              stderr=subprocess.PIPE)
            if "origin" in remotes.splitlines():
                subprocess.run([*git, "fetch", "--quiet", "--no-write-fetch-head", "origin"],
                               env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                               capture_output=True, timeout=30, check=True)
            doc_changed += backfill_document_pointers(
                storage, [(repo, root)], explicit, historic,
                doc_patterns=config.get("doc_patterns"), batch_size=batch_size,
                own_project=own_project)
        except Exception:
            failed_repos.append(repo)
            logger.exception("memory ingest: repo %s failed", repo)
    logger.info("memory ingest: tasks=%s documents=%s failed_task_dbs=%s failed_repos=%s",
                task_changed, doc_changed, failed_task_dbs, failed_repos)
    return task_changed, doc_changed


def run_configured_ingest(path: str, *, own_project: str = "",
                          task_stamps: dict | None = None) -> tuple[int, int] | None:
    """Skip overlapping ticks. A bad destination is fatal, a bad source is isolated."""
    config = load_config(path)
    memory_db = Path(config["memory_db"]).expanduser().resolve()
    storage = SQLiteMemoryStorage.existing(str(memory_db))
    # existing() also accepts an empty SQLite file. Reject an unprovisioned
    # destination here, outside the per-source error handlers.
    with closing(sqlite3.connect(memory_db.as_uri() + "?mode=rw", uri=True)) as db:
        db.execute("SELECT layer,key,value,scope FROM adr001_memory LIMIT 0")
    try:
        with ingest_lock(str(memory_db) + ".ingest.lock"):
            return _ingest_sources(storage, config, own_project=own_project, task_stamps=task_stamps)
    except BlockingIOError:
        logger.info("memory ingest: another server owns the lock")
        return None


def _run_best_effort(path: str, own_project: str = "", task_stamps: dict | None = None) -> None:
    try:
        run_configured_ingest(path, own_project=own_project, task_stamps=task_stamps)
    except Exception:
        logger.exception("memory ingest failed; next scheduled run may retry")


async def periodic_ingest(path: str, interval_seconds: float, *,
                          own_project: str = "") -> None:
    # Local to this schedule. Startup, CLI and post-merge always replay.
    task_stamps = {}
    while True:
        await asyncio.to_thread(_run_best_effort, path, own_project, task_stamps)
        await asyncio.sleep(interval_seconds)


def launch_postmerge_ingest(path: str, *, own_project: str = "") -> threading.Thread:
    worker = threading.Thread(target=_run_best_effort, args=(path, own_project), daemon=True,
                              name="agent-crew-memory-ingest")
    worker.start()
    return worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        run_configured_ingest(args.config,
                              own_project=os.getenv("AGENT_CREW_PROJECT", ""))
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
