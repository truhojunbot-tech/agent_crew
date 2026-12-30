"""Immutable, per-base pytest-testmon snapshots in the script tester state directory."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agent_crew.script_test_selection import pytest_parts


def enabled() -> bool:
    return os.getenv("AGENT_CREW_SUITE_CHANGE_SELECT") != "0"


def supported(command: str, env: dict) -> bool:
    return (enabled() and pytest_parts(command) is not None
            and "PYTEST_DISABLE_PLUGIN_AUTOLOAD" not in env
            and "TESTMON_DATAFILE" not in env
            and "testmon" not in env.get("PYTEST_ADDOPTS", "")
            and "no:testmon" not in command)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


@dataclass(frozen=True)
class Snapshot:
    data: Path
    base_sha: str
    identity: str

    @classmethod
    def for_suite(cls, cache_dir: str, base_sha: str, command: str, environment: str):
        identity = hashlib.sha256((command + "\0" + environment).encode()).hexdigest()
        data = Path(cache_dir).absolute() / "testmon" / f"{base_sha}-{identity}.testmondata"
        return cls(data, base_sha, identity)

    @property
    def metadata(self) -> Path:
        return self.data.with_suffix(".json")

    def verified_digest(self) -> str | None:
        """Reject missing, partial, mismatched or concurrently replaced snapshots."""
        try:
            meta = json.loads(self.metadata.read_text())
            if (isinstance(meta, dict) and meta.get("base_sha") == self.base_sha
                    and meta.get("identity") == self.identity and meta.get("complete") is True
                    and type(meta.get("exit_code")) is int and meta["exit_code"] in (0, 1)
                    and type(meta.get("full_count")) is int and meta["full_count"] > 0
                    and type(meta.get("collected")) is int and meta["collected"] == meta["full_count"]
                    and meta.get("datafile_digest") == digest(self.data)):
                return meta["datafile_digest"]
        except (OSError, ValueError):
            pass
        return None

    def copy_to(self, path: Path, expected: str) -> bool:
        # Even selection-only testmon can update SQLite metadata. Never open
        # the shared snapshot in a head process, and recheck after queue waits.
        shutil.copyfile(self.data, path)
        return digest(path) == expected

    def publish(self, path: Path, exit_code: int, full_count: int, outcomes: dict) -> None:
        """Require the fresh --testmon-noselect run to cover the full collection.

        Compare pytest's count before execution with both JUnit and the nodes
        actually persisted by testmon. A partial DB or unknown schema is unusable.
        """
        if not full_count or len(outcomes) != full_count or exit_code not in (0, 1):
            return
        # pytest can exit with committed rows still in the private WAL.
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                return
            nodes = {row[0] for row in db.execute("SELECT test_name FROM test_execution")}
        if nodes != outcomes.keys():
            return
        meta = path.with_suffix(".json")
        meta.write_text(json.dumps({
            "base_sha": self.base_sha, "identity": self.identity, "complete": True,
            "exit_code": exit_code, "full_count": full_count, "collected": len(nodes),
            "datafile_digest": digest(path),
        }))
        self.data.parent.mkdir(exist_ok=True)
        # Another base run can finish after our cache check. Serialize writers
        # across that final check and both renames. Readers only trust a pair
        # once its digest matches, and that pair is never replaced.
        with self.data.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.verified_digest():
                return
            os.replace(path, self.data)
            os.replace(meta, self.metadata)
