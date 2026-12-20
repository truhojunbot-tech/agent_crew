"""#734: a queue DDL edit requires an explicit protocol version bump."""

import ast
import gzip
import hashlib
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew.queue import QUEUE_SCHEMA_VERSION, TaskQueue
from agent_crew.server import create_app


# Update this map only when bumping QUEUE_SCHEMA_VERSION. Previous entries stay
# immutable so changing DDL under an existing version fails this test.
SCHEMA_SIGNATURES = {
    1: "5651630a8037b6c1af8b8a21af380f0501048a54b9e6df416047d26526c5b36f",
    2: "61b97344300aeedd35eeed29542d6e3d2ada4f414a50722bcd36067ac13f2bba",
    3: "d9dfc5889ab0b27f4fbdaf9ff0fac518eabb6e70eb40b3d21439d2b612c4ee60",
    4: "a644cdd96961ba0b7f50eea300d43b62619546f3a2da77beea88472dd7c724b2",
    5: "71bc777a9040d4176304cf26f7989bcea306e54c4c65cfd26276392e0015afad",
    6: "33b6087ca6482fd5906ddf251040820346e458edb80d66eaca323be2b962263f",
    7: "1804c5c60296bffde40d28b7358f4b7f6cc3d5db44832641ae826911ee104c12",
    8: "d7dc3d5928a0bae5122f50e9d8c4273d597e0874bf57b7bc622402a15475859f",
    9: "45e1c81521d215e86b4171bb96cd72834f1a88445d4d4401d4f060e73ca28a8b",
    10: "d6f9f7976fd8dae601d9db7470d7e017dc1c4f0e5f99835e7c011c0ff68b819a",
    11: "ce08127508b03a036c110a30e3cbe6dbaa8f185513b2c2dbaa17b8fbf6315f6a",
    12: "cfb2bb014c64d1f3886dc40cd680caf1f52d35cc38eb0cd9ed2be9d2993487e5",
    13: "e5ddceaee17c066afb88b33a6b5f440edfd59f126b93caf95fb1fe0a3589a972",
    14: "e972d43686505d27e25c27371c5023daeb1e412d84d22718dc8724a399aec89d",
}
_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "agent_crew"
_DDL_SOURCES = {
    "queue.py": _SOURCE_ROOT / "queue.py",
    "cea/store.py": _SOURCE_ROOT / "cea" / "store.py",
}
_DDL_START = re.compile(r"^\s*(?:CREATE|ALTER|DROP)\s+", re.IGNORECASE)


def _schema_signature(sources: dict[str, str]) -> str:
    """Fingerprint DDL from both writers used by TaskQueue initialization."""
    statements = []
    for name, source in sources.items():
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and (
                            target.id.startswith("_DDL")
                            or target.id in {"_EXEC_STATE_COLUMN_TYPES", "_COLUMN_TYPES"}):
                        statements.append((
                            name, target.id, ast.dump(node.value, include_attributes=False)))
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _DDL_START.match(node.value):
                    statements.append((name, "inline", node.value.strip()))
            elif isinstance(node, ast.JoinedStr):
                fragment = ast.get_source_segment(source, node) or ""
                if re.search(r"\b(?:CREATE|ALTER|DROP)\s+", fragment, re.IGNORECASE):
                    statements.append((name, "inline", ast.dump(node, include_attributes=False)))
    payload = repr(sorted(statements)).encode()
    return hashlib.sha256(payload).hexdigest()


def _ddl_sources() -> dict[str, str]:
    return {name: path.read_text() for name, path in _DDL_SOURCES.items()}


def test_health_exposes_queue_schema_version(tmp_path):
    app = create_app(str(tmp_path / "tasks.db"), pane_map={}, project="agent_crew",
                     push_fn=lambda *args, **kwargs: None,
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["schema_version"] == QUEUE_SCHEMA_VERSION


def test_queue_ddl_requires_version_bump(tmp_path):
    sources = _ddl_sources()
    db = str(tmp_path / "tasks.db")
    TaskQueue(db)
    assert _schema_signature(sources) == SCHEMA_SIGNATURES[QUEUE_SCHEMA_VERSION]


def test_ddl_change_without_bump_fails_guard(tmp_path):
    sources = _ddl_sources()
    db = str(tmp_path / "tasks.db")
    TaskQueue(db)
    changed = sources["queue.py"].replace(
        "CREATE TABLE IF NOT EXISTS gates (",
        "CREATE TABLE IF NOT EXISTS gates (\n    new_field TEXT,", 1)
    assert changed != sources["queue.py"]
    assert (_schema_signature({**sources, "queue.py": changed})
            != SCHEMA_SIGNATURES[QUEUE_SCHEMA_VERSION])


def test_cea_store_ddl_change_without_bump_fails_guard(tmp_path):
    TaskQueue(str(tmp_path / "tasks.db"))
    sources = _ddl_sources()
    changed = sources["cea/store.py"].replace(
        "ALTER TABLE tasks ADD COLUMN receipt_id TEXT",
        "ALTER TABLE tasks ADD COLUMN receipt_id BLOB", 1)
    assert changed != sources["cea/store.py"]
    assert (_schema_signature({**sources, "cea/store.py": changed})
            != SCHEMA_SIGNATURES[QUEUE_SCHEMA_VERSION])


@pytest.mark.parametrize("replacement", [
    '"parent_receipt_id": "BLOB",',
    '"parent_receipt_id": "TEXT",\n    "brand_new_col": "TEXT",',
])
def test_generated_receipt_columns_require_version_bump(tmp_path, replacement):
    TaskQueue(str(tmp_path / "tasks.db"))
    sources = _ddl_sources()
    changed = sources["cea/store.py"].replace(
        '"parent_receipt_id": "TEXT",', replacement, 1)
    assert changed != sources["cea/store.py"]
    assert (_schema_signature({**sources, "cea/store.py": changed})
            != SCHEMA_SIGNATURES[QUEUE_SCHEMA_VERSION])


def test_version_11_attribution_migrates_to_12_idempotently(tmp_path):
    """Preserve pre-bump rows and leave newly added evidence unknown."""
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.record_attribution("legacy", project="demo", agent="script")
    new_columns = ("selected_test_files", "selection_hash", "scope_fallback")
    # Version 11 has all current columns except these three additions.
    with sqlite3.connect(db) as conn:
        for column in new_columns:
            conn.execute(f"ALTER TABLE task_attribution DROP COLUMN {column}")
        before = conn.execute("SELECT * FROM task_attribution").fetchone()
        old_columns = [row[1] for row in conn.execute(
            "PRAGMA table_info(task_attribution)")]

    for _ in range(2):
        queue = TaskQueue(db)
        row = queue.get_attribution("legacy")
        assert tuple(row[column] for column in old_columns) == before
        assert all(row[column] is None for column in new_columns)

    queue.record_test_economics(
        "legacy", selected_test_files=["tests/test_example.py"],
        selection_hash="digest", scope_fallback="unmapped_change:src/example.py")
    reopened = TaskQueue(db).get_attribution("legacy")
    assert reopened["selected_test_files"] == '["tests/test_example.py"]'
    assert reopened["selection_hash"] == "digest"
    assert reopened["scope_fallback"] == "unmapped_change:src/example.py"


def test_version_12_reopen_installs_design_index_idempotently(tmp_path):
    db = str(tmp_path / "tasks.db")
    queue = TaskQueue(db)
    queue.record_attribution("legacy", project="demo", agent="script")
    with sqlite3.connect(db) as conn:
        # The only v13 additions are the index table and its two triggers.
        expected = conn.execute(
            "SELECT name,sql FROM sqlite_schema WHERE tbl_name='design_corrective_admissions' "
            "AND sql IS NOT NULL ORDER BY name").fetchall()
        assert len(expected) == 3
        conn.execute("DROP TABLE design_corrective_admissions")
    for _ in range(2):
        queue = TaskQueue(db)
        assert queue.get_attribution("legacy")["agent"] == "script"
        with sqlite3.connect(db) as conn:
            assert conn.execute(
                "SELECT name,sql FROM sqlite_schema WHERE tbl_name='design_corrective_admissions' "
                "AND sql IS NOT NULL ORDER BY name").fetchall() == expected
            assert conn.execute("SELECT COUNT(*) FROM design_corrective_admissions").fetchone()[0] == 0


def test_main_v13_migrates_without_inventing_pass_ownership(tmp_path):
    # Empty TaskQueue("main13.db") made with 1394ee85fc9671706d5c73cf497b90ee74997731,
    # then gzip -n -c main13.db. Works even in a shallow checkout.
    fixture = Path(__file__).parents[1] / "fixtures" / "main_1394ee85.db.gz"
    db = tmp_path / "tasks.db"
    db.write_bytes(gzip.decompress(fixture.read_bytes()))
    with sqlite3.connect(db) as conn:
        assert "owner_pass_id" not in [r[1] for r in conn.execute("PRAGMA table_info(external_op)")]
        assert not conn.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'test_pass_%'").fetchall()
        conn.execute("INSERT INTO design_corrective_admissions VALUES ('design','receipt','digest')")
        conn.execute("INSERT INTO tasks(task_id,task_type,description,status,created_at,pr_number,"
                     "receipt_id,error_info) VALUES ('old','test','PASS','completed',1,7,'legacy',?)",
                     ('{"script_test":{"outcome":"PASSED","head_sha":"a"}}',))
        conn.execute("INSERT INTO external_op(op_key,pr_number,last_error) VALUES "
                     "('merge:pr:7',7,'head=a CI pending since=1')")
        old = conn.execute("SELECT * FROM external_op").fetchone()

    for _ in range(2):
        queue = TaskQueue(str(db))
        assert queue.get_test_pass("old") is None
        assert queue.pending_ci_merge_ops() == []
        with sqlite3.connect(db) as conn:
            assert conn.execute("SELECT * FROM external_op").fetchone() == (*old, None)
            assert conn.execute("SELECT * FROM test_pass_binding").fetchall() == []
            assert conn.execute("SELECT * FROM design_corrective_admissions").fetchone() == (
                "design", "receipt", "digest")
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute("DELETE FROM design_corrective_admissions")
