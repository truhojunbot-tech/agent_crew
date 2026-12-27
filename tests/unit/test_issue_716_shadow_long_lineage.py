"""#602/#716: the packed shadow read stays bounded for any predecessor count.

task_lineage returns the whole causal chain plus every earlier terminal
same-PR task, with no LIMIT. One OR term per predecessor overflowed SQLite's
expression depth (1000) on a long lineage; the families now travel as one
JSON parameter. Retirement follows each optional legacy column on its own.
"""

import json
import sqlite3

import pytest

import agent_crew.memory_runtime as runtime
from agent_crew.memory_runtime import (EffectiveHeadAmbiguous, MemoryScope,
                                       SQLiteMemoryStorage)

SCOPE = MemoryScope(project="agent_crew", task_id="current")
REV = "@v2-" + "0" * 32


def _insert(db, key, value, created, scope=None, **columns):
    names = ["layer", "key", "value", "scope", "version", "created", *columns]
    db.execute(
        "INSERT INTO adr001_memory(" + ",".join(names) + ") VALUES ("
        + ",".join("?" for _ in names) + ")",
        ("decision", key, json.dumps(value),
         json.dumps(scope or {"project": "agent_crew"}), 1, created, *columns.values()))


def _lineage(n):
    return tuple(f"old-{i}" for i in range(n))


@pytest.mark.parametrize("count", [2, 1500, 40000])
def test_long_lineage_serves_required_predecessors_without_sql_overflow(tmp_path, count):
    # 2 is the short-lineage control; 1500 and 40000 exceed the expression
    # depth and the 32766 host-parameter limit the per-family OR would need.
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    predecessors = _lineage(count)
    with sqlite3.connect(storage.path) as db:
        _insert(db, "task:old-0:decision", {"task_id": "old-0"}, 1)
        _insert(db, f"task:{predecessors[-1]}:decision" + REV, {"task_id": "last"}, 2)
        db.commit()

    records, _ = storage.retrieve_shadow(SCOPE, {"decision"}, 10,
                                         predecessor_task_ids=predecessors)
    assert [(r.key, r.value["task_id"]) for r in records] == [
        ("task:old-0:decision", "old-0"),
        (f"task:{predecessors[-1]}:decision", "last"),
    ]


def test_long_lineage_keeps_one_packed_query(tmp_path, monkeypatch):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    real_connect = runtime.sqlite3.connect
    calls = []

    class Counted:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, *args):
            calls.append(sql)
            return self.connection.execute(sql, *args)

        def close(self):
            self.connection.close()

    monkeypatch.setattr(runtime.sqlite3, "connect",
                        lambda *a, **k: Counted(real_connect(*a, **k)))
    storage.retrieve_shadow(SCOPE, {"decision"}, 10,
                            predecessor_task_ids=_lineage(5000))
    assert len(calls) == 2  # schema probe + the one packed read


def test_duplicate_predecessor_is_not_a_second_head(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(storage.path) as db:
        _insert(db, "task:old:decision", {"task_id": "old"}, 1)
        db.commit()
    records, _ = storage.retrieve_shadow(SCOPE, {"decision"}, 10,
                                         predecessor_task_ids=("old", "old"))
    assert [r.key for r in records] == ["task:old:decision"]


def test_two_effective_heads_in_long_lineage_still_refuse(tmp_path):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    predecessors = _lineage(1500)
    with sqlite3.connect(storage.path) as db:
        _insert(db, "task:old-7:decision", {"task_id": "a"}, 1)
        _insert(db, "task:old-7:decision" + REV, {"task_id": "b"}, 2)
        db.commit()
    with pytest.raises(EffectiveHeadAmbiguous):
        storage.retrieve_shadow(SCOPE, {"decision"}, 10,
                                predecessor_task_ids=predecessors)


@pytest.mark.parametrize("columns", [("superseded_by",), ("invalidated_at",),
                                     ("superseded_by", "invalidated_at")])
def test_partial_legacy_schema_retires_on_each_available_column(tmp_path, columns):
    storage = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with sqlite3.connect(storage.path) as db:
        existing = {row[1] for row in db.execute("PRAGMA table_info(adr001_memory)")}
        for column in columns:
            if column not in existing:
                db.execute(f"ALTER TABLE adr001_memory ADD COLUMN {column} TEXT NULL")
        retired = columns[0]
        _insert(db, "task:retired:decision", {"task_id": "retired", "pr_number": 7},
                1, **{retired: "x"})
        _insert(db, "task:live:decision", {"task_id": "live", "pr_number": 7}, 2)
        db.commit()
    records, _ = storage.retrieve_shadow(
        SCOPE, {"decision"}, 10, predecessor_task_ids=("retired", "live"),
        pr_number=7)
    assert [r.key for r in records] == ["task:live:decision"]
