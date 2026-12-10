import sqlite3
import time
from contextlib import closing
from dataclasses import replace

import pytest

from agent_crew.memory_runtime import MemoryRecord, MemoryScope, SQLiteMemoryStorage


@pytest.fixture
def store(tmp_path):
    return SQLiteMemoryStorage(str(tmp_path / "memory.sqlite"))


def record(key, value=None, layer="episodic", project="athena"):
    return MemoryRecord(layer, key, {"text": key} if value is None else value,
                        MemoryScope(project=project))


def count(store):
    with closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]


def schema(store):
    with closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()


def test_insert_exists_conflict_without_schema_change(store):
    before = schema(store)
    item = record("athena:one")
    assert store.put_if_absent(item) == "INSERTED"
    assert store.put_if_absent(item) == "EXISTS"
    assert store.put_if_absent(replace(item, value={"text": "different"})) == "CONFLICT"
    assert store.retrieve(item.scope, exact_key=item.key)[0].value == item.value
    assert count(store) == 1
    assert schema(store) == before


def test_batch_idempotency_and_atomic_conflict(store):
    batch = [record(f"athena:{i}", layer="decision" if i == 1 else "episodic")
             for i in range(3)]
    assert store.put_many(batch) == {"inserted": 3, "exists": 0, "conflicts": []}
    assert store.put_many(batch) == {"inserted": 0, "exists": 3, "conflicts": []}
    assert count(store) == 3
    result = store.put_many([record("new"), replace(batch[0], value={"changed": True}),
                             record("another")])
    assert result == {"inserted": 0, "exists": 0, "conflicts": [batch[0].key]}
    assert count(store) == 3


def test_batch_duplicate_conflict_rolls_back(store):
    assert store.put_many([record("same"), record("same", {"other": 1})]) == {
        "inserted": 0, "exists": 0, "conflicts": ["same"]}
    assert count(store) == 0


def test_empty_mixed_project_and_invalid_layer(store):
    assert store.put_many([]) == {"inserted": 0, "exists": 0, "conflicts": []}
    with pytest.raises(ValueError):
        store.put_many([record("a"), record("b", project="other")])
    with pytest.raises(ValueError):
        store.put_many([record("a"), record("b", layer="unknown")])
    with pytest.raises(ValueError):
        store.put_if_absent(record("a", layer="unknown"))
    assert count(store) == 0


def test_existing_revision_head_is_used(store):
    item = record("athena:revision")
    store.put(item)
    head = replace(item, value={"text": "new head"}, version=2)
    store.put(head)
    assert store.put_if_absent(head) == "EXISTS"
    assert store.put_if_absent(item) == "CONFLICT"
    assert count(store) == 2


def test_identity_includes_layer_and_scope(store):
    item = record("same")
    checkpoint = replace(item, layer="checkpoint")
    assert store.put_many([item, replace(item, layer="decision"), checkpoint,
                           replace(checkpoint, scope=MemoryScope(project="athena", task_id="t"))]) == {
        "inserted": 4, "exists": 0, "conflicts": []}
    # #716/#1170: derived evidence (episodic, decision, failure_pattern) is one
    # family per project across dispatch scopes, so a second task scope would
    # be a second effective head of the same family, which reads refuse as
    # EFFECTIVE_HEAD_AMBIGUOUS. Insert-only reports it as a conflict instead.
    assert store.put_many([replace(item, scope=MemoryScope(project="athena", task_id="t"))]) == {
        "inserted": 0, "exists": 0, "conflicts": ["same"]}


def test_shadow_pruning_preserves_athena_keys(store):
    athena = [record(f"athena:{i}", layer="episodic" if i % 2 else "decision")
              for i in range(1000)]
    tasks = [record(f"task:{i}") for i in range(1000)]
    store.put_many(athena + tasks)
    store.put_many_shadow([record("task:latest")], max_rows_per_project=10)
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT count(*) FROM adr001_memory WHERE key GLOB 'athena:*'").fetchone()[0] == 1000
        assert db.execute("SELECT count(*) FROM adr001_memory WHERE key GLOB 'task:*'").fetchone()[0] < 1000


def test_batch_single_transaction_and_configured_timeout(tmp_path, monkeypatch):
    store = SQLiteMemoryStorage(str(tmp_path / "memory.sqlite"), busy_timeout_seconds=0.123)
    connect = sqlite3.connect
    statements, timeouts = [], []

    def traced_connect(*args, **kwargs):
        db = connect(*args, **kwargs)
        timeouts.append(db.execute("PRAGMA busy_timeout").fetchone()[0])
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    store.put_many([record(str(i)) for i in range(3)])
    assert timeouts == [123]
    assert statements.count("BEGIN IMMEDIATE") == 1
    assert statements.count("COMMIT") == 1


def test_existing_store_supports_insert_only(store):
    existing = SQLiteMemoryStorage.existing(store.path)
    assert existing.put_if_absent(record("existing")) == "INSERTED"


def test_batch_performance(store):
    batch = [record(f"athena:{i}") for i in range(10000)]
    start = time.monotonic()
    assert store.put_many(batch)["inserted"] == 10000
    elapsed = time.monotonic() - start
    print(f"10,000-row put_many: {elapsed:.3f}s")
    assert elapsed < 10
