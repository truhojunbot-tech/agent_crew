import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from agent_crew.memory_runtime import (MemoryRecord, MemoryScope, MemoryWriteRefused,
                                       SQLiteMemoryStorage)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))

    def write(entries):
        path.write_text(json.dumps(entries))
        return path

    write({"athena": {"project": "athena", "key_prefixes": ["athena:", "ath2:"],
                      "layers": ["episodic", "decision"]}})
    return write


@pytest.fixture
def store(tmp_path, registry):
    return SQLiteMemoryStorage(str(tmp_path / "memory.sqlite"))


def record(key, value=None, layer="episodic", project="athena"):
    return MemoryRecord(layer, key, {"text": key} if value is None else value,
                        MemoryScope(project=project))


def count(store):
    with closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0]


def refused(reason, call, *args):
    with pytest.raises(MemoryWriteRefused) as exc:
        call(*args)
    assert exc.value.reason == reason
    assert isinstance(exc.value, ValueError)


def test_registered_writer_matches_raw_results(tmp_path, store):
    raw = SQLiteMemoryStorage(str(tmp_path / "raw.sqlite"))
    w = store.writer("athena")
    item = record("athena:one", {"text": "x", "prov": {"writer": "athena"}})
    for rec in (item, item, replace(item, value={"text": "different"})):
        assert w.put_if_absent(rec) == raw.put_if_absent(rec)
    assert [w.put_if_absent(item)] == ["EXISTS"]
    batch = [record("athena:a"), record("ath2:b", layer="decision")]
    for b in (batch, batch, [replace(batch[0], value={"changed": 1})]):
        assert w.put_many(b) == raw.put_many(b)
    assert w.put_many([]) == raw.put_many([])
    assert count(store) == count(raw) == 3


@pytest.mark.parametrize("reason,rec", [
    ("SCOPE_MISMATCH", record("athena:x", project="other")),
    ("KEY_OUTSIDE_PREFIX", record("other:x")),
    ("LAYER_NOT_ALLOWED", record("athena:x", layer="authoritative")),
    ("WRITER_MISMATCH", record("athena:x", {"prov": {"writer": "mallory"}})),
])
def test_record_refusals_write_nothing(store, reason, rec):
    w = store.writer("athena")
    original = json.dumps(rec.value, sort_keys=True)
    refused(reason, w.put_if_absent, rec)
    refused(reason, w.put_many, [record("athena:ok"), rec, record("athena:ok2")])
    assert count(store) == 0
    assert json.dumps(rec.value, sort_keys=True) == original


def test_registered_layer_outside_layers_is_refused(store, registry):
    registry({"athena": {"project": "athena", "key_prefixes": ["athena:"],
                         "layers": ["bogus"]}})
    refused("LAYER_NOT_ALLOWED", store.writer("athena").put_if_absent,
            record("athena:x", layer="bogus"))
    assert count(store) == 0


def test_unknown_writer(store):
    refused("UNKNOWN_WRITER", store.writer, "mallory")


@pytest.mark.parametrize("content", [
    None, "{not json", "[]",
    json.dumps({"athena": {"project": "athena", "key_prefixes": "athena:", "layers": []}}),
    json.dumps({"athena": {"project": "athena", "key_prefixes": [""], "layers": ["episodic"]}}),
    json.dumps({"athena": {"project": "", "key_prefixes": ["a"], "layers": ["episodic"]}}),
    json.dumps({"athena": {"project": "athena", "key_prefixes": ["athena:"],
                           "layers": ["episodic"]}, "bad": "entry"}),
])
def test_registry_unavailable_never_allows(tmp_path, monkeypatch, content):
    path = tmp_path / "missing" / "writers.json"
    if content is not None:
        path.parent.mkdir()
        path.write_text(content)
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))
    store = SQLiteMemoryStorage(str(tmp_path / "memory.sqlite"))
    refused("REGISTRY_UNAVAILABLE", store.writer, "athena")
    assert count(store) == 0


def test_registry_edit_applies_on_next_writer_call(store, registry):
    before = store.writer("athena")
    registry({"athena": {"project": "athena", "key_prefixes": ["new:"],
                         "layers": ["episodic"]}})
    assert before.put_if_absent(record("athena:old")) == "INSERTED"
    after = store.writer("athena")
    refused("KEY_OUTSIDE_PREFIX", after.put_if_absent, record("athena:x"))
    assert after.put_if_absent(record("new:x")) == "INSERTED"
    registry({})
    refused("UNKNOWN_WRITER", store.writer, "athena")
