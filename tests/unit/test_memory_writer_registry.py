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


# Cross-owner negative tests (#1141 S0.1, decision A: Alfred 20261205t110631z,
# athena#878 c7436924774). The guard is mistake-proofing, not authentication.

TWO_OWNERS = {
    "athena-journal": {"project": "athena", "key_prefixes": ["athena:"],
                       "layers": ["episodic", "decision"]},
    "other-writer": {"project": "other", "key_prefixes": ["other:"],
                     "layers": ["episodic", "decision"]},
}


@pytest.fixture
def owners(store, registry):
    registry(TWO_OWNERS)
    return store


@pytest.mark.parametrize("reason,rec", [
    ("SCOPE_MISMATCH", record("other:x", project="athena")),
    ("KEY_OUTSIDE_PREFIX", record("athena:x", project="other")),
    ("WRITER_MISMATCH", record("other:x", {"prov": {"writer": "athena-journal"}},
                               project="other")),
])
def test_other_writer_cannot_write_athena_rows(owners, reason, rec):
    w = owners.writer("other-writer")
    refused(reason, w.put_if_absent, rec)
    refused(reason, w.put_many, [rec])
    assert count(owners) == 0


@pytest.mark.parametrize("reason,rec", [
    ("SCOPE_MISMATCH", record("athena:x", project="other")),
    ("KEY_OUTSIDE_PREFIX", record("other:x", project="athena")),
    ("WRITER_MISMATCH", record("athena:x", {"prov": {"writer": "other-writer"}})),
])
def test_athena_writer_cannot_write_other_rows(owners, reason, rec):
    w = owners.writer("athena-journal")
    refused(reason, w.put_if_absent, rec)
    refused(reason, w.put_many, [rec])
    assert count(owners) == 0


def test_mixed_batch_with_one_athena_record_writes_nothing(owners):
    w = owners.writer("other-writer")
    batch = [record("other:a", project="other"), record("athena:x"),
             record("other:b", project="other")]
    refused("SCOPE_MISMATCH", w.put_many, batch)
    assert count(owners) == 0


@pytest.mark.parametrize("prefix_a,prefix_b", [
    ("athena:", "athena:"), ("athena:", "athena:sub:"), ("athena:sub:", "athena:"),
])
def test_overlapping_owners_of_one_project_refuse_every_writer(
        store, registry, prefix_a, prefix_b):
    registry({
        "athena-journal": {"project": "athena", "key_prefixes": [prefix_a],
                           "layers": ["episodic"]},
        "athena-shadow": {"project": "athena", "key_prefixes": ["zzz:", prefix_b],
                          "layers": ["episodic"]},
    })
    for wid in ("athena-journal", "athena-shadow"):
        with pytest.raises(MemoryWriteRefused) as exc:
            store.writer(wid)
        assert exc.value.reason == "REGISTRY_UNAVAILABLE"
        assert "athena-journal" in str(exc.value) and "athena-shadow" in str(exc.value)
    assert count(store) == 0


def test_disjoint_owners_of_one_project_are_accepted(store, registry):
    registry({
        "athena-journal": {"project": "athena", "key_prefixes": ["athena:j:"],
                           "layers": ["episodic"]},
        "athena-notes": {"project": "athena", "key_prefixes": ["athena:n:"],
                         "layers": ["episodic"]},
    })
    assert store.writer("athena-journal").put_if_absent(record("athena:j:1")) == "INSERTED"
    refused("KEY_OUTSIDE_PREFIX", store.writer("athena-notes").put_if_absent,
            record("athena:j:2"))
    assert count(store) == 1


def test_guard_is_not_authentication_documented():
    # Any same-user process can obtain any writer handle (e.g. athena-journal)
    # and write athena:cross-owner through it. That is by design (decision A);
    # the docstring must say so rather than imply caller authentication.
    from agent_crew.memory_runtime import MemoryWriter
    assert "not authentication" in MemoryWriter.__doc__
