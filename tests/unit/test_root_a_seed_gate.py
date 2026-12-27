"""T77/T93–T101 on populated SQLite backups; never open the live store."""
import json
import sqlite3
import time
from dataclasses import replace

import pytest

from agent_crew.decision_rule_gate import (
    META_RULE_IDS, RuleGate, SeedDefinition, canonical_json,
    fleet_config_allowed, lifecycle_selection_missing, resolve_ranked_rule,
)
from agent_crew.memory_runtime import (
    EffectiveHeadAmbiguous, MemoryRecord, MemoryScope, SQLiteMemoryStorage,
    _canonical_scope_json,
)

FLEET = MemoryScope(fleet="fleet")
PROJECT = MemoryScope(fleet="fleet", project="fixture")
PIN = "a" * 40


@pytest.fixture(params=["adr_rule:fixture", "owner_principle:fixture"])
def populated_copy(tmp_path, request):
    key = request.param
    value = ({"text": "fleet configuration", "governs": ["fleet_config"]}
             if key.startswith("adr_rule:") else {"subject": "fleet configuration"})
    seeds = {key: SeedDefinition(value, "fixtures/seeds.py", PIN)}
    original = SQLiteMemoryStorage(str(tmp_path / "populated.db"))
    original.put(MemoryRecord("procedural", key, value, FLEET))
    # An actual populated source, not an empty database or a live-store read.
    original.put_many([MemoryRecord("decision", f"task:{n}", {"text": "unrelated"}, PROJECT)
                       for n in range(110)])
    original.put(MemoryRecord("procedural", key, {**value, "old": True}, FLEET, 2))
    original.put(MemoryRecord("procedural", key, value, FLEET, 3))
    path = tmp_path / "copy.db"
    with sqlite3.connect(original.path) as source, sqlite3.connect(path) as copy:
        source.backup(copy)
    store = SQLiteMemoryStorage.existing(str(path))
    gate = RuleGate(store, seeds.get, canonical_json)
    return store, gate, key, value, seeds


def resolve(gate, key, action="fleet_config"):
    return resolve_ranked_rule(gate, key, action, scope=PROJECT)


def selection(key):
    return dict(rule_id=key, project="fixture", c=1, b=1, r=1, H=1,
                weighted_before=10, weighted_after=1, saving=9, cost=1)


def deny_all(gate, key, reason):
    assert resolve(gate, key).reason == reason
    assert not resolve(gate, key).allowed
    assert "governing_rule" in lifecycle_selection_missing(gate, selection(key))
    assert fleet_config_allowed(gate, key, project="fixture") is False


def test_t93_exact_seed_and_superseded_history(populated_copy):
    store, gate, key, value, _ = populated_copy
    result = resolve(gate, key)
    assert result.allowed
    assert result.rule == {"key": key, **value, "governs": ["fleet_config"]}
    assert result.receipt["revision"] == 3
    assert result.receipt["incarnation"] is None
    assert fleet_config_allowed(gate, key, project="fixture")
    assert not resolve(gate, key, "lifecycle")
    assert gate.recheck(result.receipt, "fleet_config", scope=PROJECT).allowed
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM adr001_memory").fetchone()[0] == 113


def test_t94_changed_governs_never_launders_source(populated_copy):
    store, gate, key, value, _ = populated_copy
    store.put(MemoryRecord("procedural", key, {**value, "governs": ["lifecycle"]}, FLEET, 4))
    deny_all(gate, key, "INDEX_MISMATCH")
    assert not resolve(gate, key, "lifecycle")


def test_t95_undefined_key_negative(populated_copy):
    store, gate, key, value, _ = populated_copy
    undefined = key.split(":")[0] + ":undefined"
    store.put(MemoryRecord("procedural", undefined, value, FLEET))
    replay = {
        "undefined_seed_resolved": resolve(gate, undefined).allowed,
        "fleet_config_allowed": fleet_config_allowed(gate, undefined, project="fixture"),
    }
    assert replay == {"undefined_seed_resolved": False, "fleet_config_allowed": False}
    deny_all(gate, undefined, "UNDEFINED_SEED")


def test_t96_reseed_idempotent_and_nonseed_lifecycle(populated_copy):
    store, gate, key, value, _ = populated_copy
    store.put(MemoryRecord("procedural", key, value, FLEET, 4))
    assert resolve(gate, key).receipt["revision"] == 3
    store.put(MemoryRecord("procedural", "standing:lifecycle", {"subject": "renew session"}, FLEET))
    receipt = resolve(gate, "standing:lifecycle", "lifecycle").receipt
    assert receipt["incarnation"]
    assert not lifecycle_selection_missing(gate, selection("standing:lifecycle"))
    store.put(MemoryRecord("procedural", "standing:lifecycle",
                           {"subject": "renew session", "text": "new"}, FLEET, 2))
    assert gate.recheck(receipt, "lifecycle", scope=PROJECT).reason == "AUTHORITY_CHANGED"
    assert resolve(gate, "standing:lifecycle", "lifecycle").receipt["incarnation"] == receipt["incarnation"]


@pytest.mark.parametrize("verb", ["STOP", "HOLD", "RETIRE"])
def test_t97_unproven_only_removes_permission(populated_copy, verb):
    store, gate, key, value, seeds = populated_copy
    seeds[key] = replace(seeds[key], value={**value, "verb": verb})
    result = resolve(gate, key)
    assert result.reason == "INDEX_MISMATCH"
    assert result.protective and not result.allowed


@pytest.mark.parametrize("case", [98, 99, 100, 101])
def test_t98_t101_full_tuple_failure_cases(populated_copy, case):
    store, gate, key, value, _ = populated_copy
    # The mutations are real store writes, apart from deletion modelling loss.
    if case == 98:
        with sqlite3.connect(store.path) as db:
            db.execute("DELETE FROM adr001_memory WHERE layer='procedural'")
    if case == 99:
        store.put(MemoryRecord("procedural", key, {**value, "invalidated_at": 1}, FLEET, 4))
    if case == 100:
        store.put(MemoryRecord("procedural", key, {**value, "extra": True}, FLEET, 4))
    layer, scope = ("decision", FLEET) if case in {98, 101} else ("procedural", PROJECT)
    store.put(MemoryRecord(layer, key, value, scope))
    deny_all(gate, key, "INDEX_MISMATCH")
    assert resolve(gate, key).competitors == ({"layer": layer, "scope": json.loads(_canonical_scope_json(scope))},)


def test_complete_probe_ignores_ranked_truncation(populated_copy, monkeypatch):
    store, gate, key, value, _ = populated_copy
    monkeypatch.setattr(store, "retrieve", lambda *a, **kw: [])
    store.put(MemoryRecord("procedural", key, value, PROJECT))
    deny_all(gate, key, "INDEX_MISMATCH")


def test_ambiguity_every_writer_and_reader(populated_copy):
    store, gate, key, value, _ = populated_copy
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) VALUES (?,?,?,?,?,?)",
                   ("procedural", key + "@v9-" + "b"*32, json.dumps(value),
                    _canonical_scope_json(FLEET), 9, time.time()))
    deny_all(gate, key, "EFFECTIVE_HEAD_AMBIGUOUS")
    operations = [
        lambda: store.retrieve(PROJECT, exact_key=key),
        lambda: store.put(MemoryRecord("procedural", key, value, FLEET, 10)),
        lambda: store.put_many([MemoryRecord("procedural", key, value, FLEET)]),
        lambda: store.compare_and_set([(MemoryRecord("procedural", key, value, FLEET, 10), 3)]),
    ]
    for operation in operations:
        with pytest.raises(EffectiveHeadAmbiguous):
            operation()


@pytest.mark.parametrize("error,reason", [(sqlite3.OperationalError("query"), "AUTHORITY_QUERY_ERROR"),
                                         (TimeoutError(), "AUTHORITY_TIMEOUT"),
                                         (RuntimeError(), "AUTHORITY_UNPROVEN")])
def test_query_failure_is_typed(populated_copy, monkeypatch, error, reason):
    store, gate, key, _, _ = populated_copy
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(store, "_family_rows", fail)
    deny_all(gate, key, reason)


def test_expired_deadline(populated_copy):
    _, gate, key, _, _ = populated_copy
    assert gate.resolve_ranked_rule(key, "fleet_config", scope=PROJECT,
                                    deadline=time.monotonic()-1).reason == "AUTHORITY_TIMEOUT"


def test_t77_standing_decision_excluded_no_write(populated_copy):
    store, gate, _, _, _ = populated_copy
    for state in ({}, {"expires_at": 1}, {"released": True}, {"superseded": True}):
        value = {"verb": "STOP", **state}
        key = "standing_decision:fixture:" + str(len(state)) + str(state).replace(" ", "")
        store.put(MemoryRecord("decision", key, value, PROJECT))
        before = store.retrieve(PROJECT, exact_key=key)
        assert not resolve(gate, key)
        assert store.retrieve(PROJECT, exact_key=key) == before


def test_meta_exclusion_and_owner_canonical_inference(populated_copy):
    store, gate, key, value, _ = populated_copy
    for meta in META_RULE_IDS:
        assert resolve(gate, meta).reason == "RULE_EXCLUDED"
    if key.startswith("owner_principle:"):
        assert "governs" not in value
        store.put(MemoryRecord("procedural", key, {**value, "governs": ["lifecycle"]}, FLEET, 4))
        deny_all(gate, key, "INDEX_MISMATCH")


def test_t38_prefix_neighbor_and_revision_key(tmp_path):
    store = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    for key in ("standing:x@vX", "standing:x"):
        store.put(MemoryRecord("procedural", key, {"text": key}, FLEET))
    assert [r.key for r in store.retrieve(FLEET, exact_key="standing:x")] == ["standing:x"]
    assert store.retrieve(FLEET, exact_key="standing:x@v2-" + "a"*32) == []


def test_t57_recreation_changes_incarnation(populated_copy):
    store, gate, _, _, _ = populated_copy
    key, value = "standing:config", {"subject": "fleet configuration"}
    store.put(MemoryRecord("decision", key, value, FLEET))
    receipt = resolve(gate, key).receipt
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM adr001_memory WHERE key=?", (key,))
    store.put(MemoryRecord("decision", key, value, FLEET))
    assert gate.recheck(receipt, "fleet_config", scope=PROJECT).reason == "AUTHORITY_CHANGED"
    assert gate.recheck({}, "fleet_config", scope=PROJECT).reason == "AUTHORITY_UNPROVEN"

@pytest.mark.parametrize("family", ["adr_rule", "owner_principle"])
@pytest.mark.parametrize("mutation", ["changed", "removed", "duplicate", "undefined"])
def test_lifecycle_seed_positive_then_denial(tmp_path, family, mutation):
    key = family + ":lifecycle"
    value = ({"text": "renew session", "governs": ["lifecycle"]}
             if family == "adr_rule" else {"subject": "renew session"})
    source = SQLiteMemoryStorage(str(tmp_path / "source.db"))
    source.put(MemoryRecord("procedural", key, {"subject": "old"}, FLEET))
    source.put(MemoryRecord("procedural", key, value, FLEET, 2))
    copy_path = tmp_path / "copy.db"
    with sqlite3.connect(source.path) as original, sqlite3.connect(copy_path) as copy:
        original.backup(copy)
    store = SQLiteMemoryStorage.existing(str(copy_path))
    seeds = {key: SeedDefinition(value, "fixtures/seeds.py", PIN)}
    gate = RuleGate(store, seeds.get, canonical_json)
    assert resolve(gate, key, "lifecycle").allowed
    assert not lifecycle_selection_missing(gate, selection(key))
    assert not fleet_config_allowed(gate, key, project="fixture")
    if mutation == "changed":
        store.put(MemoryRecord("procedural", key, {**value, "extra": True}, FLEET, 3))
    elif mutation == "removed":
        with sqlite3.connect(store.path) as db:
            db.execute("DELETE FROM adr001_memory WHERE layer='procedural'")
    elif mutation == "duplicate":
        store.put(MemoryRecord("procedural", key, value, PROJECT))
    else:
        seeds.clear()
    assert not resolve(gate, key, "lifecycle").allowed
    assert "governing_rule" in lifecycle_selection_missing(gate, selection(key))
