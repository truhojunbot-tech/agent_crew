"""#1227: generation-checked authority read view (athena#1220 design table).

Every case compares the opt-in fast reader with the canonical reader on rows
and typed outcomes. Temp DBs only.
"""
import hashlib
import json
import sqlite3
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import pytest

from agent_crew import memory_runtime as mr
from agent_crew.memory_runtime import (
    AuthorityViewCorrupt, MemoryRecord, MemoryScope, MemoryWriteRefused,
    SQLiteMemoryStorage, capture_owner_statement, effective_owner_statements,
)


def proof(mid, text, chat="42"):
    return {"status": "VERIFIED", "message_id": mid, "user_id": chat,
            "chat_id": chat, "ts": "2026-12-12T00:00:00Z",
            "text_sha256": hashlib.sha256(text.encode()).hexdigest()}


def capture(store, project, mid, text, supersedes=None):
    return capture_owner_statement(store, project=project, target_project=project,
                                   proof=proof(mid, text), text=text,
                                   source_ref="t", supersedes=supersedes)


def owner_value(mid, text, supersedes=()):
    return {"kind": "owner_statement", "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "message_id": mid, "chat_id": "42", "channel": "telegram",
            "timestamp": "t", "channel_ts": "t", "source_ref": "t",
            "verification_status": "VERIFIED", "supersedes": list(supersedes)}


def scope_json(**fields):
    return mr._canonical_scope_json(MemoryScope(**fields))


def raw(store):
    """An old or bypass writer: plain sqlite3, no runtime code."""
    return sqlite3.connect(store.path, timeout=5)


def raw_owner(store, project, mid, text, supersedes=(), key=None):
    with raw(store) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                   "VALUES ('authoritative',?,?,?,1,0)",
                   (key or f"owner:{project}:telegram:42:{mid}",
                    json.dumps(owner_value(mid, text, supersedes)), scope_json(project=project)))
    return f"owner:{project}:telegram:42:{mid}"


def generation(store):
    with raw(store) as db:
        return db.execute("SELECT generation FROM adr001_authority_control").fetchone()[0]


def outcome(project, store, **kw):
    try:
        return ("AVAILABLE", effective_owner_statements(store, project, **kw))
    except MemoryWriteRefused as exc:
        return ("REFUSED", exc.reason)
    except ValueError as exc:
        return ("ERROR", str(exc))


def agree(store, project):
    """Fast and canonical results match on rows and typed status."""
    fast = outcome(project, store, authority_view=True)
    assert fast == outcome(project, store)
    return fast


def canonical_rows(store, project):
    return store.retrieve(MemoryScope(project=project), layers={"authoritative"})


# Owner-supplied evidence (static values here; the live receipt is the
# owner's to supply at enable time, see the binding note).
BINDING = {"consumer_path": "athena/tools/read/memory_contract.py",
           "consumer_sha256": "60c7546bce5430a5b0ff7d097380dd9f1ddc5abd433bc90b73e8986f0e393d33",
           "consumer_commit": "fc1d4f2dbd32b7ccea9d10b3bbb31b1088bcf25a",
           "runtime_src": "/tmp/agent_crew/src", "runtime_commit": "test"}


def state(store, project):
    return store._authority_view_select(project)[0]


def make_store(tmp_path, *, enable=True):
    store = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    with raw(store) as db:
        db.execute("PRAGMA journal_mode=wal")
        # Provision the revision columns first, as on the live DB: adding
        # them later changes the bound schema capability (UNBOUND).
        SQLiteMemoryStorage._ensure_revision_columns(db)
    if enable:
        store.set_authority_view_enabled(True, BINDING)
    return store


@pytest.fixture
def seeded(tmp_path):
    store = make_store(tmp_path)
    first = capture(store, "alfred", "7", "Friday")
    second = capture(store, "alfred", "8", "Monday", supersedes=[first.key])
    capture(store, "halla", "9", "Halla")
    store.put(MemoryRecord("authoritative", "adr_rule:fleet", {"text": "fleet rule"},
                           MemoryScope(fleet="crew")))
    store.put(MemoryRecord("authoritative", "fact:alfred", {"text": "non-owner"},
                           MemoryScope(project="alfred")))
    assert store.refresh_authority_view(["alfred", "halla"])["status"] == "published"
    return store, first, second


def test_default_off_changes_nothing(tmp_path):
    store = make_store(tmp_path, enable=False)
    capture(store, "alfred", "7", "Friday")
    assert generation(store) == 1  # invalidation always runs
    assert store.refresh_authority_view(["alfred"]) == {
        "status": "discarded", "reason": "disabled", "projects": ["alfred"], "generation": None}
    assert store.authority_view_records("alfred") is None
    assert agree(store, "alfred")[0] == "AVAILABLE"


def test_published_view_equals_canonical_rows_and_statuses(seeded):
    store, _first, second = seeded
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) == canonical_rows(store, project)
    # Fleet ancestor and non-owner rows are in the payload; correction resolved.
    keys = {r.key for r in store.authority_view_records("alfred")}
    assert {"adr_rule:fleet", "fact:alfred"} <= keys
    assert agree(store, "alfred") == ("AVAILABLE", [r for r in canonical_rows(store, "alfred")
                                                   if r.key == second.key])
    # Empty set is a valid publication.
    assert store.refresh_authority_view(["empty"])["status"] == "published"
    assert store.authority_view_records("empty") == canonical_rows(store, "empty")
    assert agree(store, "empty") == ("AVAILABLE", [])


def test_invalidation_is_one_fixed_update_per_changed_row(seeded):
    store, *_ = seeded
    for name, sql in mr._AUTHORITY_VIEW_TRIGGERS[:3]:
        body = sql.split(" BEGIN ", 1)[1]
        assert body == mr._AUTHORITY_GENERATION_BUMP + " END", name
    before = generation(store)
    with raw(store) as db:
        changed = db.execute("UPDATE adr001_memory SET created=created+1 "
                             "WHERE layer='authoritative'").rowcount
    assert generation(store) == before + changed
    before = generation(store)
    with raw(store) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                   "VALUES ('episodic','e1','{}',?,1,0)", (scope_json(project="alfred"),))
    assert generation(store) == before  # other layers do not invalidate authority


@pytest.mark.parametrize("sql,args", [
    ("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
     "VALUES ('authoritative','fact:new','{\"text\":\"x\"}',?,1,0)", ("alfred",)),
    ("UPDATE adr001_memory SET value='{\"text\":\"overwritten\"}' WHERE key='fact:alfred'", ()),
    ("UPDATE adr001_memory SET invalidated_at=1 WHERE key='fact:alfred'", ()),
    ("UPDATE adr001_memory SET superseded_by='x' WHERE key='fact:alfred'", ()),
    ("DELETE FROM adr001_memory WHERE key='fact:alfred'", ()),
    ("UPDATE adr001_memory SET layer='episodic' WHERE key='fact:alfred'", ()),
    ("UPDATE adr001_memory SET scope=? WHERE key='fact:alfred'", ("halla",)),
    ("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
     "VALUES ('authoritative','adr_rule:fleet2','{\"text\":\"f\"}',?,1,0)", ("<fleet>",)),
], ids=["insert", "update-in-place", "invalidate", "supersede", "delete",
        "move-out-of-layer", "scope-move", "fleet-scope"])
def test_old_and_bypass_writer_invalidates_every_affected_view(seeded, sql, args):
    store, *_ = seeded
    before = generation(store)
    params = tuple(scope_json(fleet="crew") if a == "<fleet>" else scope_json(project=a)
                   for a in args)
    with raw(store) as db:
        db.execute(sql, params)
    assert generation(store) > before
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) is None
        agree(store, project)
    assert store.refresh_authority_view(["alfred", "halla"])["status"] == "published"
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) == canonical_rows(store, project)
        agree(store, project)


def test_move_into_authority_layer_invalidates(seeded):
    store, *_ = seeded
    with raw(store) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                   "VALUES ('episodic','fact:moved','{\"text\":\"m\"}',?,1,0)",
                   (scope_json(project="alfred"),))
    before = generation(store)
    with raw(store) as db:
        db.execute("UPDATE adr001_memory SET layer='authoritative' WHERE key='fact:moved'")
    assert generation(store) > before
    assert store.authority_view_records("alfred") is None


def test_scope_move_old_new_project_and_descendant_scope(seeded):
    store, *_ = seeded
    store.put(MemoryRecord("authoritative", "fact:issue", {"text": "descendant"},
                           MemoryScope(project="alfred", issue="5")))
    with raw(store) as db:
        db.execute("UPDATE adr001_memory SET scope=? WHERE key='fact:alfred'",
                   (scope_json(project="halla"),))
    assert store.authority_view_records("alfred") is None
    assert store.authority_view_records("halla") is None
    assert store.refresh_authority_view(["alfred", "halla"])["status"] == "published"
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) == canonical_rows(store, project)
        agree(store, project)
    assert "fact:alfred" in {r.key for r in store.authority_view_records("halla")}
    assert "fact:issue" not in {r.key for r in store.authority_view_records("alfred")}


def test_generation_cannot_rewind_and_control_row_is_permanent(seeded):
    store, *_ = seeded
    with raw(store) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE adr001_authority_control SET generation=0")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE adr001_authority_control SET epoch='x'")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM adr001_authority_control")


def test_unverified_invalidation_disables_fast_selection(seeded):
    store, *_ = seeded
    with raw(store) as db:
        db.execute("DROP TRIGGER adr001_authority_gen_au")
    assert store.authority_view_records("alfred") is None
    assert store.refresh_authority_view(["alfred"])["reason"] == "invalidation_unverified"
    agree(store, "alfred")


def test_bulk_correction_coalesces_into_one_attempt(seeded, monkeypatch):
    store, _first, second = seeded
    calls = []
    real = SQLiteMemoryStorage.refresh_authority_view
    monkeypatch.setattr(SQLiteMemoryStorage, "refresh_authority_view",
                        lambda self, projects: calls.append(list(projects)) or real(self, projects))
    scope = MemoryScope(project="alfred")
    batch = [MemoryRecord("authoritative", f"owner:alfred:telegram:42:{mid}",
                          owner_value(mid, f"t{mid}", [second.key]), scope)
             for mid in ("10", "11", "12")]
    assert store.put_many(batch)["inserted"] == 3
    assert calls == [["alfred", "halla"]]
    assert store.authority_view_records("alfred") == canonical_rows(store, "alfred")
    status, rows = agree(store, "alfred")
    assert status == "AVAILABLE" and {r.key for r in rows} == {r.key for r in batch}


@pytest.mark.parametrize("fault", ["rebuild", "serialization", "budget", "rows", "bytes"])
def test_bulk_correction_commits_and_invalidates_when_refresh_fails(seeded, monkeypatch, fault):
    store, _first, second = seeded
    if fault == "rebuild":
        monkeypatch.setattr(SQLiteMemoryStorage, "_authority_view_build",
                            lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    elif fault == "serialization":
        monkeypatch.setattr(mr, "_authority_view_encode",
                            lambda records: (_ for _ in ()).throw(TypeError("x")))
    elif fault == "budget":
        monkeypatch.setattr(mr, "AUTHORITY_VIEW_MAX_WORK_SECONDS", 0.0)
    elif fault == "rows":
        monkeypatch.setattr(mr, "AUTHORITY_VIEW_MAX_ROWS", 1)
    else:
        monkeypatch.setattr(mr, "AUTHORITY_VIEW_MAX_BYTES", 10)
    before = generation(store)
    batch = [MemoryRecord("authoritative", f"owner:alfred:telegram:42:{mid}",
                          owner_value(mid, f"t{mid}", [second.key]),
                          MemoryScope(project="alfred")) for mid in ("10", "11")]
    assert store.put_many(batch)["inserted"] == 2
    assert generation(store) == before + 2
    assert store.authority_view_records("alfred") is None
    status, rows = agree(store, "alfred")
    assert status == "AVAILABLE" and {r.key for r in rows} == {r.key for r in batch}
    if fault != "rebuild":
        expected = {"serialization": "serialization: TypeError", "budget": "work_time",
                    "rows": "rows", "bytes": "bytes"}[fault]
        assert store.refresh_authority_view(["alfred"])["reason"] == expected


def test_invalid_source_input_keeps_rejection_and_does_not_invalidate(seeded):
    store, *_ = seeded
    before = generation(store)
    with pytest.raises(ValueError):
        capture(store, "alfred", "20", "bad", supersedes=["owner:alfred:telegram:42:404"])
    assert generation(store) == before
    assert store.authority_view_records("alfred") == canonical_rows(store, "alfred")


def test_mutation_during_rebuild_cannot_publish_stale_generation(seeded, monkeypatch):
    store, _first, second = seeded
    store.put(MemoryRecord("authoritative", "fact:x", {"text": "x"}, MemoryScope(project="alfred")))
    real = mr._authority_view_complete
    fired = []

    def mutate_then_check(db, project, records):
        if not fired:
            fired.append(1)
            # WAL: a source writer commits while the producer snapshot is open.
            started = time.monotonic()
            raw_owner(store, "alfred", "30", "late", [second.key])
            assert time.monotonic() - started < 1.0
        return real(db, project, records)

    monkeypatch.setattr(mr, "_authority_view_complete", mutate_then_check)
    result = store.refresh_authority_view(["alfred"])
    assert result["status"] == "discarded" and result["reason"] == "generation_changed"
    assert store.authority_view_records("alfred") is None
    status, rows = agree(store, "alfred")
    assert status == "AVAILABLE" and [r.key for r in rows] == ["owner:alfred:telegram:42:30"]


def test_interrupted_publication_is_all_or_nothing(seeded):
    store, *_ = seeded
    with raw(store) as db:
        published = dict(db.execute("SELECT project,generation FROM adr001_authority_view"))
        db.execute("CREATE TRIGGER fail_halla BEFORE INSERT ON adr001_authority_view "
                   "WHEN NEW.project='halla' BEGIN SELECT RAISE(ABORT,'interrupted'); END")
    raw_owner(store, "alfred", "31", "c")
    result = store.refresh_authority_view(["alfred", "halla"])
    assert result["status"] == "discarded" and result["reason"].startswith("publish:")
    with raw(store) as db:
        assert dict(db.execute("SELECT project,generation FROM adr001_authority_view")) == published
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) is None
        agree(store, project)


def test_process_killed_mid_publication_exposes_no_partial_view(seeded):
    store, *_ = seeded
    raw_owner(store, "alfred", "32", "c")
    src = Path(mr.__file__).resolve().parents[1]
    script = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(src)!r})
        from agent_crew import memory_runtime
        from agent_crew.memory_runtime import SQLiteMemoryStorage
        # Bind the unpatched build identity; the patch below is the "crash".
        memory_runtime._authority_view_identity()
        real = SQLiteMemoryStorage._authority_view_write
        def write_then_die(db, *args):
            real(db, *args)
            os._exit(3)
        SQLiteMemoryStorage._authority_view_write = staticmethod(write_then_die)
        print(SQLiteMemoryStorage({store.path!r}).refresh_authority_view(["alfred", "halla"]))
    """)
    child = subprocess.run([sys.executable, "-c", script], timeout=60,
                           capture_output=True, text=True)
    assert child.returncode == 3, child.stdout + child.stderr
    current = generation(store)
    with raw(store) as db:
        assert db.execute("SELECT COUNT(*) FROM adr001_authority_view WHERE generation=?",
                          (current,)).fetchone()[0] == 0
    for project in ("alfred", "halla"):
        assert store.authority_view_records(project) is None
        agree(store, project)
    assert store.refresh_authority_view(["alfred", "halla"])["status"] == "published"
    assert store.authority_view_records("alfred") == canonical_rows(store, "alfred")


def test_shared_writer_contention_abandons_without_retry(seeded):
    store, *_ = seeded
    raw_owner(store, "alfred", "33", "c")
    holder = raw(store)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        result = store.refresh_authority_view(["alfred"])
        elapsed = time.monotonic() - started
        assert result["reason"] == "lock_wait"
        assert elapsed < mr.AUTHORITY_VIEW_LOCK_WAIT_SECONDS + 1.5
        # The contending source writer keeps its own semantics and commits.
        holder.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                       "VALUES ('authoritative','fact:held','{\"text\":\"h\"}',?,1,0)",
                       (scope_json(project="alfred"),))
        holder.commit()
    finally:
        holder.close()
    assert store.authority_view_records("alfred") is None
    assert "fact:held" in {r.key for r in canonical_rows(store, "alfred")}
    agree(store, "alfred")


def test_source_write_is_not_blocked_by_open_producer_snapshot(seeded, monkeypatch):
    store, *_ = seeded
    real = mr._authority_view_complete
    timings = []

    def write_from_other_writer(db, project, records):
        started = time.monotonic()
        store.put(MemoryRecord("authoritative", f"fact:during:{len(timings)}",
                               {"text": "d"}, MemoryScope(project="alfred")))
        timings.append(time.monotonic() - started)
        return real(db, project, records)

    monkeypatch.setattr(mr, "_authority_view_complete", write_from_other_writer)
    monkeypatch.setattr(SQLiteMemoryStorage, "_after_authority_write", lambda self: None)
    assert store.refresh_authority_view(["alfred"])["reason"] == "generation_changed"
    assert timings and max(timings) < 1.0


def test_omitted_correction_with_recomputed_manifest_is_rejected(seeded, monkeypatch):
    store, first, second = seeded
    raw_owner(store, "alfred", "34", "noise")
    real = SQLiteMemoryStorage._retrieve_snapshot

    def drop_correction(self, db, *args, **kwargs):
        return [r for r in real(self, db, *args, **kwargs) if r.key != second.key]

    monkeypatch.setattr(SQLiteMemoryStorage, "_retrieve_snapshot", drop_correction)
    # The dropped row would make the corrected original effective again with a
    # self-consistent payload and manifest; the completeness check refuses it.
    assert store.refresh_authority_view(["alfred"])["reason"] == "incomplete"
    monkeypatch.undo()
    assert store.authority_view_records("alfred") is None
    status, rows = agree(store, "alfred")
    assert status == "AVAILABLE" and first.key not in {r.key for r in rows}


@pytest.mark.parametrize("suffix,status", [
    ("@v2-" + "ab" * 16, "REFUSED"),          # ambiguous effective head
    ("@v2-not-a-revision", "ERROR"),          # malformed physical revision
])
def test_family_refusal_is_preserved(seeded, suffix, status):
    store, _first, second = seeded
    raw_owner(store, "alfred", "8", "Monday", key=second.key + suffix)
    assert store.refresh_authority_view(["alfred"])["reason"].startswith("source_refused")
    assert store.authority_view_records("alfred") is None
    result = agree(store, "alfred")
    assert result[0] == status
    if status == "REFUSED":
        assert result[1] == "EFFECTIVE_HEAD_AMBIGUOUS"


def test_rollback_during_rebuild_then_old_writer_correction(seeded, monkeypatch):
    store, _first, second = seeded
    raw_owner(store, "alfred", "35", "c", [second.key])
    real = mr._authority_view_complete

    def rollback_then_check(db, project, records):
        store.set_authority_view_enabled(False)
        return real(db, project, records)

    monkeypatch.setattr(mr, "_authority_view_complete", rollback_then_check)
    assert store.refresh_authority_view(["alfred"])["reason"] in {"disabled", "generation_changed"}
    monkeypatch.undo()
    calls = []
    monkeypatch.setattr(SQLiteMemoryStorage, "refresh_authority_view",
                        lambda self, projects: calls.append(projects))
    before = generation(store)
    raw_owner(store, "alfred", "36", "old writer", ["owner:alfred:telegram:42:35"])
    capture(store, "alfred", "37", "runtime writer", supersedes=["owner:alfred:telegram:42:36"])
    assert generation(store) == before + 2 and calls == []  # invalidation only
    assert store.authority_view_records("alfred") is None
    status, rows = agree(store, "alfred")
    assert status == "AVAILABLE" and [r.key for r in rows] == ["owner:alfred:telegram:42:37"]
    monkeypatch.undo()
    # Re-enabling never revives an old payload; a fresh build is required.
    store.set_authority_view_enabled(True, BINDING)
    assert store.authority_view_records("alfred") is None
    assert store.refresh_authority_view(["alfred"])["status"] == "published"
    assert agree(store, "alfred") == ("AVAILABLE", rows)


def test_same_length_tamper_fails_closed(seeded):
    store, *_ = seeded
    with raw(store) as db:
        payload = db.execute("SELECT payload FROM adr001_authority_view "
                             "WHERE project='alfred'").fetchone()[0]
        tampered = payload.replace(b"Monday", b"Sunday")
        assert tampered != payload and len(tampered) == len(payload)
        db.execute("UPDATE adr001_authority_view SET payload=? WHERE project='alfred'",
                   (tampered,))
    with pytest.raises(AuthorityViewCorrupt):
        effective_owner_statements(store, "alfred", authority_view=True)
    assert outcome("alfred", store)[0] == "AVAILABLE"


def test_corrupt_manifest_fails_closed_and_incompatible_identity_falls_back(seeded):
    store, *_ = seeded
    with raw(store) as db:
        manifest = json.loads(db.execute("SELECT manifest FROM adr001_authority_view "
                                         "WHERE project='halla'").fetchone()[0])
        db.execute("UPDATE adr001_authority_view SET manifest='{' WHERE project='halla'")
        manifest["runtime_build"] = "0" * 64
        db.execute("UPDATE adr001_authority_view SET manifest=? WHERE project='alfred'",
                   (json.dumps(manifest | {"project": "alfred",
                                           "query": mr._authority_view_query("alfred")}),))
    with pytest.raises(AuthorityViewCorrupt):
        store.authority_view_records("halla")
    assert store.authority_view_records("alfred") is None
    agree(store, "alfred")


def test_readonly_existing_storage_selects_the_view(seeded):
    store, *_ = seeded
    reader = SQLiteMemoryStorage.existing(store.path)
    assert reader.authority_view_records("alfred") == canonical_rows(store, "alfred")
    assert agree(reader, "alfred")[0] == "AVAILABLE"


def test_legacy_db_without_view_tables_falls_back(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE adr001_memory (layer TEXT,key TEXT,value TEXT,scope TEXT,"
                   "version INTEGER,created REAL, PRIMARY KEY(layer,key,scope))")
        db.execute("INSERT INTO adr001_memory VALUES ('authoritative',?,?,?,1,0)",
                   ("owner:alfred:telegram:42:1", json.dumps(owner_value("1", "a")),
                    scope_json(project="alfred")))
    reader = SQLiteMemoryStorage.existing(str(path))
    assert reader.authority_view_records("alfred") is None
    assert agree(reader, "alfred")[0] == "AVAILABLE"


# -- review r0 of PR #1228 ----------------------------------------------------

def _gap_drop(db):
    db.execute("DROP TRIGGER adr001_authority_gen_au")


def _gap_alter(db):
    db.execute("DROP TRIGGER adr001_authority_gen_au")
    db.execute("CREATE TRIGGER adr001_authority_gen_au AFTER UPDATE ON adr001_memory "
               "WHEN NEW.layer='nothing' BEGIN SELECT 1; END")


def _gap_rewind(db):
    # Guard dropped too, then the generation is rewound to the published G.
    db.execute("DROP TRIGGER adr001_authority_gen_au")
    db.execute("DROP TRIGGER adr001_authority_control_bu")


def _repair_reopen(store):
    SQLiteMemoryStorage(store.path)


def _repair_disable(store):
    store.set_authority_view_enabled(False)


def _repair_reenable(store):
    store.set_authority_view_enabled(True, BINDING)


@pytest.mark.parametrize("gap", [_gap_drop, _gap_alter, _gap_rewind])
@pytest.mark.parametrize("repair", [_repair_reopen, _repair_disable, _repair_reenable])
def test_coverage_gap_repair_never_revives_a_pre_gap_view(seeded, gap, repair):
    store, *_ = seeded
    with raw(store) as db:
        epoch, published = db.execute(
            "SELECT epoch,generation FROM adr001_authority_control").fetchone()
        gap(db)
        db.execute("UPDATE adr001_memory SET value='{\"text\":\"gap write\"}' "
                   "WHERE key='fact:alfred'")
        if gap is _gap_rewind:
            db.execute("UPDATE adr001_authority_control SET generation=?", (published,))
    assert state(store, "alfred") == "UNVERIFIED"
    repair(store)
    with raw(store) as db:
        new_epoch, current = db.execute(
            "SELECT epoch,generation FROM adr001_authority_control").fetchone()
    assert mr._authority_view_triggers_intact(raw(store))
    assert new_epoch != epoch and current > published
    assert store.authority_view_records("alfred") is None
    assert state(store, "alfred") in {"DISABLED", "STALE"}
    agree(store, "alfred")
    # A fresh, bound, generation-checked build is the only way back.
    store.set_authority_view_enabled(True, BINDING)
    assert store.refresh_authority_view(["alfred"])["status"] == "published"
    rows = store.authority_view_records("alfred")
    assert rows == canonical_rows(store, "alfred")
    assert {"text": "gap write"} in [r.value for r in rows]


def test_intact_reopen_keeps_epoch_and_view(seeded):
    store, *_ = seeded
    with raw(store) as db:
        before = db.execute("SELECT epoch,generation FROM adr001_authority_control").fetchone()
    SQLiteMemoryStorage(store.path)
    with raw(store) as db:
        assert db.execute("SELECT epoch,generation FROM adr001_authority_control"
                          ).fetchone() == before
    assert state(store, "alfred") == "SELECTED"


def test_in_flight_rebuild_cannot_promote_across_a_gap_repair(seeded, monkeypatch):
    store, *_ = seeded
    raw_owner(store, "alfred", "40", "c")
    real = mr._authority_view_complete

    def gap_and_repair(db, project, records):
        with raw(store) as other:
            other.execute("DROP TRIGGER adr001_authority_gen_au")
            other.execute("UPDATE adr001_memory SET value='{\"text\":\"gap\"}' "
                          "WHERE key='fact:alfred'")
        SQLiteMemoryStorage(store.path)
        return real(db, project, records)

    monkeypatch.setattr(mr, "_authority_view_complete", gap_and_repair)
    assert store.refresh_authority_view(["alfred"])["reason"] in {"disabled", "generation_changed"}
    assert store.authority_view_records("alfred") is None
    agree(store, "alfred")


@pytest.mark.parametrize("where", ["before_write", "before_commit"])
def test_publication_wall_clock_budget_rolls_back(seeded, monkeypatch, where):
    store, *_ = seeded
    raw_owner(store, "alfred", "41", "c")
    with raw(store) as db:
        published = list(db.execute("SELECT * FROM adr001_authority_view ORDER BY project"))
    monkeypatch.setattr(mr, "AUTHORITY_VIEW_PUBLISH_SECONDS", 0.05)
    real = SQLiteMemoryStorage._authority_view_write

    def delayed(db, epoch, generation, entries, deadline):
        if where == "before_write":
            time.sleep(0.1)  # a pause before a short INSERT runs no opcodes
        real(db, epoch, generation, entries, float("inf"))
        if where == "before_commit":
            time.sleep(0.1)

    monkeypatch.setattr(SQLiteMemoryStorage, "_authority_view_write", staticmethod(delayed))
    result = store.refresh_authority_view(["alfred", "halla"])
    assert result["status"] == "discarded" and result["reason"] == "publish_time"
    with raw(store) as db:
        assert list(db.execute("SELECT * FROM adr001_authority_view ORDER BY project")) == published
    assert store.authority_view_records("alfred") is None
    agree(store, "alfred")


def _other_owner_key(project, channel, chat_id, message_id):
    return "owner:" + "|".join((project, channel, chat_id, message_id))


@pytest.fixture
def fresh_identity():
    mr._authority_view_identity.cache_clear()
    yield
    mr._authority_view_identity.cache_clear()


@pytest.mark.parametrize("target,value", [
    ("_SCOPE_FIELDS", ("project", "fleet", "worktree", "issue", "task_id",
                       "context_generation", "provider_session")),
    ("owner_statement_key", _other_owner_key),
    ("_REVISION_KEY_SUFFIX", __import__("re").compile(r"@r[0-9]+$")),
    ("AUTHORITY_VIEW_MAX_ROWS", 4999),
], ids=["scope-fields", "owner-key", "revision-regex", "producer-ceiling"])
def test_dependency_closure_change_unbinds_the_view(seeded, monkeypatch, fresh_identity,
                                                    target, value):
    store, *_ = seeded
    before = mr._authority_view_identity()
    assert state(store, "alfred") == "SELECTED"
    monkeypatch.setattr(mr, target, value)
    mr._authority_view_identity.cache_clear()
    assert mr._authority_view_identity() != before
    assert state(store, "alfred") == "UNBOUND"
    assert store.refresh_authority_view(["alfred"])["reason"] == "unbound"
    monkeypatch.undo()
    mr._authority_view_identity.cache_clear()
    assert state(store, "alfred") == "SELECTED"


def test_consumer_side_dependency_change_unbinds(seeded, monkeypatch, fresh_identity):
    from agent_crew import memory
    store, *_ = seeded
    monkeypatch.setattr(memory, "same_memory_project", _other_owner_key)
    mr._authority_view_identity.cache_clear()
    assert state(store, "alfred") == "UNBOUND"


@pytest.mark.parametrize("sql", [
    "ALTER TABLE adr001_memory ADD COLUMN extra TEXT NULL",
    "INSERT INTO adr001_migrations(name) VALUES ('future_v9')",
], ids=["column", "migration"])
def test_schema_capability_change_unbinds_without_a_source_write(seeded, sql):
    store, *_ = seeded
    before = generation(store)
    with raw(store) as db:
        db.execute(sql)
    assert generation(store) == before
    assert state(store, "alfred") == "UNBOUND"
    agree(store, "alfred")


@pytest.mark.parametrize("binding", [None, {}, {**BINDING, "consumer_sha256": "abc"},
                                     {**BINDING, "runtime_commit": ""}])
def test_enable_requires_owner_binding(tmp_path, binding):
    store = make_store(tmp_path, enable=False)
    with pytest.raises(ValueError):
        store.set_authority_view_enabled(True, binding)
    assert state(store, "alfred") == "DISABLED"


def test_enabled_without_binding_is_unbound(seeded):
    store, *_ = seeded
    with raw(store) as db:
        db.execute("UPDATE adr001_authority_control SET binding=NULL")
    assert state(store, "alfred") == "UNBOUND"
    assert store.refresh_authority_view(["alfred"])["reason"] == "unbound"
    agree(store, "alfred")


def test_binding_records_consumer_runtime_and_schema(seeded):
    store, *_ = seeded
    with raw(store) as db:
        bound = json.loads(db.execute("SELECT binding FROM adr001_authority_control"
                                      ).fetchone()[0])
        schema = mr._authority_view_schema(db)
    identity = mr._authority_view_identity()
    assert {k: bound[k] for k in BINDING} == BINDING
    assert bound["runtime_build"] == identity["runtime_build"]
    assert bound["producer_build"] == identity["producer_build"]
    assert bound["schema"] == schema
    store.set_authority_view_enabled(False)
    with raw(store) as db:
        assert db.execute("SELECT binding FROM adr001_authority_control").fetchone() == (None,)


def test_build_identity_is_identical_across_processes_and_hash_seeds():
    # A frozenset's repr follows PYTHONHASHSEED; the writer's bound identity
    # and the reader's must still agree in separate processes.
    src = str(Path(mr.__file__).resolve().parents[1])
    code = ("import sys; sys.path.insert(0, %r); from agent_crew import memory_runtime as m; "
            "print(m._authority_view_identity())" % src)
    seen = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=60, env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}
                           ).stdout for seed in ("1", "2", "3")}
    assert len(seen) == 1 and "runtime_build" in seen.pop()
