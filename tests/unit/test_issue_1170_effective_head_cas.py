"""#1170 + #716 — every CAS, recheck and transition binds the effective logical row.

Verifies the invariant from issue #1170 across both SQLiteMemoryStorage and
HybridMemoryStorage: one storage helper (`_resolve_effective_head`) resolves
(layer, logical key, scope) to the current effective head (`superseded_by IS
NULL`, `invalidated_at IS NULL`, no `$.invalidated_at` / `$.superseded_at` /
`$.superseded`, following `key@v...` via `_revision_head`), and every CAS /
recheck / UPDATE uses it inside the same IMMEDIATE transaction.

All act steps go through the real registered writer / public storage APIs
(no raw SQL in the act step).
"""
import copy
import json
import sqlite3
import time

import pytest

from agent_crew import memory_runtime as mr
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_runtime import (
    EFFECTIVE_HEAD_MISMATCH, EffectiveHeadMismatch, HybridMemoryStorage,
    MemoryRecord, MemoryScope, SQLiteMemoryStorage,
)

T_CREATE = 1_800_000_000.0
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]


@pytest.fixture(autouse=True)
def writers(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    path.write_text(json.dumps({
        "pl-proj-a": {
            "project": "proj-a",
            "key_prefixes": [pl.KEY_PREFIX, "rule:"],
            "layers": [pl.LAYER, "failure_pattern", "decision"],
        },
    }))
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))


@pytest.fixture(params=["sqlite", "hybrid"])
def store(tmp_path, request):
    path = str(tmp_path / "memory.db")
    return SQLiteMemoryStorage(path) if request.param == "sqlite" else HybridMemoryStorage(path)


@pytest.fixture
def clock(monkeypatch):
    state = {"t": float(int(time.time())) - 1000.0}
    monkeypatch.setattr(pl, "_clock", lambda: state["t"])
    return state


def W(store):
    return store.writer("pl-proj-a")


def create(store, event="evt-1", **kw):
    return pl.create_at_decision(
        W(store), project="proj-a", source_event_id=event,
        decision_ref=f"decision:{event}", source_ref=f"task:{event}",
        title=f"Check {event}", rule=f"Verify {event} first",
        trigger={"outcome_signature": f"failed: {event}"}, evidence=TWO,
        scope={"repos": [event]}, required_action="verify", now=T_CREATE, **kw)


def promote(store, cand, **kw):
    return pl.promote_candidate(W(store), project="proj-a", candidate_id=cand,
                                approver=COORD, **kw)


def _all_rows(store):
    with sqlite3.connect(store.path) as db:
        return db.execute(
            "SELECT rowid, layer, key, value, version FROM adr001_memory ORDER BY rowid"
        ).fetchall()


def _served_keys(store):
    scope = MemoryScope(project="proj-a")
    keys = {r.key for r in store.retrieve(scope)}
    keys |= {r.key for r in store.retrieve(scope, layers={"procedural"})}
    shadow, _ = store.retrieve_shadow(scope, {"procedural"}, 50, query="verify")
    keys |= {r.key for r in shadow}
    if isinstance(store, HybridMemoryStorage):
        ranked = store.retrieve_ranked(scope, "verify", "implementer", 50, 10**6)
        keys |= {r["key"] for r in ranked["head"] + ranked["middle"]}
    return keys


def _changed_candidate_v2(store, key, new_rule="Changed rule before promote"):
    scope = MemoryScope(project="proj-a")
    [rec] = store.retrieve(scope, exact_key=key, include_inactive_procedures=True,
                           layers={"procedural"})
    val = copy.deepcopy(rec.value)
    val["text"] = new_rule
    val["lifecycle"]["rule"]["rule"] = new_rule
    return MemoryRecord("procedural", key, val, scope, rec.version + 1)


# ── Control 1: Reviewer race via real version+1 API (promote + generic CAS) ──


def test_control1_reviewer_append_revision_race_blocks_promote(store, clock, monkeypatch):
    """#1167 c7516500298: v1 -> pause promote -> put v2 via registered writer -> resume."""
    out = create(store)
    v2_record = _changed_candidate_v2(store, out.key, "Updated v2 rule via put")
    real_validate = pm.validate_candidate

    def racing_validate(*a, **kw):
        # Ordinary version+1 write through the SAME registered writer (no raw SQL).
        W(store).put(v2_record)
        return real_validate(*a, **kw)

    monkeypatch.setattr(pm, "validate_candidate", racing_validate)
    result = promote(store, out.candidate_id)

    assert not result.ok
    assert result.receipt == {}
    # No adoption receipt exists on ANY physical row (retired v1 or effective v2).
    for _rowid, _layer, _key, raw, _ver in _all_rows(store):
        val = json.loads(raw)
        life = val.get("lifecycle") or {}
        assert "adoption_receipt" not in life
        assert life.get("status") == pm.CANDIDATE
    # Effective reader shows v2 unchanged; nothing is served as an active procedure.
    scope = MemoryScope(project="proj-a")
    [eff] = store.retrieve(scope, exact_key=out.key, include_inactive_procedures=True,
                           layers={"procedural"})
    assert eff.version == 2
    assert eff.value == v2_record.value
    assert out.key not in _served_keys(store)
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=out.candidate_id) is None
    assert pl.active_procedures(store, project="proj-a") == []


@pytest.mark.parametrize("via", ["storage", "writer"])
@pytest.mark.parametrize("form", ["list", "callable"])
def test_control1_append_revision_race_refused_on_generic_cas(store, via, form):
    """Generic CAS against stale v1 after real version+1 append-revision returns False."""
    out = create(store)
    scope = MemoryScope(project="proj-a")
    [v1] = store.retrieve(scope, exact_key=out.key, include_inactive_procedures=True,
                          layers={"procedural"})
    v2_record = _changed_candidate_v2(store, out.key, "Appended v2")
    W(store).put(v2_record)
    before = _all_rows(store)

    stale_val = copy.deepcopy(v1.value)
    stale_val["text"] = "Stale CAS overwrite"
    stale_write = MemoryRecord("procedural", out.key, stale_val, scope, 2)
    target = store if via == "storage" else W(store)
    writes = [(stale_write, 1)] if form == "list" else (lambda: [(stale_write, 1)])

    assert target.compare_and_set(writes) is False
    assert _all_rows(store) == before
    [eff] = store.retrieve(scope, exact_key=out.key, include_inactive_procedures=True,
                           layers={"procedural"})
    assert eff.version == 2 and eff.value == v2_record.value


def test_typed_error_effective_head_mismatch_raised_by_helper(store):
    """The single storage helper raises EffectiveHeadMismatch(EFFECTIVE_HEAD_MISMATCH)."""
    out = create(store)
    scope = MemoryScope(project="proj-a")
    v2_record = _changed_candidate_v2(store, out.key, "Appended v2")
    W(store).put(v2_record)

    with sqlite3.connect(store.path) as db:
        with pytest.raises(EffectiveHeadMismatch) as exc:
            SQLiteMemoryStorage._resolve_effective_head(db, "procedural", out.key, scope, 1)
        assert exc.value.reason == EFFECTIVE_HEAD_MISMATCH == "EFFECTIVE_HEAD_MISMATCH"
        # Resolving at the real effective head version (2) succeeds and returns the @v2 row.
        rowid, phys_key, val, ver = SQLiteMemoryStorage._resolve_effective_head(
            db, "procedural", out.key, scope, 2)
        assert rowid > 1 and phys_key.startswith(out.key + "@v2-")
        assert ver == 2 and val == v2_record.value


# ── Control 2: CAS on an invalidated row returns False ────────────────


@pytest.mark.parametrize("flag_payload", [
    pytest.param({"invalidated_at": 1_800_000_000.0}, id="json-invalidated_at"),
    pytest.param({"superseded_at": 1_800_000_000.0}, id="json-superseded_at"),
    pytest.param({"superseded": True}, id="json-superseded-bool"),
])
def test_control2_cas_on_json_invalidated_row_returns_false(tmp_path, flag_payload):
    """CAS on a row with $.invalidated_at / $.superseded_at / $.superseded returns False."""
    store = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="proj-a")
    key = "rule:invalidated"
    initial = {"text": "retired", "prov": {"writer": "pl-proj-a"}, **flag_payload}
    W(store).put(MemoryRecord("procedural", key, initial, scope, 1))
    before = _all_rows(store)

    attempt = MemoryRecord("procedural", key, {"text": "revived", "prov": {"writer": "pl-proj-a"}},
                           scope, 2)
    assert W(store).compare_and_set([(attempt, 1)]) is False
    assert store.compare_and_set([(attempt, 1)]) is False
    assert _all_rows(store) == before


def test_control2_cas_on_column_invalidated_row_returns_false(store):
    """CAS on a row retired via put_many_shadow(..., retire_keys=...) returns False."""
    scope = MemoryScope(project="proj-a")
    key = "rule:fp-retired"
    store.put_many_shadow([
        MemoryRecord("failure_pattern", key, {"text": "old failure",
                                              "prov": {"writer": "pl-proj-a"}}, scope),
    ])
    store.put_many_shadow([
        MemoryRecord("failure_pattern", "rule:other", {"text": "keep",
                                                       "prov": {"writer": "pl-proj-a"}}, scope),
    ], retire_keys=(key,))
    before = _all_rows(store)

    attempt = MemoryRecord("failure_pattern", key,
                           {"text": "revived", "prov": {"writer": "pl-proj-a"}}, scope, 2)
    assert W(store).compare_and_set([(attempt, 1)]) is False
    assert store.compare_and_set([(attempt, 1)]) is False
    assert _all_rows(store) == before
    assert store.retrieve(scope, exact_key=key) == []


# ── Control 3: CAS on a naturally superseded identity returns False ───


def test_control3_cas_on_naturally_superseded_identity_returns_false(tmp_path):
    """Natural supersession (different key via supersedes + backfill) makes CAS return False."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="proj-a")
    W(store).put(MemoryRecord("procedural", "rule:old",
                              {"text": "first", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    # Also append a v2 revision before natural supersession to cover chains.
    W(store).put(MemoryRecord("procedural", "rule:old",
                              {"text": "second", "prov": {"writer": "pl-proj-a"}}, scope, 2))
    W(store).put(MemoryRecord("procedural", "rule:new",
                              {"text": "replacement", "supersedes": "rule:old",
                               "prov": {"writer": "pl-proj-a"}}, scope, 1))
    store.backfill()
    before = _all_rows(store)

    for expected in (1, 2):
        attempt = MemoryRecord("procedural", "rule:old",
                               {"text": "revived", "prov": {"writer": "pl-proj-a"}},
                               scope, expected + 1)
        assert W(store).compare_and_set([(attempt, expected)]) is False
        assert store.compare_and_set([(attempt, expected)]) is False

    assert _all_rows(store) == before
    assert [r.key for r in store.retrieve(scope)] == ["rule:new"]


def test_control3_natural_supersession_with_missing_target_returns_false(tmp_path):
    """A naturally superseded row whose target does not exist fails closed (False, no crash)."""
    store = SQLiteMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="proj-a")
    W(store).put(MemoryRecord("procedural", "rule:old",
                              {"text": "first", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE adr001_memory SET superseded_by='rule:gone' WHERE key='rule:old'")
    before = _all_rows(store)

    attempt = MemoryRecord("procedural", "rule:old",
                           {"text": "revived", "prov": {"writer": "pl-proj-a"}}, scope, 2)
    assert W(store).compare_and_set([(attempt, 1)]) is False
    assert _all_rows(store) == before


# ── Control 4: Supersession target retired between read and commit ────


def test_control4_supersession_target_retired_by_racing_promote_is_atomic(store, clock,
                                                                          monkeypatch):
    """If the supersession target is deprecated between read and commit, nothing writes."""
    old = create(store, "evt-old")
    assert promote(store, old.candidate_id).ok
    clock["t"] += 10
    winner = create(store, "evt-winner", supersedes=old.candidate_id)
    loser = create(store, "evt-loser", supersedes=old.candidate_id)

    real_validate = pm.validate_candidate
    raced = {"done": False}

    def racing_validate(*a, **kw):
        res = real_validate(*a, **kw)
        if not raced["done"]:
            raced["done"] = True
            # Real competing promote retires `old` before `loser` commits.
            assert promote(store, winner.candidate_id).ok
        return res

    monkeypatch.setattr(pm, "validate_candidate", racing_validate)
    out = promote(store, loser.candidate_id)

    assert not out.ok
    assert out.receipt == {}
    # `loser` was NOT promoted and has NO receipt anywhere.
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=loser.candidate_id) is None
    assert pl.candidate(store, project="proj-a", candidate_id=loser.candidate_id,
                        reviewer=COORD).status == pm.CANDIDATE
    # `winner` stays active and `old` stays deprecated by `winner`.
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=winner.candidate_id)["active"]
    old_row = pl.candidate(store, project="proj-a", candidate_id=old.candidate_id, reviewer=COORD)
    assert old_row.status == pm.DEPRECATED and old_row.lifecycle["superseded_by"] == winner.candidate_id


def test_control4_multi_row_cas_atomic_when_second_target_retired(store):
    """Multi-row CAS rolls back row 1 completely when row 2 is retired (append-rev or invalid)."""
    scope = MemoryScope(project="proj-a")
    W(store).put(MemoryRecord("procedural", "rule:a",
                              {"text": "a1", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    W(store).put(MemoryRecord("procedural", "rule:b",
                              {"text": "b1", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    # Retire rule:b via real version+1 put before the multi-row CAS executes.
    W(store).put(MemoryRecord("procedural", "rule:b",
                              {"text": "b2", "prov": {"writer": "pl-proj-a"}}, scope, 2))
    before = _all_rows(store)

    writes = [
        (MemoryRecord("procedural", "rule:a",
                      {"text": "a2", "prov": {"writer": "pl-proj-a"}}, scope, 2), 1),
        (MemoryRecord("procedural", "rule:b",
                      {"text": "b-stale", "prov": {"writer": "pl-proj-a"}}, scope, 2), 1),
    ]
    assert W(store).compare_and_set(writes) is False
    # Neither row changed — atomicity preserved!
    assert _all_rows(store) == before
    assert store.retrieve(scope, exact_key="rule:a")[0].value["text"] == "a1"
    assert store.retrieve(scope, exact_key="rule:b")[0].value["text"] == "b2"


def test_control4_multi_row_cas_atomic_when_second_target_naturally_superseded(tmp_path):
    """Multi-row CAS rolls back row 1 when row 2 is naturally superseded."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    scope = MemoryScope(project="proj-a")
    W(store).put(MemoryRecord("procedural", "rule:a",
                              {"text": "a1", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    W(store).put(MemoryRecord("procedural", "rule:b",
                              {"text": "b1", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    W(store).put(MemoryRecord("procedural", "rule:c",
                              {"text": "c1", "supersedes": "rule:b",
                               "prov": {"writer": "pl-proj-a"}}, scope, 1))
    store.backfill()
    before = _all_rows(store)

    writes = [
        (MemoryRecord("procedural", "rule:a",
                      {"text": "a2", "prov": {"writer": "pl-proj-a"}}, scope, 2), 1),
        (MemoryRecord("procedural", "rule:b",
                      {"text": "b2", "prov": {"writer": "pl-proj-a"}}, scope, 2), 1),
    ]
    assert W(store).compare_and_set(writes) is False
    assert _all_rows(store) == before


# ── Control 5: Positive CAS on effective head (including key@v... head) ──


def test_control5_cas_on_revision_head_via_logical_key_succeeds(store):
    """CAS via logical key updates the effective key@v... head in place; effective reader sees it."""
    scope = MemoryScope(project="proj-a")
    W(store).put(MemoryRecord("procedural", "rule:rev",
                              {"text": "v1", "prov": {"writer": "pl-proj-a"}}, scope, 1))
    W(store).put(MemoryRecord("procedural", "rule:rev",
                              {"text": "v2", "prov": {"writer": "pl-proj-a"}}, scope, 2))
    [head] = store.retrieve(scope, exact_key="rule:rev")
    assert head.key == "rule:rev" and head.version == 2 and head.value["text"] == "v2"

    # CAS targeting logical key at effective version 2 succeeds.
    assert W(store).compare_and_set([(
        MemoryRecord("procedural", "rule:rev",
                     {"text": "v3-cas", "prov": {"writer": "pl-proj-a"}}, scope, 3), 2,
    )]) is True

    [after] = store.retrieve(scope, exact_key="rule:rev")
    assert after.key == "rule:rev" and after.version == 3 and after.value["text"] == "v3-cas"
    # Physical v1 row was untouched and still points to the @v2 row.
    with sqlite3.connect(store.path) as db:
        rows = db.execute(
            "SELECT key, value, version, superseded_by FROM adr001_memory "
            "WHERE layer='procedural' ORDER BY rowid"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][0] == "rule:rev" and json.loads(rows[0][1])["text"] == "v1" and rows[0][2] == 1
    assert rows[0][3] == rows[1][0] and rows[1][0].startswith("rule:rev@v2-")
    assert json.loads(rows[1][1])["text"] == "v3-cas" and rows[1][2] == 3 and rows[1][3] is None

    # A second CAS at version 3 -> 4 also works, and a subsequent put(v5) chains cleanly.
    assert W(store).compare_and_set([(
        MemoryRecord("procedural", "rule:rev",
                     {"text": "v4-cas", "prov": {"writer": "pl-proj-a"}}, scope, 4), 3,
    )]) is True
    W(store).put(MemoryRecord("procedural", "rule:rev",
                              {"text": "v5-put", "prov": {"writer": "pl-proj-a"}}, scope, 5))
    [latest] = store.retrieve(scope, exact_key="rule:rev")
    assert latest.version == 5 and latest.value["text"] == "v5-put"
    # Naming the retired physical revision key @v2 is refused even if caller guesses version.
    retired_phys_key = rows[1][0]
    assert store.compare_and_set([(
        MemoryRecord("procedural", retired_phys_key,
                     {"text": "bad", "prov": {"writer": "pl-proj-a"}}, scope, 6), 5,
    )]) is False


def test_control5_hold_and_reject_succeed_on_revision_head_candidate(store):
    """_commit (hold/reject) binds the effective key@v... head when a candidate was revised."""
    out = create(store)
    W(store).put(_changed_candidate_v2(store, out.key, "Revised candidate before hold"))

    held = pl.hold_candidate(
        W(store), project="proj-a", candidate_id=out.candidate_id, approver=COORD,
        missing_evidence=["need CI log"], recheck_at=T_CREATE + 3600, now=T_CREATE,
    )
    assert held.ok and held.version == 3
    row = pl.candidate(store, project="proj-a", candidate_id=out.candidate_id, reviewer=COORD)
    assert row.version == 3 and row.held

    rejected = pl.reject_candidate(
        W(store), project="proj-a", candidate_id=out.candidate_id, approver=COORD,
        reason="not needed", now=T_CREATE + 10,
    )
    assert rejected.ok and rejected.version == 4 and rejected.to_status == pm.REJECTED
    row = pl.candidate(store, project="proj-a", candidate_id=out.candidate_id, reviewer=COORD)
    assert row.version == 4 and row.status == pm.REJECTED


# ── Control 6: Positive Alfred blackboard due-marker path ─────────────


@pytest.mark.parametrize("with_revision", [False, True], ids=["v1-base", "v2-revision-head"])
def test_control6_blackboard_due_marker_path_succeeds_and_retries_on_race(store, with_revision):
    """Mirrors alfred/tools/blackboard.py:_mark_procedural_due_history L825-851."""
    out = create(store)
    if with_revision:
        W(store).put(_changed_candidate_v2(store, out.key, "Revised before digest"))

    def mark_due(fid, now_epoch, *, inject_race=False):
        for attempt in range(3):
            records = store.retrieve(MemoryScope(project="proj-a"), exact_key=out.key,
                                     include_inactive_procedures=True)
            record = next((item for item in records
                           if item.scope.project == "proj-a" and item.scope.fleet == ""), None)
            assert record is not None
            if inject_race and attempt == 0:
                # Concurrent append-revision arrives before due-marker CAS.
                W(store).put(_changed_candidate_v2(store, out.key, "Raced during digest"))
            val = copy.deepcopy(record.value)
            val["lifecycle"]["history"].append({
                "at": now_epoch, "action": "due_notice", "from": "candidate_lesson",
                "to": "candidate_lesson", "by": "blackboard-digest", "reason": "",
                "item_id": fid,
            })
            updated = MemoryRecord(record.layer, record.key, val, record.scope,
                                   record.version + 1)
            if store.compare_and_set([(updated, record.version)]):
                return attempt + 1
        raise RuntimeError("concurrent due marker update; retry next digest")

    # First attempt races with append-revision -> CAS returns False -> retry succeeds on attempt 2!
    attempts = mark_due("fid-1", T_CREATE + 100.0, inject_race=True)
    assert attempts == 2
    row = pl.candidate(store, project="proj-a", candidate_id=out.candidate_id, reviewer=COORD)
    assert any(e.get("action") == "due_notice" and e.get("item_id") == "fid-1"
               for e in row.lifecycle["history"])
    assert row.lifecycle["rule"]["rule"] == "Raced during digest"


# ── Control 7: Promote receipt round-trip through the effective reader ─


@pytest.mark.parametrize("with_revision", [False, True], ids=["v1-base", "v2-revision-head"])
def test_control7_promote_receipt_round_trips_through_effective_reader(store, clock,
                                                                       with_revision):
    """Promote (on v1 or key@v2 revision head) writes receipt readable through effective reader."""
    out = create(store)
    expected_rule = "Verify evt-1 first"
    if with_revision:
        expected_rule = "Revised effective v2 rule"
        W(store).put(_changed_candidate_v2(store, out.key, expected_rule))

    promoted = promote(store, out.candidate_id)
    assert promoted.ok
    assert promoted.version == (3 if with_revision else 2)
    assert promoted.receipt["adopted_at"] == clock["t"]
    assert promoted.receipt["version"] == promoted.version

    reopened = type(store)(store.path)
    scope = MemoryScope(project="proj-a")
    [rec] = reopened.retrieve(scope, exact_key=out.key, layers={"procedural"})
    assert rec.key == out.key and rec.version == promoted.version
    assert rec.value["lifecycle"]["adoption_receipt"] == promoted.receipt

    view = pl.adoption_receipt(reopened, project="proj-a", candidate_id=out.candidate_id)
    assert view is not None and view["active"] is True
    assert view["receipt"] == promoted.receipt
    assert view["procedure_sha256"] == mr.procedure_sha256(rec.value["lifecycle"]["procedure"])

    [proc] = pl.active_procedures(reopened, project="proj-a")
    assert proc.rule == expected_rule
    assert out.key in _served_keys(reopened)

    if with_revision:
        # The retired v1 row still has NO receipt and remains superseded.
        with sqlite3.connect(store.path) as db:
            v1_val, v1_sup = db.execute(
                "SELECT value, superseded_by FROM adr001_memory WHERE key=?",
                (out.key,),
            ).fetchone()
        assert v1_sup is not None and v1_sup.startswith(out.key + "@v2-")
        assert "adoption_receipt" not in json.loads(v1_val)["lifecycle"]


def test_control4_promote_supersession_target_naturally_superseded_mid_flight(tmp_path, clock,
                                                                            monkeypatch):
    """Target retired via natural supersession (physical value/version unchanged) aborts promote."""
    store = HybridMemoryStorage(str(tmp_path / "memory.db"))
    old = create(store, "evt-old")
    assert promote(store, old.candidate_id).ok
    clock["t"] += 10
    new = create(store, "evt-new", supersedes=old.candidate_id)

    real_validate = pm.validate_candidate

    def retire_target_naturally(*a, **kw):
        # Retire `old` by natural supersession (different key + backfill): old's
        # physical value and version stay identical, only superseded_by changes.
        W(store).put(MemoryRecord(
            "procedural", "rule:natural-replacement",
            {"text": "replaces old", "supersedes": old.key,
             "prov": {"writer": "pl-proj-a"}},
            MemoryScope(project="proj-a"), 1,
        ))
        store.backfill()
        return real_validate(*a, **kw)

    monkeypatch.setattr(pm, "validate_candidate", retire_target_naturally)
    out = promote(store, new.candidate_id)

    assert not out.ok and out.receipt == {}
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=new.candidate_id) is None
    assert pl.candidate(store, project="proj-a", candidate_id=new.candidate_id,
                        reviewer=COORD).status == pm.CANDIDATE


def test_six_column_legacy_schema_supports_effective_cas_and_json_invalidation(tmp_path):
    """A 6-column DB (put_if_absent only, no revision columns) enforces JSON retirement too."""
    store = SQLiteMemoryStorage(str(tmp_path / "legacy6.db"))
    scope = MemoryScope(project="proj-a")
    assert W(store).put_if_absent(MemoryRecord(
        "procedural", "rule:active", {"text": "v1", "prov": {"writer": "pl-proj-a"}}, scope, 1,
    )) == "INSERTED"
    assert W(store).put_if_absent(MemoryRecord(
        "procedural", "rule:retired",
        {"text": "v1", "invalidated_at": 1.0, "prov": {"writer": "pl-proj-a"}}, scope, 1,
    )) == "INSERTED"
    with sqlite3.connect(store.path) as db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(adr001_memory)")}
    assert "superseded_by" not in cols and "invalidated_at" not in cols

    assert W(store).compare_and_set([(MemoryRecord(
        "procedural", "rule:active", {"text": "v2", "prov": {"writer": "pl-proj-a"}}, scope, 2,
    ), 1)]) is True
    assert W(store).compare_and_set([(MemoryRecord(
        "procedural", "rule:retired", {"text": "revived", "prov": {"writer": "pl-proj-a"}},
        scope, 2,
    ), 1)]) is False
    assert store.retrieve(scope, exact_key="rule:active")[0].value["text"] == "v2"


def test_scope_refreshed_revision_refuses_old_scope_and_accepts_new_scope(store):
    """After put_many_shadow refreshes scope S1 -> S2, CAS on S1 fails and CAS on S2 succeeds."""
    s1 = MemoryScope(project="proj-a", task_id="t-1")
    s2 = MemoryScope(project="proj-a", task_id="t-1", issue="1170")
    store.put_many_shadow([MemoryRecord("decision", "rule:scoped", {"text": "v1"}, s1)])
    store.put_many_shadow([MemoryRecord("decision", "rule:scoped", {"text": "v2"}, s2)])

    # Stale old scope S1 is refused.
    assert store.compare_and_set([(MemoryRecord("decision", "rule:scoped", {"text": "bad"},
                                                s1, 2), 1)]) is False
    # Current effective head in scope S2 succeeds via logical key.
    assert store.compare_and_set([(MemoryRecord("decision", "rule:scoped", {"text": "v3"},
                                                s2, 3), 2)]) is True
    [eff] = store.retrieve(s2, exact_key="rule:scoped")
    assert eff.version == 3 and eff.value["text"] == "v3"

