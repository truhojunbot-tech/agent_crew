"""#716 adoption receipt: write-once store-clock promoted/withdrawn stamps (athena#878 B06).

Real temp-DB ``SQLiteMemoryStorage``/``HybridMemoryStorage``; nothing patched
but the writer registry env.
"""
import json
import sqlite3
import threading
import time

import pytest

from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_runtime import (
    HybridMemoryStorage, MemoryRecord, MemoryScope, SQLiteMemoryStorage,
)

COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
COORD2 = pl.Approver("coord-a2", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
OTHER = pl.Approver("coord-b", pl.ROLE_PROJECT_COORDINATOR, "proj-b", authenticated=True)
UNAUTH = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=False)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]
YEAR = 365 * 24 * 3600.0


@pytest.fixture(autouse=True)
def writers(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    path.write_text(json.dumps({
        f"pl-{project}": {"project": project, "key_prefixes": [pl.KEY_PREFIX],
                          "layers": [pl.LAYER]}
        for project in ("proj-a", "proj-b")}))
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))
    return path


@pytest.fixture(params=["sqlite", "hybrid"])
def store(tmp_path, request):
    path = str(tmp_path / "memory.db")
    return SQLiteMemoryStorage(path) if request.param == "sqlite" else HybridMemoryStorage(path)


def W(store):
    return store.writer("pl-proj-a")


def create(store, event, *, now=None, **kw):
    return pl.create_at_decision(
        W(store), project="proj-a", source_event_id=event, decision_ref=f"decision:{event}",
        source_ref=f"task:{event}", title="Check the precondition",
        rule="Verify the precondition before retrying",
        trigger={"outcome_signature": "failed: x"}, evidence=TWO,
        scope={"repos": ["r"]}, required_action="verify the precondition",
        now=now, **kw)


def promote(store, cand, approver=COORD, now=None):
    return pl.promote_candidate(W(store), project="proj-a", candidate_id=cand,
                                approver=approver, now=now)


def receipt(store, cand, reviewer=COORD):
    return pl.adoption_receipt(store, project="proj-a", candidate_id=cand, reviewer=reviewer)


def row(store, cand):
    return pl.candidate(store, project="proj-a", candidate_id=cand, reviewer=COORD)


def stored_created(store, key):
    with sqlite3.connect(store.path) as db:
        return db.execute("SELECT created FROM adr001_memory WHERE key=?", (key,)).fetchone()[0]


@pytest.mark.parametrize("skew", [-10 * YEAR, +10 * YEAR])
def test_forged_caller_now_is_ignored_for_the_stamp(store, skew):
    c = create(store, "evt-1")
    forged = time.time() + skew
    before = time.time()
    out = promote(store, c.candidate_id, now=forged)
    after = time.time()
    assert out.ok and out.at == forged                    # the caller's clock, informational
    r = receipt(store, c.candidate_id)
    assert before <= r["at"] <= after                      # the store clock, not the caller's
    assert abs(r["at"] - forged) > YEAR
    stamped = row(store, c.candidate_id)
    assert stamped.lifecycle["disposition"]["at"] == forged
    # The stamp is the very clock the CAS wrote to created in the same transaction.
    assert r["at"] == stamped.written_at == stored_created(store, c.key)


def test_valid_adoption_positive_control(store):
    c = create(store, "evt-1")
    out = promote(store, c.candidate_id)
    r = receipt(store, c.candidate_id)
    assert r == {"candidate_id": c.candidate_id, "key": c.key, "version": out.version,
                 "transition": "promote", "to_status": pm.ACTIVE, "at": r["at"],
                 "approver": "coord-a", "approver_role": pl.ROLE_PROJECT_COORDINATOR,
                 "receipt": f"{c.key}@v{out.version}", "withdrawn": None}
    assert out.version == 2 and r["at"] > 0
    assert row(store, c.candidate_id).written_at == r["at"]
    assert receipt(type(store)(store.path), c.candidate_id) == r   # survives a reopen


def test_withdrawal_on_supersede_keeps_the_promoted_stamp(store):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    first = receipt(store, a.candidate_id)
    b = create(store, "evt-b", supersedes=a.candidate_id)
    before = time.time()
    out = promote(store, b.candidate_id, approver=COORD2, now=time.time() - 5 * YEAR)
    after = time.time()
    assert out.ok and out.superseded == a.candidate_id
    r = receipt(store, a.candidate_id)
    assert {k: v for k, v in r.items() if k != "withdrawn"} == {
        k: v for k, v in first.items() if k != "withdrawn"}   # promoted stamp unchanged
    w = r["withdrawn"]
    assert w["action"] == pl.ACTION_SUPERSEDED and w["version"] == first["version"] + 1
    assert before <= w["at"] <= after
    # One transaction, one clock: both rows carry it.
    rb = receipt(store, b.candidate_id)
    assert rb["at"] == w["at"] == row(store, a.candidate_id).written_at \
        == row(store, b.candidate_id).written_at
    assert rb["approver"] == "coord-a2" and r["approver"] == "coord-a"


def test_supersede_half_commit_is_impossible(store):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    b = create(store, "evt-b", supersedes=a.candidate_id)
    ra, rb = row(store, a.candidate_id), row(store, b.candidate_id)
    created_a = stored_created(store, a.key)
    # Second row's expected version is stale: neither row may change.
    life_a = {**ra.lifecycle, "status": pm.DEPRECATED}
    life_b = {**rb.lifecycle, "status": pm.ACTIVE}
    w = W(store)
    ok = w.compare_and_set([
        (MemoryRecord(pl.LAYER, rb.key, {**rb.value, "lifecycle": life_b,
                                         "prov": {"writer": w.writer_id}},
                      MemoryScope(project="proj-a"), rb.version + 1), rb.version),
        (MemoryRecord(pl.LAYER, ra.key, {**ra.value, "lifecycle": life_a,
                                         "prov": {"writer": w.writer_id}},
                      MemoryScope(project="proj-a"), ra.version + 1), ra.version - 1)])
    assert ok is False
    assert row(store, b.candidate_id).status == pm.CANDIDATE
    assert "promoted" not in row(store, b.candidate_id).lifecycle
    assert row(store, a.candidate_id).lifecycle.get("withdrawn") is None
    assert stored_created(store, a.key) == created_a      # untouched row keeps created


def _rewrite(store, r, lifecycle, version=None, expected=None):
    w = W(store)
    rec = MemoryRecord(pl.LAYER, r.key, {**r.value, "lifecycle": lifecycle,
                                         "prov": {"writer": w.writer_id}},
                       MemoryScope(project="proj-a"), version or r.version + 1)
    return w.compare_and_set([(rec, r.version if expected is None else expected)])


@pytest.mark.parametrize("change", ["forge_at", "forge_version", "drop", "forge_withdrawn"])
def test_write_once_a_later_cas_cannot_change_stamps(store, change):
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    r = row(store, c.candidate_id)
    original = receipt(store, c.candidate_id)
    life = json.loads(json.dumps(r.lifecycle))
    if change == "forge_at":
        life["promoted"]["at"] = 1.0
    elif change == "forge_version":
        life["promoted"]["version"] = 99
    elif change == "drop":
        del life["promoted"]
    else:
        life["withdrawn"] = {"at": 1.0, "version": 3, "action": "superseded"}
    with pytest.raises(ValueError, match="write-once"):
        _rewrite(store, r, life)
    assert receipt(store, c.candidate_id) == original
    assert row(store, c.candidate_id).version == r.version


def test_write_once_hold_and_reject_paths_cannot_touch_stamps(store):
    # hold and reject refuse an active row, so they never rewrite its stamps.
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    original = receipt(store, c.candidate_id)
    held = pl.hold_candidate(W(store), project="proj-a", candidate_id=c.candidate_id,
                             approver=COORD, missing_evidence=["x"],
                             recheck_at=time.time() + 60)
    rejected = pl.reject_candidate(W(store), project="proj-a", candidate_id=c.candidate_id,
                                   approver=COORD, reason="no")
    assert not held.ok and not rejected.ok
    assert receipt(store, c.candidate_id) == original
    # A legitimate CAS that keeps the stamps (e.g. an informational edit) leaves them as-is.
    r = row(store, c.candidate_id)
    assert _rewrite(store, r, {**r.lifecycle, "due_at": 1.0}) is True
    assert receipt(store, c.candidate_id) == original


def test_write_once_put_paths_cannot_add_or_change_stamps(store):
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    r = row(store, c.candidate_id)
    original = receipt(store, c.candidate_id)
    w = W(store)
    forged = {**r.value, "prov": {"writer": w.writer_id},
              "lifecycle": {**r.lifecycle, "promoted": {**r.lifecycle["promoted"], "at": 1.0}}}
    with pytest.raises(ValueError, match="write-once"):
        w.put(MemoryRecord(pl.LAYER, r.key, forged, MemoryScope(project="proj-a"),
                           r.version + 1))
    assert receipt(store, c.candidate_id) == original
    # A brand-new row may not arrive pre-stamped through put or put_many.
    fresh = {**forged, "lifecycle": {**forged["lifecycle"], "candidate_id": "cand-forged"}}
    with pytest.raises(ValueError, match="write-once"):
        w.put(MemoryRecord(pl.LAYER, "procedure:cand-forged", fresh,
                           MemoryScope(project="proj-a"), 1))
    with pytest.raises(ValueError, match="write-once"):
        w.put_many([MemoryRecord(pl.LAYER, "procedure:cand-forged", fresh,
                                 MemoryScope(project="proj-a"), 1)])
    assert pl.candidate(store, project="proj-a", candidate_id="cand-forged",
                        reviewer=COORD) is None


def test_caller_cannot_pre_stamp_a_promote(store):
    c = create(store, "evt-1")
    r = row(store, c.candidate_id)
    life = {**r.lifecycle, "status": pm.ACTIVE,
            "promoted": {"at": 1.0, "version": 2, "by": "x", "role": "owner"}}
    with pytest.raises(ValueError, match="write-once"):
        _rewrite(store, r, life)
    assert receipt(store, c.candidate_id)["refusal"] == pl.RECEIPT_NOT_PROMOTED


def test_concurrent_promote_leaves_exactly_one_stamp(store):
    c = create(store, "evt-1")
    n = 6
    barrier = threading.Barrier(n)
    outcomes = []

    def go(i):
        barrier.wait()
        approver = pl.Approver(f"coord-{i}", pl.ROLE_PROJECT_COORDINATOR, "proj-a",
                               authenticated=True)
        outcomes.append(promote(store, c.candidate_id, approver=approver))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    winners = [o for o in outcomes if o.ok]
    assert len(outcomes) == n and len(winners) == 1
    r = receipt(store, c.candidate_id)
    assert r["approver"] == winners[0].by and r["version"] == winners[0].version == 2
    final = row(store, c.candidate_id)
    assert final.version == 2
    assert sum(1 for h in final.lifecycle["history"]
               if h["action"] == pl.ACTION_PROMOTE and h["to"] == pm.ACTIVE) == 1


def test_concurrent_raw_cas_race_one_stamp(store):
    # Two CAS writers built from the same read: exactly one commits a stamp.
    c = create(store, "evt-1")
    r = row(store, c.candidate_id)
    life = {**r.lifecycle, "status": pm.ACTIVE,
            "disposition": {"action": "promote", "by": "x", "role": "r", "at": 0, "reason": ""}}
    results = [_rewrite(store, r, life), _rewrite(store, r, life)]
    assert sorted(results) == [False, True]
    stamped = row(store, c.candidate_id)
    assert stamped.lifecycle["promoted"]["version"] == r.version + 1


def test_reviewer_without_access_reads_no_receipt(store):
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    for reviewer in (OTHER, UNAUTH, None,
                     pl.Approver("x", "intern", "proj-a", authenticated=True)):
        assert receipt(store, c.candidate_id, reviewer=reviewer) is None
    assert receipt(store, "cand-missing") is None


def test_never_promoted_is_a_typed_refusal(store):
    c = create(store, "evt-1")
    r = receipt(store, c.candidate_id)
    assert r == {"candidate_id": c.candidate_id, "key": c.key, "status": pm.CANDIDATE,
                 "refusal": pl.RECEIPT_NOT_PROMOTED}
    assert "at" not in r
    pl.reject_candidate(W(store), project="proj-a", candidate_id=c.candidate_id,
                        approver=COORD, reason="no")
    assert receipt(store, c.candidate_id)["refusal"] == pl.RECEIPT_NOT_PROMOTED


def test_legacy_promote_without_stamp_is_refused_not_guessed(store):
    # A row promoted before stamps existed: active, with disposition/history
    # times, but no store-clock stamp. Simulated by stripping it in raw SQL.
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    with sqlite3.connect(store.path) as db:
        value = json.loads(db.execute("SELECT value FROM adr001_memory WHERE key=?",
                                      (c.key,)).fetchone()[0])
        del value["lifecycle"]["promoted"]
        db.execute("UPDATE adr001_memory SET value=? WHERE key=?", (json.dumps(value), c.key))
    r = receipt(store, c.candidate_id)
    assert r["refusal"] == pl.RECEIPT_NO_STORE_CLOCK_STAMP and "at" not in r
    assert row(store, c.candidate_id).lifecycle["disposition"]["at"] > 0   # present, unused


def test_receipt_never_reads_disposition_or_history_times(store):
    c = create(store, "evt-1")
    assert promote(store, c.candidate_id).ok
    stamp = receipt(store, c.candidate_id)["at"]
    r = row(store, c.candidate_id)
    life = json.loads(json.dumps(r.lifecycle))
    life["disposition"]["at"] = 123.0
    for h in life["history"]:
        h["at"] = 456.0
    assert _rewrite(store, r, life) is True
    assert receipt(store, c.candidate_id)["at"] == stamp
