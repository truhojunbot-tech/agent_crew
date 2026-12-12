"""#716 B06 — withdrawal stamp and reviewer read on top of the A01 adoption receipt.

A01 (#1190) owns the one receipt producer: `promote_candidate` through
`_lifecycle_compare_and_set`, with the lifecycle clock sampled under the write
lock. B06 adds only what the consumer needs on top of it:

- a write-once ``lifecycle.withdrawal`` stamp written by the same supersession
  transaction (same clock sample, the deprecated row's version), checked by
  `_lifecycle_write_rule`; generic writes never add or change one;
- `adoption_receipt(..., reviewer=...)`, the authorized read with typed refusals.

Review of PR #1192 at c24f6e04: a raw ``compare_and_set`` with an arbitrary
role minted an "authoritative" stamp. These tests pin the opposite.
"""
import json
import sqlite3
import threading
import time

import pytest

from agent_crew import memory_runtime as mr
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_runtime import (
    HybridMemoryStorage, MemoryRecord, MemoryScope, SQLiteMemoryStorage,
)

T_CREATE = 1_800_000_000.0
TEN_YEARS = 10 * 365 * 86400.0
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
OTHER = pl.Approver("coord-b", pl.ROLE_PROJECT_COORDINATOR, "proj-b", authenticated=True)
UNAUTH = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=False)
INTERN = pl.Approver("x", "intern", "proj-a", authenticated=True)
TWO = [{"kind": "task", "ref": "t-1"}, {"kind": "pr", "ref": "pr-2"}]


@pytest.fixture(autouse=True)
def writers(tmp_path, monkeypatch):
    path = tmp_path / "writers.json"
    path.write_text(json.dumps({"pl-proj-a": {"project": "proj-a",
                                              "key_prefixes": [pl.KEY_PREFIX],
                                              "layers": [pl.LAYER]}}))
    monkeypatch.setenv("AGENT_CREW_MEMORY_WRITERS", str(path))


@pytest.fixture(params=["sqlite", "hybrid"])
def store(tmp_path, request):
    path = str(tmp_path / "memory.db")
    return SQLiteMemoryStorage(path) if request.param == "sqlite" else HybridMemoryStorage(path)


@pytest.fixture
def clock(monkeypatch):
    """The lifecycle clock, sampled under the write lock (A01's `_clock` seam)."""
    state = {"t": float(int(time.time())) - 1000.0}
    monkeypatch.setattr(pl, "_clock", lambda: state["t"])
    return state


def W(store):
    return store.writer("pl-proj-a")


def create(store, event="evt-1", **kw):
    return pl.create_at_decision(
        W(store), project="proj-a", source_event_id=event, decision_ref=f"decision:{event}",
        source_ref=f"task:{event}", title=f"Check {event}", rule=f"Verify {event} first",
        trigger={"outcome_signature": f"failed: {event}"}, evidence=TWO,
        scope={"repos": [event]}, required_action="verify", now=T_CREATE, **kw)


def promote(store, cand, **kw):
    return pl.promote_candidate(W(store), project="proj-a", candidate_id=cand, approver=COORD,
                                **kw)


def read(store, cand, reviewer=COORD):
    # A fresh handle: what a separate consumer process would see.
    return pl._reviewed_adoption_receipt(type(store)(store.path), project="proj-a",
                                        candidate_id=cand, reviewer=reviewer)


def raw_row(store, key):
    with sqlite3.connect(store.path) as db:
        value, version = db.execute("SELECT value, version FROM adr001_memory WHERE key=?",
                                    (key,)).fetchone()
    return json.loads(value), version


def raw_write(store, key, value):
    """Write straight into the table, as pre-B06 code or a direct DB opener would."""
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE adr001_memory SET value=? WHERE key=?", (json.dumps(value), key))


def _record(key, value, version):
    return MemoryRecord("procedural", key, value, MemoryScope(project="proj-a"), version)


def _cas(target, key, value, version):
    return target.compare_and_set([(_record(key, value, version + 1), version)])


@pytest.fixture
def superseded(store, clock):
    """A promoted, then superseded by B; B promoted at a later lifecycle clock."""
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    t_adopt = clock["t"]
    a_receipt_bytes = json.dumps(raw_row(store, a.key)[0]["lifecycle"]["adoption_receipt"],
                                 sort_keys=True)
    clock["t"] += 500
    b = create(store, "evt-b", supersedes=a.candidate_id)
    out = promote(store, b.candidate_id, now=1_700_000_000.0)
    assert out.ok and out.superseded == a.candidate_id
    return {"a": a, "b": b, "t_adopt": t_adopt, "t_withdraw": clock["t"],
            "a_receipt_bytes": a_receipt_bytes}


# 1. forged/backdated caller now -> both stamps are the lifecycle clock


@pytest.mark.parametrize("shift", [-TEN_YEARS, TEN_YEARS], ids=["past", "future"])
def test_forged_caller_now_is_ignored_for_receipt_and_withdrawal(store, clock, shift):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id, now=time.time() + shift).ok
    t_adopt = clock["t"]
    clock["t"] += 250
    b = create(store, "evt-b", supersedes=a.candidate_id)
    assert promote(store, b.candidate_id, now=time.time() + shift).ok
    view = read(store, a.candidate_id)
    assert view["receipt"]["adopted_at"] == t_adopt
    assert view["withdrawal"]["at"] == clock["t"]
    assert read(store, b.candidate_id)["receipt"]["adopted_at"] == clock["t"]


# 2. valid adoption positive control


def test_valid_adoption_positive_control(store, clock):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    view = read(store, a.candidate_id)
    assert view["contract"] == pl.RECEIPT_READ_CONTRACT and view["refusal"] == ""
    assert view["candidate_id"] == a.candidate_id
    r = view["receipt"]
    assert r["adopted_at"] == clock["t"] and r["version"] == 2
    assert r["approver"] == "coord-a" and r["approver_role"] == pl.ROLE_PROJECT_COORDINATOR
    assert view["procedure_sha256"] == r["procedure_sha256"]
    assert view["row_status"] == pm.ACTIVE and view["active"] is True
    assert view["withdrawal"] is None and view["withdrawal_refusal"] == ""
    # Same receipt as A01's adoption_receipt: one producer, one read contract.
    assert r == pl.adoption_receipt(store, project="proj-a", candidate_id=a.candidate_id)[
        "receipt"]


# 3. withdrawal positive control


def test_withdrawal_positive_control(store, superseded):
    a, b = superseded["a"], superseded["b"]
    view = read(store, a.candidate_id)
    assert view["refusal"] == "" and view["row_status"] == pm.DEPRECATED
    assert view["active"] is False and view["withdrawal_refusal"] == ""
    assert view["withdrawal"] == {
        "contract": mr.WITHDRAWAL_CONTRACT, "action": pl.ACTION_SUPERSEDED,
        "at": superseded["t_withdraw"], "version": 3, "by": "coord-a",
        "role": pl.ROLE_PROJECT_COORDINATOR, "superseded_by": b.candidate_id}
    # The adoption receipt is untouched by the withdrawal (write-once).
    value, version = raw_row(store, a.key)
    assert version == 3
    assert json.dumps(value["lifecycle"]["adoption_receipt"], sort_keys=True) \
        == superseded["a_receipt_bytes"]
    assert view["receipt"]["adopted_at"] == superseded["t_adopt"]
    # The superseding adoption shares the withdrawal's clock sample.
    b_view = read(store, b.candidate_id)
    assert b_view["receipt"]["adopted_at"] == view["withdrawal"]["at"]
    assert b_view["withdrawal"] is None and b_view["active"] is True
    # Same view by procedure key.
    assert read(store, a.key) == view


# 4. write-once


@pytest.mark.parametrize("via", ["storage", "writer"])
@pytest.mark.parametrize("mutate", [
    pytest.param(lambda w: w.__setitem__("at", w["at"] - 3600), id="backdate"),
    pytest.param(lambda w: w.__setitem__("version", 99), id="version"),
    pytest.param(lambda w: w.__setitem__("superseded_by", "cand-x"), id="superseded_by"),
    pytest.param(lambda w: w.clear(), id="emptied"),
])
def test_generic_cas_cannot_change_a_withdrawal(store, superseded, via, mutate):
    key = superseded["a"].key
    before = raw_row(store, key)
    value, version = raw_row(store, key)
    mutate(value["lifecycle"]["withdrawal"])
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        _cas(store if via == "storage" else W(store), key, value, version)
    assert exc.value.reason in (mr.RECEIPT_IMMUTABLE, mr.RECEIPT_LIFECYCLE_ONLY)
    assert raw_row(store, key) == before


def test_generic_cas_cannot_drop_a_withdrawal(store, superseded):
    key = superseded["a"].key
    before = raw_row(store, key)
    value, version = raw_row(store, key)
    del value["lifecycle"]["withdrawal"]
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        _cas(store, key, value, version)
    assert exc.value.reason == mr.RECEIPT_IMMUTABLE
    assert raw_row(store, key) == before


def test_hold_and_reject_cannot_touch_a_withdrawn_row(store, superseded):
    a = superseded["a"]
    before = raw_row(store, a.key)
    held = pl.hold_candidate(W(store), project="proj-a", candidate_id=a.candidate_id,
                             approver=COORD, missing_evidence=["x"],
                             recheck_at=time.time() + 60)
    rejected = pl.reject_candidate(W(store), project="proj-a", candidate_id=a.candidate_id,
                                   approver=COORD, reason="no")
    assert not held.ok and not rejected.ok
    assert raw_row(store, a.key) == before


def test_repromote_of_the_superseding_row_writes_no_second_withdrawal(store, superseded):
    a = superseded["a"]
    before = raw_row(store, a.key)
    assert not promote(store, superseded["b"].candidate_id).ok
    assert raw_row(store, a.key) == before


# 5. only a qualified lifecycle deprecation writes a withdrawal


def _deprecate_build(store, cand, *, withdrawal):
    """A lifecycle-entry build deprecating ``cand`` like a supersession would."""
    def build(read_prior):
        row = pl._load(store, "proj-a", "", cand)
        assert row is not None
        prior = read_prior(_record(row.key, {}, row.version), row.version)
        assert prior is not None
        life = json.loads(json.dumps(prior["lifecycle"]))
        t = life["adoption_receipt"]["adopted_at"] + 1
        deprecated = pm.deprecate(pl._procedure_from(life["procedure"]), by="coord-a",
                                  reason="superseded by cand-z", now=t)
        life.update({"status": pm.DEPRECATED, "superseded_by": "cand-z",
                     "procedure": deprecated.to_dict(),
                     "disposition": {"action": pl.ACTION_SUPERSEDED, "by": "coord-a",
                                     "role": pl.ROLE_PROJECT_COORDINATOR, "at": t,
                                     "reason": "superseded by cand-z"}})
        life["history"] = life["history"] + [
            {"at": t, "action": pl.ACTION_SUPERSEDED, "from": pm.ACTIVE, "to": pm.DEPRECATED,
             "by": "coord-a", "reason": "superseded by cand-z"}]
        stamp = withdrawal(t, row.version + 1)
        if stamp is not None:
            life["withdrawal"] = stamp
        return [(_record(row.key, {**prior, "lifecycle": life}, row.version + 1),
                 row.version)]
    return build


def _good(t, version):
    return {"contract": mr.WITHDRAWAL_CONTRACT, "action": pl.ACTION_SUPERSEDED, "at": t,
            "version": version, "by": "coord-a", "role": pl.ROLE_PROJECT_COORDINATOR,
            "superseded_by": "cand-z"}


@pytest.mark.parametrize("withdrawal,reason", [
    pytest.param(lambda t, v: None, mr.WITHDRAWAL_MISSING, id="missing"),
    pytest.param(lambda t, v: {**_good(t, v), "version": v + 1}, mr.WITHDRAWAL_INVALID,
                 id="wrong-version"),
    pytest.param(lambda t, v: {**_good(t, v), "at": t - 1}, mr.WITHDRAWAL_INVALID,
                 id="disagrees-with-disposition"),
    pytest.param(lambda t, v: {**_good(t, v), "role": "r"}, mr.WITHDRAWAL_INVALID,
                 id="role-r"),
    pytest.param(lambda t, v: {**_good(t, v), "extra": 1}, mr.WITHDRAWAL_INVALID,
                 id="extra-field"),
])
def test_lifecycle_entry_refuses_an_unqualified_withdrawal(store, clock, withdrawal, reason):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    before = raw_row(store, a.key)
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        mr._lifecycle_compare_and_set(W(store), _deprecate_build(store, a.candidate_id,
                                                                 withdrawal=withdrawal))
    assert exc.value.reason == reason
    assert raw_row(store, a.key) == before


def test_lifecycle_entry_accepts_the_qualified_withdrawal(store, clock):
    # Positive control for the build above: the same transition, stamped right.
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    assert mr._lifecycle_compare_and_set(W(store), _deprecate_build(store, a.candidate_id,
                                                                    withdrawal=_good))
    assert read(store, a.candidate_id)["withdrawal"]["superseded_by"] == "cand-z"


def test_adoption_cannot_carry_a_withdrawal(store, clock):
    a = create(store, "evt-a")
    value, version = raw_row(store, a.key)
    value["lifecycle"]["withdrawal"] = _good(clock["t"], version + 1)
    raw_write(store, a.key, value)  # pre-seeded by a direct DB opener
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        promote(store, a.candidate_id)
    assert exc.value.reason == mr.WITHDRAWAL_INVALID
    assert raw_row(store, a.key)[0]["lifecycle"]["status"] == pm.CANDIDATE


# 6. unauthorized raw CAS: the review's reproduction no longer mints anything


@pytest.mark.parametrize("via", ["storage", "writer"])
def test_raw_cas_into_active_with_role_r_mints_no_receipt(store, clock, via):
    a = create(store, "evt-a")
    value, version = raw_row(store, a.key)
    value["lifecycle"].update({
        "status": pm.ACTIVE,
        "disposition": {"action": "promote", "by": "x", "role": "r", "at": 0, "reason": ""}})
    assert _cas(store if via == "storage" else W(store), a.key, value, version)
    stored = raw_row(store, a.key)[0]["lifecycle"]
    assert "adoption_receipt" not in stored and "withdrawal" not in stored
    view = read(store, a.candidate_id)
    assert view == {"contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": a.candidate_id,
                    "refusal": mr.RECEIPT_MISSING}


@pytest.mark.parametrize("via", ["storage", "writer"])
def test_raw_cas_cannot_add_a_withdrawal(store, clock, via):
    a = create(store, "evt-a")
    value, version = raw_row(store, a.key)
    value["lifecycle"]["withdrawal"] = _good(clock["t"], version + 1)
    before = raw_row(store, a.key)
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        _cas(store if via == "storage" else W(store), a.key, value, version)
    assert exc.value.reason == mr.RECEIPT_LIFECYCLE_ONLY
    assert raw_row(store, a.key) == before


# 7. concurrent supersession: exactly one withdrawal


def test_concurrent_supersede_leaves_exactly_one_withdrawal(store, clock):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    clock["t"] += 100
    rivals = [create(store, f"evt-r{i}", supersedes=a.candidate_id) for i in range(4)]
    gate = threading.Barrier(len(rivals))
    results = {}

    def run(cand):
        gate.wait()
        results[cand] = promote(store, cand).ok

    threads = [threading.Thread(target=run, args=(r.candidate_id,)) for r in rivals]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60)
    winners = [c for c, ok in results.items() if ok]
    assert len(winners) == 1 and len(results) == len(rivals)
    view = read(store, a.candidate_id)
    assert view["withdrawal"]["superseded_by"] == winners[0]
    history = raw_row(store, a.key)[0]["lifecycle"]["history"]
    assert [h["action"] for h in history].count(pl.ACTION_SUPERSEDED) == 1
    for loser in set(results) - set(winners):
        assert read(store, loser)["refusal"] == pl.READ_NOT_PROMOTED


# 8. effective head: a stale version cannot rewrite the withdrawn row


def test_stale_cas_on_withdrawn_row_is_effective_head_mismatch(store, superseded):
    key = superseded["a"].key
    before = raw_row(store, key)
    value, _ = before
    assert _cas(store, key, value, 2) is False  # version 2 is no longer the head
    assert raw_row(store, key) == before


# 9. read authorization and typed refusals


@pytest.mark.parametrize("reviewer", [OTHER, UNAUTH, INTERN, None],
                         ids=["other-project", "unauthenticated", "intern", "none"])
def test_unauthorized_reader_gets_an_explicit_refusal(store, superseded, reviewer):
    for cand in (superseded["a"].candidate_id, "cand-missing"):
        assert read(store, cand, reviewer=reviewer) == {
            "contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": cand,
            "refusal": pl.READ_UNAUTHORIZED}


def test_not_found_and_not_promoted_are_typed(store, clock):
    assert read(store, "cand-missing")["refusal"] == pl.READ_NOT_FOUND
    c = create(store, "evt-c")
    assert read(store, c.candidate_id) == {"contract": pl.RECEIPT_READ_CONTRACT,
                                           "candidate_id": c.candidate_id,
                                           "refusal": pl.READ_NOT_PROMOTED}
    assert pl.reject_candidate(W(store), project="proj-a", candidate_id=c.candidate_id,
                               approver=COORD, reason="no").ok
    assert read(store, c.candidate_id)["refusal"] == pl.READ_NOT_PROMOTED


def test_deprecated_before_the_stamp_is_refused_not_guessed(store, superseded):
    key = superseded["a"].key
    value, _ = raw_row(store, key)
    del value["lifecycle"]["withdrawal"]  # a row deprecated before B06; no backfill
    raw_write(store, key, value)
    view = read(store, superseded["a"].candidate_id)
    assert view["refusal"] == "" and view["receipt"]["adopted_at"] == superseded["t_adopt"]
    assert view["withdrawal"] is None
    assert view["withdrawal_refusal"] == mr.WITHDRAWAL_MISSING


def test_tampered_withdrawal_is_refused(store, superseded):
    key = superseded["a"].key
    value, _ = raw_row(store, key)
    value["lifecycle"]["withdrawal"]["at"] -= 3600
    raw_write(store, key, value)
    view = read(store, superseded["a"].candidate_id)
    assert view["withdrawal"] is None
    assert view["withdrawal_refusal"] == mr.WITHDRAWAL_INVALID


def test_legacy_adoption_without_receipt_is_refused(store, clock):
    a = create(store, "evt-a")
    assert promote(store, a.candidate_id).ok
    value, _ = raw_row(store, a.key)
    del value["lifecycle"]["adoption_receipt"]
    raw_write(store, a.key, value)
    assert read(store, a.candidate_id)["refusal"] == mr.RECEIPT_MISSING


# Accepted B06 public adapter; omission of reviewer retains the A01 API.
def public_read(store, cand, reviewer=COORD):
    return pl.adoption_receipt(type(store)(store.path), project="proj-a",
                               candidate_id=cand, reviewer=reviewer, fleet="")


def test_public_adoption_receipt_accepted_shape(store, clock):
    a = create(store)
    assert promote(store, a.candidate_id, now=clock["t"] - TEN_YEARS).ok
    assert public_read(store, a.candidate_id) == {
        "contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": a.candidate_id,
        "refusal": "", "key": a.key, "version": 2, "transition": "promote",
        "to_status": "active", "at": clock["t"], "approver": "coord-a",
        "approver_role": pl.ROLE_PROJECT_COORDINATOR, "receipt": f"{a.key}@v2",
        "withdrawn": None, "withdrawal": None, "withdrawal_refusal": ""}
    legacy = pl.adoption_receipt(store, project="proj-a", candidate_id=a.candidate_id)
    assert set(legacy) == {"receipt", "procedure_sha256", "row_status", "active"}
    assert legacy["receipt"]["adopted_at"] == public_read(store, a.key)["at"]


def test_public_withdrawn_receipt_keeps_original_identity(store, superseded):
    a = superseded["a"]
    view = public_read(store, a.candidate_id)
    assert view["withdrawn"] == {
        "at": superseded["t_withdraw"], "version": 3, "action": "superseded"}
    assert view["withdrawn"]["at"] == superseded["t_withdraw"]
    assert view["key"] == a.key and view["version"] == 2
    assert view["receipt"] == f"{a.key}@v2"
    assert view["approver"] == "coord-a"
    assert view["approver_role"] == pl.ROLE_PROJECT_COORDINATOR
    assert view["at"] == superseded["t_adopt"]
    assert view["transition"] == "promote" and view["to_status"] == "active"
    assert view["withdrawal"]["version"] == 3
    assert view["withdrawal"]["at"] == superseded["t_withdraw"]
    assert public_read(store, a.key) == view


@pytest.mark.parametrize("state,reason", [
    ("absent", pl.READ_NOT_FOUND), ("candidate", pl.READ_NOT_PROMOTED),
    ("missing-receipt", mr.RECEIPT_MISSING), ("invalid-receipt", mr.RECEIPT_INVALID),
])
def test_public_absent_receipt_is_typed(store, clock, state, reason):
    cand = "cand-missing"
    if state != "absent":
        a = create(store)
        cand = a.candidate_id
        if state != "candidate":
            assert promote(store, cand).ok
            value, _ = raw_row(store, a.key)
            if state == "missing-receipt":
                del value["lifecycle"]["adoption_receipt"]
            else:
                value["lifecycle"]["adoption_receipt"]["version"] = 0
            raw_write(store, a.key, value)
    assert public_read(store, cand) == {
        "contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": cand, "refusal": reason}


@pytest.mark.parametrize("reviewer", [OTHER, UNAUTH, INTERN, None])
def test_public_unauthorized_receipt_is_typed_without_lookup(store, monkeypatch, reviewer):
    def unexpected_lookup(*args, **kwargs):
        pytest.fail("unauthorized reads must not look up a row")
    monkeypatch.setattr(pl, "_receipt_rows", unexpected_lookup)
    assert public_read(store, "cand-private", reviewer) == {
        "contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": "cand-private",
        "refusal": pl.READ_UNAUTHORIZED}


@pytest.mark.parametrize("state,reason", [
    ("missing", mr.WITHDRAWAL_MISSING), ("invalid", mr.WITHDRAWAL_INVALID),
])
def test_public_unverified_withdrawal_is_typed(store, superseded, state, reason):
    a = superseded["a"]
    value, _ = raw_row(store, a.key)
    if state == "missing":
        del value["lifecycle"]["withdrawal"]
    else:
        value["lifecycle"]["withdrawal"]["at"] -= 3600
    raw_write(store, a.key, value)
    assert public_read(store, a.candidate_id) == {
        "contract": pl.RECEIPT_READ_CONTRACT, "candidate_id": a.candidate_id,
        "refusal": reason}
