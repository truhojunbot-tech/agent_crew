"""#716 — lifecycle-owned adoption receipt at candidate -> active_procedure.

athena#878 ended BINDING_CLASS_UNBOUNDED because `promote_candidate` took the
adoption time from the caller (`now=`). The lifecycle now stamps the receipt
from its own clock; replay tests reach it only through the `_clock` seam.
"""
import inspect
import json
import sqlite3
import time

import pytest

from agent_crew import memory_runtime as mr
from agent_crew import procedural_lifecycle as pl
from agent_crew import procedural_memory as pm
from agent_crew.memory_runtime import (
    HybridMemoryStorage, MemoryRecord, MemoryScope, SQLiteMemoryStorage,
)

T_CREATE = 1_800_000_000.0
#: What a caller claims: an adoption long before the real one.
T1 = 1_700_000_000.0
COORD = pl.Approver("coord-a", pl.ROLE_PROJECT_COORDINATOR, "proj-a", authenticated=True)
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
    """The lifecycle clock (T3), always after T1 and with the TTL still ahead."""
    state = {"t": float(int(time.time())) + 1000.0}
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


def receipt(store, cand):
    return pl.adoption_receipt(type(store)(store.path), project="proj-a", candidate_id=cand)


def raw_row(store, key):
    with sqlite3.connect(store.path) as db:
        value, version = db.execute("SELECT value, version FROM adr001_memory WHERE key=?",
                                    (key,)).fetchone()
    return json.loads(value), version


def served_keys(store):
    scope = MemoryScope(project="proj-a")
    keys = {r.key for r in store.retrieve(scope)}
    keys |= {r.key for r in store.retrieve(scope, layers={"procedural"})}
    shadow, _ = store.retrieve_shadow(scope, {"procedural"}, 50, query="verify")
    keys |= {r.key for r in shadow}
    if isinstance(store, HybridMemoryStorage):
        ranked = store.retrieve_ranked(scope, "verify", "implementer", 50, 10**6)
        keys |= {r["key"] for r in ranked["head"] + ranked["middle"]}
    return keys


@pytest.fixture
def t1_promote(store, clock):
    """A promote whose caller passed T1 < the real adoption time T3."""
    out = create(store)
    promoted = promote(store, out.candidate_id, now=T1)
    assert promoted.ok
    return {"candidate_id": out.candidate_id, "key": out.key, "T1": T1, "T3": clock["t"],
            "outcome": promoted}


# 1. caller now=T1 < real time -> receipt time is the lifecycle clock


def test_receipt_time_is_lifecycle_clock_not_caller_t1(store, t1_promote):
    r = receipt(store, t1_promote["candidate_id"])
    assert r["adopted_at"] == t1_promote["T3"] != T1
    assert r["proposal_id"] == t1_promote["candidate_id"]
    assert r["approver"] == "coord-a" and r["approver_role"] == pl.ROLE_PROJECT_COORDINATOR
    assert r["proposer"] == "pl-proj-a"
    assert r["version"] == 2 and r["contract"] == pl.RECEIPT_CONTRACT
    assert t1_promote["outcome"].at == r["adopted_at"]
    assert t1_promote["outcome"].receipt == r
    # No second copy of the caller value anywhere in the stored row.
    value, _ = raw_row(store, t1_promote["key"])
    assert str(T1) not in json.dumps(value) and repr(T1) not in json.dumps(value)
    life = value["lifecycle"]
    assert life["disposition"]["at"] == r["adopted_at"]
    assert life["procedure"]["effective_at"] == r["adopted_at"]
    assert {h["at"] for h in life["history"] if h["action"] == pl.ACTION_PROMOTE} \
        == {r["adopted_at"]}


# 2. negative control: no public argument injects the receipt time


def test_no_public_argument_can_inject_receipt_time(store, clock):
    public = {name: fn for name, fn in vars(pl).items()
              if inspect.isfunction(fn) and not name.startswith("_")
              and fn.__module__ == pl.__name__}
    for name, fn in public.items():
        params = set(inspect.signature(fn).parameters)
        assert not params & {"clock", "adopted_at", "receipt", "adoption_receipt",
                             "transition_at", "at"}, name
    assert pl._clock is not None and "_clock" not in inspect.signature(
        pl.promote_candidate).parameters

    # Blackboard-style pass-through: **common carries now=T1.
    out = create(store)
    common = {"project": "proj-a", "fleet": "", "now": T1}
    assert pl.promote_candidate(W(store), candidate_id=out.candidate_id, approver=COORD,
                                **common).ok
    assert receipt(store, out.candidate_id)["adopted_at"] == clock["t"]
    # Any receipt-shaped keyword is refused outright, not silently honoured.
    other = create(store, "evt-2")
    for kw in ("adopted_at", "clock", "receipt", "at"):
        with pytest.raises(TypeError):
            pl.promote_candidate(W(store), candidate_id=other.candidate_id, approver=COORD,
                                 **common, **{kw: T1})
    assert receipt(store, other.candidate_id) is None


# 3. recall side proves T1 != receipt time


def test_recall_side_proves_t1_is_not_the_receipt_time(store, t1_promote):
    reopened = type(store)(store.path)
    by_candidate = pl.adoption_receipt(reopened, project="proj-a",
                                       candidate_id=t1_promote["candidate_id"])
    by_key = pl.adoption_receipt(reopened, project="proj-a", candidate_id=t1_promote["key"])
    by_procedure = pl.adoption_receipt(reopened, project="proj-a",
                                       candidate_id=by_candidate["procedure_id"])
    assert by_candidate == by_key == by_procedure
    assert by_candidate["adopted_at"] != t1_promote["T1"]
    assert by_candidate["adopted_at"] > t1_promote["T1"]
    [proc] = pl.active_procedures(reopened, project="proj-a")
    assert proc.procedure_id == by_candidate["procedure_id"]


# 4. supersede: receipt for the new procedure only; the old one is untouched


def test_supersede_writes_receipt_for_new_only_and_keeps_old(store, clock):
    old = create(store, "evt-old")
    assert promote(store, old.candidate_id).ok
    old_receipt = receipt(store, old.candidate_id)
    clock["t"] += 500
    new = create(store, "evt-new", supersedes=old.candidate_id)
    out = promote(store, new.candidate_id, now=T1)
    assert out.ok and out.superseded == old.candidate_id
    assert receipt(store, old.candidate_id) == old_receipt
    new_receipt = receipt(store, new.candidate_id)
    assert new_receipt["adopted_at"] == clock["t"] != old_receipt["adopted_at"]
    assert new_receipt["proposal_id"] == new.candidate_id
    old_value, _ = raw_row(store, old.key)
    assert old_value["lifecycle"]["status"] == pm.DEPRECATED
    assert old_value["lifecycle"]["adoption_receipt"] == old_receipt


# 5. re-promote / replayed promote: no second receipt, no rewrite


def test_repromote_and_replay_never_rewrite_the_receipt(store, clock):
    out = create(store)
    assert promote(store, out.candidate_id).ok
    first = receipt(store, out.candidate_id)
    before = raw_row(store, out.key)
    clock["t"] += 999
    again = promote(store, out.candidate_id, now=T1)
    assert not again.ok and again.receipt == {}
    assert raw_row(store, out.key) == before

    # A replay that put the row back to candidate while it kept its receipt.
    value, version = before
    replay = json.loads(json.dumps(value))
    replay["lifecycle"]["status"] = pm.CANDIDATE
    scope = MemoryScope(project="proj-a")
    assert store.compare_and_set([(MemoryRecord("procedural", out.key, replay, scope,
                                                version + 1), version)])
    refused = promote(store, out.candidate_id)
    assert not refused.ok and any("append-only" in r for r in refused.reasons)
    assert receipt(store, out.candidate_id) == first


# 6. pre-existing active rows without a receipt are held out as RECEIPT_MISSING


def test_active_row_without_receipt_is_held_out_receipt_missing(store, clock):
    store.put(MemoryRecord("procedural", "owner_principle:legacy",
                           {"text": "verify legacy principle"}, MemoryScope(project="proj-a")))
    legacy = create(store, "evt-legacy")
    kept = create(store, "evt-kept")
    assert promote(store, legacy.candidate_id).ok and promote(store, kept.candidate_id).ok
    value, version = raw_row(store, legacy.key)
    value["lifecycle"].pop("adoption_receipt")  # as written before #716
    assert store.compare_and_set([(MemoryRecord("procedural", legacy.key, value,
                                                MemoryScope(project="proj-a"), version + 1),
                                   version)])

    assert mr.procedure_hold_reason(value) == pl.RECEIPT_MISSING == "RECEIPT_MISSING"
    with pytest.raises(mr.ProcedureHeldOut) as exc:
        mr.servable_procedure(value)
    assert exc.value.reason == pl.RECEIPT_MISSING
    served = served_keys(store)
    assert legacy.key not in served
    assert {kept.key, "owner_principle:legacy"} <= served
    assert [p.procedure_id for p in pl.active_procedures(store, project="proj-a")] \
        == [receipt(store, kept.candidate_id)["procedure_id"]]
    assert [(r.key, reason) for r, reason in pl.held_out_rows(store, project="proj-a")] \
        == [(legacy.key, pl.RECEIPT_MISSING)]
    # Nothing was backfilled.
    assert receipt(store, legacy.candidate_id) is None
    assert "adoption_receipt" not in raw_row(store, legacy.key)[0]["lifecycle"]


@pytest.mark.parametrize("mutate", [
    lambda r: r.__setitem__("proposal_id", "cand-other"),
    lambda r: r.__setitem__("procedure_id", "proc-other"),
    lambda r: r.__setitem__("approver", ""),
    lambda r: r.__setitem__("adopted_at", True),
    lambda r: r.__setitem__("adopted_at", "soon"),
    lambda r: r.pop("adopted_at"),
])
def test_receipt_that_does_not_match_the_row_is_receipt_missing(store, clock, mutate):
    out = create(store)
    assert promote(store, out.candidate_id).ok
    value, _ = raw_row(store, out.key)
    mutate(value["lifecycle"]["adoption_receipt"])
    assert mr.procedure_hold_reason(value) == pl.RECEIPT_MISSING


# 7. #1163 layer-bound reads keep serving a receipted row


def test_layer_bound_reads_serve_receipted_row(store, clock):
    out = create(store)
    assert promote(store, out.candidate_id, now=T1).ok
    scope = MemoryScope(project="proj-a")
    assert out.key in {r.key for r in store.retrieve(scope, layers={"procedural"})}
    assert out.key not in {r.key for r in store.retrieve(scope, layers={"semantic"})}
    assert out.key in served_keys(store)
