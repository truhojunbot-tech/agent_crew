"""#716 — lifecycle-owned adoption receipt at candidate -> active_procedure.

athena#878 ended BINDING_CLASS_UNBOUNDED because `promote_candidate` took the
adoption time from the caller (`now=`). The lifecycle now stamps the receipt
from its own clock; replay tests reach it only through the `_clock` seam.
The time is sampled under the write lock, in the transaction that commits the
adoption; it is provenance, not a point-in-time visibility bound. Every storage
write path refuses a new head that drops or changes a stored receipt
(``RECEIPT_IMMUTABLE``, reviews of PR #1167).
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
    """The lifecycle clock (T3): after T1, before the storage's clock, TTL still ahead."""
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


def receipt(store, cand):
    view = pl.adoption_receipt(type(store)(store.path), project="proj-a", candidate_id=cand)
    return None if view is None else view["receipt"]


def raw_write(store, key, value):
    """Write ``value`` straight into the table, as code that predates #716 (or a
    process that opens the DB file directly) would: no storage rule runs."""
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE adr001_memory SET value=? WHERE key=?", (json.dumps(value), key))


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
    assert "available_at" not in r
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
    view = pl.adoption_receipt(reopened, project="proj-a",
                               candidate_id=t1_promote["candidate_id"])
    by_key = pl.adoption_receipt(reopened, project="proj-a", candidate_id=t1_promote["key"])
    by_procedure = pl.adoption_receipt(reopened, project="proj-a",
                                       candidate_id=view["receipt"]["procedure_id"])
    assert view == by_key == by_procedure
    assert view["row_status"] == pm.ACTIVE and view["active"] is True
    by_candidate = view["receipt"]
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
    # The deprecated row's receipt is history, not an active adoption.
    view = pl.adoption_receipt(store, project="proj-a", candidate_id=old.candidate_id)
    assert view == {"receipt": old_receipt, "row_status": pm.DEPRECATED, "active": False}
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=new.candidate_id)["active"]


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
    assert raw_row(store, out.key)[0]["lifecycle"]["adoption_receipt"] == first


# 6. pre-existing active rows without a receipt are held out as RECEIPT_MISSING


def test_active_row_without_receipt_is_held_out_receipt_missing(store, clock):
    store.put(MemoryRecord("procedural", "owner_principle:legacy",
                           {"text": "verify legacy principle"}, MemoryScope(project="proj-a")))
    legacy = create(store, "evt-legacy")
    kept = create(store, "evt-kept")
    assert promote(store, legacy.candidate_id).ok and promote(store, kept.candidate_id).ok
    value, version = raw_row(store, legacy.key)
    value["lifecycle"].pop("adoption_receipt")  # as written before #716
    # The storage refuses dropping a receipt, so write the legacy row raw.
    with pytest.raises(mr.MemoryWriteRefused) as refused:
        store.compare_and_set([(MemoryRecord("procedural", legacy.key, value,
                                             MemoryScope(project="proj-a"), version + 1),
                                version)])
    assert refused.value.reason == "RECEIPT_IMMUTABLE"
    raw_write(store, legacy.key, value)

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
def test_receipt_that_does_not_match_the_row_is_receipt_invalid(store, clock, mutate):
    out = create(store)
    assert promote(store, out.candidate_id).ok
    value, _ = raw_row(store, out.key)
    mutate(value["lifecycle"]["adoption_receipt"])
    assert mr.procedure_hold_reason(value) == pl.RECEIPT_INVALID


# 7. #1163 layer-bound reads keep serving a receipted row


def test_layer_bound_reads_serve_receipted_row(store, clock):
    out = create(store)
    assert promote(store, out.candidate_id, now=T1).ok
    scope = MemoryScope(project="proj-a")
    assert out.key in {r.key for r in store.retrieve(scope, layers={"procedural"})}
    assert out.key not in {r.key for r in store.retrieve(scope, layers={"semantic"})}
    assert out.key in served_keys(store)


# ── review of PR #1167: receipts are immutable, validated and commit-bound ──


def test_receipt_roles_track_the_lifecycle_origin_roles():
    assert mr._RECEIPT_ROLE_BY_ORIGIN == pl._REQUIRED_ROLE


def _promoted(store):
    out = create(store)
    assert promote(store, out.candidate_id).ok
    value, version = raw_row(store, out.key)
    return out, value, version


def _cas(target, key, value, version):
    return target.compare_and_set([(MemoryRecord("procedural", key, value,
                                                 MemoryScope(project="proj-a"), version + 1),
                                    version)])


@pytest.mark.parametrize("via", ["storage", "writer"])
@pytest.mark.parametrize("mutate", [
    pytest.param(lambda r: r.__setitem__("adopted_at", r["adopted_at"] - 3600), id="backdated"),
    pytest.param(lambda r: r.__setitem__("adopted_at", r["adopted_at"] + 3600), id="future"),
    pytest.param(lambda r: r.__setitem__("adopted_at", int(r["adopted_at"])),
                 id="same-value-other-bytes"),
    pytest.param(lambda r: r.__setitem__("approver", "someone-else"), id="approver"),
    pytest.param(lambda r: r.pop("proposer"), id="no-proposer"),
    pytest.param(lambda r: r.clear(), id="emptied"),
])
def test_authorized_cas_cannot_rewrite_a_stored_receipt(store, clock, via, mutate):
    out, value, version = _promoted(store)
    before = raw_row(store, out.key)
    mutate(value["lifecycle"]["adoption_receipt"])
    target = store if via == "storage" else W(store)
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        _cas(target, out.key, value, version)
    assert exc.value.reason == "RECEIPT_IMMUTABLE"
    assert raw_row(store, out.key) == before


def test_cas_cannot_drop_a_receipt_or_create_a_malformed_one(store, clock):
    out, value, version = _promoted(store)
    value["lifecycle"]["adoption_receipt"] = None
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        _cas(W(store), out.key, value, version)
    assert exc.value.reason == "RECEIPT_IMMUTABLE"

    other = create(store, "evt-2")
    value, version = raw_row(store, other.key)
    forged = dict(receipt(store, out.candidate_id))
    forged.update(proposal_id=other.candidate_id, version=version + 1)
    for bad in ({"version": version + 7}, {"adopted_at": "soon"}, {"adopted_at": True}):
        value["lifecycle"]["adoption_receipt"] = {**forged, **bad}
        with pytest.raises(mr.MemoryWriteRefused) as exc:
            _cas(W(store), other.key, value, version)
        assert exc.value.reason == "RECEIPT_REFUSED"
    assert "adoption_receipt" not in raw_row(store, other.key)[0]["lifecycle"]


def test_receipt_cannot_be_written_outside_a_transition(store, clock):
    out, value, _ = _promoted(store)
    scope = MemoryScope(project="proj-a")
    for put in (store.put, W(store).put, W(store).put_if_absent,
                lambda rec: W(store).put_many([rec])):
        with pytest.raises(mr.MemoryWriteRefused) as exc:
            put(MemoryRecord("procedural", "procedure:cand-forged", value, scope))
        assert exc.value.reason == "RECEIPT_OUTSIDE_TRANSITION"
    assert pl.adoption_receipt(store, project="proj-a", candidate_id="cand-forged") is None


def _forge(value, **receipt):
    value["lifecycle"]["adoption_receipt"].update(receipt)
    return value


def _shift_adoption(value, dt):
    """Move every copy of the adoption time consistently, as a careful forger would."""
    life = value["lifecycle"]
    t = life["adoption_receipt"]["adopted_at"] + dt
    life["adoption_receipt"]["adopted_at"] = t
    life["procedure"]["effective_at"] = t
    life["procedure"]["history"][0]["at"] = t
    life["disposition"]["at"] = t
    for h in life["history"]:
        if h["action"] == pl.ACTION_PROMOTE:
            h["at"] = t
    return value


@pytest.mark.parametrize("forge,reason", [
    pytest.param(lambda v: _forge(v, adopted_at=v["lifecycle"]["adoption_receipt"]
                                  ["adopted_at"] - 3600), pl.RECEIPT_INVALID, id="backdated"),
    pytest.param(lambda v: _shift_adoption(v, 3600), pl.RECEIPT_NOT_EFFECTIVE,
                 id="future-consistent"),
    pytest.param(lambda v: _forge(v, adopted_at=v["lifecycle"]["adoption_receipt"]
                                  ["adopted_at"] + 3600), pl.RECEIPT_INVALID, id="future-alone"),
    pytest.param(lambda v: _forge(v, contract="other/v1"), pl.RECEIPT_INVALID, id="contract"),
    pytest.param(lambda v: _forge(v, approver_role=pl.ROLE_OWNER), pl.RECEIPT_INVALID,
                 id="role-not-origin"),
    pytest.param(lambda v: _forge(v, proposer="someone"), pl.RECEIPT_INVALID, id="proposer"),
    pytest.param(lambda v: _forge(v, version=True), pl.RECEIPT_INVALID, id="version-bool"),
    pytest.param(lambda v: _forge(v, procedure_version=9), pl.RECEIPT_INVALID,
                 id="procedure-version"),
    pytest.param(lambda v: _forge(v, extra="x"), pl.RECEIPT_INVALID, id="unknown-field"),
    pytest.param(lambda v: v["lifecycle"]["disposition"].__setitem__("by", "other") or v,
                 pl.RECEIPT_INVALID, id="disposition-approver"),
    pytest.param(lambda v: v["lifecycle"].__setitem__("history", v["lifecycle"]["history"][:1])
                 or v, pl.RECEIPT_INVALID, id="history-dropped"),
    pytest.param(lambda v: v["lifecycle"].__setitem__("adoption_receipt", "receipt") or v,
                 pl.RECEIPT_INVALID, id="malformed-string"),
    pytest.param(lambda v: v["lifecycle"].__setitem__("adoption_receipt", ["x"]) or v,
                 pl.RECEIPT_INVALID, id="malformed-list"),
])
def test_persisted_forged_receipt_is_neither_served_nor_returned(store, clock, forge, reason):
    """Rows forged past the storage rules (raw DB write) fail the one read contract."""
    out, value, _ = _promoted(store)
    kept = create(store, "evt-kept")
    assert promote(store, kept.candidate_id).ok
    proc_id = value["lifecycle"]["procedure"]["procedure_id"]
    raw_write(store, out.key, forge(value))

    assert mr.procedure_hold_reason(raw_row(store, out.key)[0]) == reason
    assert out.key not in served_keys(store) and kept.key in served_keys(store)
    assert [p.procedure_id for p in pl.active_procedures(store, project="proj-a")] \
        == [receipt(store, kept.candidate_id)["procedure_id"]]
    for ident in (out.candidate_id, out.key, proc_id):
        assert pl.adoption_receipt(store, project="proj-a", candidate_id=ident) is None
    assert [(r.key, why) for r, why in pl.held_out_rows(store, project="proj-a")] \
        == [(out.key, reason)]


def test_future_lifecycle_clock_is_held_out_not_effective(store, monkeypatch):
    """No storage clock second-guesses the lifecycle's; a reader holds a future one out."""
    monkeypatch.setattr(pl, "_clock", lambda: time.time() + 1000.0)
    out = create(store)
    assert promote(store, out.candidate_id).ok
    assert mr.procedure_hold_reason(raw_row(store, out.key)[0]) == pl.RECEIPT_NOT_EFFECTIVE
    assert out.key not in served_keys(store)


# ── review of PR #1167 at e5b31d5e ──
# P1-1: the receipt time is sampled under the write lock, in the one transaction
# that commits the adoption; nothing writes the receipt afterwards.


def test_receipt_time_is_sampled_under_the_lock_in_one_transaction(store, monkeypatch):
    out = create(store)
    real_connect = sqlite3.connect
    statements, locked, sampled = [], [], []

    def traced(*a, **kw):
        conn = real_connect(*a, **kw)
        conn.set_trace_callback(statements.append)
        return conn

    def lifecycle_clock():
        probe = real_connect(store.path, timeout=0)
        try:
            probe.execute("BEGIN IMMEDIATE")
            probe.rollback()
            locked.append(False)
        except sqlite3.OperationalError:
            locked.append(True)
        finally:
            probe.close()
        statements.append("<lifecycle clock>")
        sampled.append(float(int(time.time())) - 1000.0)
        return sampled[-1]

    monkeypatch.setattr(pl, "_clock", lifecycle_clock)
    monkeypatch.setattr(sqlite3, "connect", traced)
    try:
        assert promote(store, out.candidate_id).ok
    finally:
        monkeypatch.setattr(sqlite3, "connect", real_connect)

    assert locked == [True]  # another writer could not take the lock
    begins = [i for i, sql in enumerate(statements) if sql.startswith("BEGIN IMMEDIATE")]
    assert len(begins) == 1  # one write transaction, no second one for the receipt
    stamp = statements.index("<lifecycle clock>")
    commit = next(i for i, sql in enumerate(statements) if i > begins[0] and sql == "COMMIT")
    assert begins[0] < stamp < commit
    assert not [sql for sql in statements[commit + 1:]
                if sql.split(None, 1)[0] in ("UPDATE", "INSERT", "DELETE")]
    assert receipt(store, out.candidate_id)["adopted_at"] == sampled[0]


# P1-2: no write API makes a new effective head that drops or changes a receipt.


def _drop(value):
    value["lifecycle"].pop("adoption_receipt")
    return value


def _alter(value):
    value["lifecycle"]["adoption_receipt"]["adopted_at"] -= 3600
    return value


def _same_value_other_bytes(value):
    r = value["lifecycle"]["adoption_receipt"]
    r["adopted_at"] = int(r["adopted_at"])  # equal as a number, not as stored bytes
    value["lifecycle"]["note"] = "an otherwise legitimate edit makes a new head"
    return value


RECEIPT_EDITS = [pytest.param(_drop, id="removed"), pytest.param(_alter, id="altered"),
                 pytest.param(_same_value_other_bytes, id="other-bytes")]


def _revision_rows(store, key):
    with sqlite3.connect(store.path) as db:
        return db.execute("SELECT key, value, version FROM adr001_memory "
                          "WHERE key=? OR key GLOB ?", (key, key + "@v*")).fetchall()


def _assert_head_unchanged(store, out, before):
    assert _revision_rows(store, out.key) == before
    assert pl.adoption_receipt(store, project="proj-a", candidate_id=out.candidate_id)["active"]
    assert out.key in served_keys(store)


@pytest.mark.parametrize("edit", RECEIPT_EDITS)
@pytest.mark.parametrize("via", ["writer", "storage"])
def test_put_version_plus_one_cannot_supersede_a_receipted_head(store, clock, edit, via):
    """MemoryWriter.put -> SQLiteMemoryStorage.put -> _append_revision (the P1 path)."""
    out, value, version = _promoted(store)
    before = _revision_rows(store, out.key)
    target = W(store) if via == "writer" else store
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        target.put(MemoryRecord("procedural", out.key, edit(value),
                                MemoryScope(project="proj-a"), version + 1))
    assert exc.value.reason == "RECEIPT_IMMUTABLE"
    _assert_head_unchanged(store, out, before)


@pytest.mark.parametrize("edit", RECEIPT_EDITS)
def test_append_revision_version_plus_one_refuses_receipt_change(store, clock, edit):
    out, value, version = _promoted(store)
    before = _revision_rows(store, out.key)
    record = MemoryRecord("procedural", out.key, edit(value), MemoryScope(project="proj-a"),
                          version + 1)
    with sqlite3.connect(store.path) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(mr.MemoryWriteRefused) as exc:
            SQLiteMemoryStorage._append_revision(db, record,
                                                 mr._canonical_scope_json(record.scope))
        db.rollback()
    assert exc.value.reason == "RECEIPT_IMMUTABLE"
    _assert_head_unchanged(store, out, before)


@pytest.mark.parametrize("edit", RECEIPT_EDITS)
@pytest.mark.parametrize("via", ["put_many", "put_if_absent"])
def test_put_many_refuses_receipt_change(store, clock, edit, via):
    out, value, version = _promoted(store)
    before = _revision_rows(store, out.key)
    record = MemoryRecord("procedural", out.key, edit(value), MemoryScope(project="proj-a"),
                          version + 1)
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        if via == "put_many":
            W(store).put_many([record])
        else:
            W(store).put_if_absent(record)
    assert exc.value.reason == "RECEIPT_IMMUTABLE"
    _assert_head_unchanged(store, out, before)


@pytest.mark.parametrize("edit", RECEIPT_EDITS)
def test_put_many_shadow_refuses_receipt_change(store, clock, edit):
    """put_many_shadow only writes derived layers; the rule is the value's, not the layer's."""
    out, value, _ = _promoted(store)
    scope = MemoryScope(project="proj-a")
    key = "task:receipted"
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                   "VALUES ('decision',?,?,?,1,?)",
                   (key, json.dumps(value), mr._canonical_scope_json(scope), time.time()))
    before = _revision_rows(store, key)
    with pytest.raises(mr.MemoryWriteRefused) as exc:
        store.put_many_shadow([MemoryRecord("decision", key, edit(json.loads(json.dumps(value))),
                                            scope, 2)])
    assert exc.value.reason == "RECEIPT_IMMUTABLE"
    assert _revision_rows(store, key) == before


def test_lifecycle_supersede_keeps_the_receipt_byte_identical(store, clock):
    """The lifecycle's own transition (deprecate by supersession) is allowed."""
    old = create(store, "evt-old")
    assert promote(store, old.candidate_id).ok
    with sqlite3.connect(store.path) as db:
        old_bytes = db.execute("SELECT json_extract(value,'$.lifecycle.adoption_receipt') "
                               "FROM adr001_memory WHERE key=?", (old.key,)).fetchone()[0]
    clock["t"] += 10
    new = create(store, "evt-new", supersedes=old.candidate_id)
    assert promote(store, new.candidate_id).ok
    value, version = raw_row(store, old.key)
    assert value["lifecycle"]["status"] == pm.DEPRECATED and version == 3
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT json_extract(value,'$.lifecycle.adoption_receipt') "
                          "FROM adr001_memory WHERE key=?", (old.key,)).fetchone()[0] \
            == old_bytes
