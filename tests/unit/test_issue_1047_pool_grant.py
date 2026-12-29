"""#1047: a Quota grant lets one named task through a pool hold.

Under ``admissions_effective[claude]=hold`` Quota can decide one task should
still run (alpha_engine ``retry-impl-48142056-a1``, Athena's 11-24 00Z
deadline). Quota writes ``pool_grants.json``; the crew only reads it. A grant
matches on the server identity (never ``task.project``), the round's pool, the
row id or (``include_lineage``) its lineage root, a non-empty
``authority_ref``, an unexpired epoch ``expires_at`` and the count of
``pool_grant_used`` events below ``max_dispatches``. Everything else fails
closed to today's park.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1033_effective_pool import _eff_body
from tests.unit.test_issue_1033_pool_hold import (
    CLAUDE_IMPL,
    _app,
    _events,
    _impl,
    _signal,
    _wait,
)
from tests.unit.test_issue_1033_pool_hold import (
    notices as notices,  # noqa: PLC0414 (re-export the pytest fixture)
)

ROOT = "retry-impl-48142056-a1"
FIX = "fix-review-retry-impl-48142056-a1-r0-r1"


def _grant(**over):
    grant = {"grant_id": "g-1", "authority_ref": "bb 20261121t065931z",
             "project": "agent_crew", "task_id": ROOT, "pool": "claude",
             "expires_at": time.time() + 3600, "max_dispatches": 1,
             "include_lineage": False}
    grant.update(over)
    return grant


def _grants(tmp_path, monkeypatch, *grants, raw=None):
    path = tmp_path / "quota" / "pool_grants.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw if raw is not None
                    else json.dumps({"schema": 1, "grants": list(grants)}))
    monkeypatch.setenv(pool_signal.POOL_GRANTS_ENV, str(path))
    return path


def _hold(tmp_path, monkeypatch):
    _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "hold", "codex": "open"}))


def _fix(queue, task_id=FIX, root=ROOT):
    # Auto fix rounds are ``implement`` rows carrying the lineage root.
    queue.enqueue(TaskRequest(task_id, "implement", "fix", branch="main",
                              project="agent_crew",
                              context={"risk_tier": 1, "lineage_root_task_id": root}))
    return task_id


def _used(queue, task_id):
    return _events(queue, task_id, pool_signal.GRANT_USED_EVENT)


def _parks(tmp_path, monkeypatch, *grants, raw=None, task_id=ROOT, project="agent_crew"):
    """Under a Claude hold the row parks with zero dispatches and zero uses."""
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, *grants, raw=raw)
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _impl(queue, task_id, project=project)
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status(task_id) == "waiting_pool")
        time.sleep(0.2)
    assert dispatched == []
    assert _used(queue, task_id) == []
    assert len(_events(queue, task_id, "pool_hold_parked")) == 1


# ── reader ────────────────────────────────────────────────────────────────

def test_conftest_never_reads_the_live_grants_file():
    assert "alfred/quota" not in pool_signal.pool_grants_path()


def test_load_keeps_valid_entries_only(tmp_path, monkeypatch):
    bad = [_grant(authority_ref=""), _grant(authority_ref=None), _grant(pool="gemini"),
           _grant(expires_at="2026-11-24T00:00:00Z"), _grant(expires_at=True),
           _grant(max_dispatches=-1), _grant(max_dispatches=1.5),
           _grant(include_lineage="yes"), _grant(task_id=""), _grant(grant_id=7),
           "not-an-object"]
    missing = _grant()
    del missing["authority_ref"]
    path = _grants(tmp_path, monkeypatch, *bad, missing, _grant(grant_id="ok"))
    assert [g["grant_id"] for g in pool_signal.load_pool_grants()] == ["ok"]
    assert pool_signal.load_pool_grants(str(path))[0]["authority_ref"] == "bb 20261121t065931z"


@pytest.mark.parametrize("raw", ["{not json", "", json.dumps([]),
                                 json.dumps({"schema": 2, "grants": [_grant()]}),
                                 json.dumps({"schema": True, "grants": [_grant()]}),
                                 json.dumps({"grants": [_grant()]}),
                                 json.dumps({"schema": 1, "grants": {"g-1": _grant()}})],
                         ids=["not-json", "empty", "list", "schema-2", "schema-bool",
                              "no-schema", "grants-object"])
def test_corrupt_or_unknown_schema_file_is_no_grants(tmp_path, monkeypatch, raw):
    _grants(tmp_path, monkeypatch, raw=raw)
    assert pool_signal.load_pool_grants() == []


def test_missing_file_is_no_grants(tmp_path, monkeypatch):
    monkeypatch.setenv(pool_signal.POOL_GRANTS_ENV, str(tmp_path / "absent.json"))
    assert pool_signal.load_pool_grants() == []


def test_record_use_stops_at_the_cap(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    grant = _grant(grant_id="g-2", max_dispatches=2)
    assert queue.record_pool_grant_use("a", grant) == 1
    assert queue.record_pool_grant_use("b", grant) == 2
    assert queue.record_pool_grant_use("c", grant) is None
    assert queue.count_pool_grant_uses("g-2") == 2
    assert queue.count_pool_grant_uses("other") == 0


# ── gate ──────────────────────────────────────────────────────────────────

def test_matching_grant_under_hold_dispatches_once_and_records_use(
        tmp_path, monkeypatch, notices):
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _grant())
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _impl(queue, ROOT)
    other = _impl(queue, "impl-ungranted")
    with TestClient(app):
        assert _wait(lambda: dispatched == [ROOT]
                     and queue.get_task_status(other) == "waiting_pool")
        time.sleep(0.3)
    assert dispatched == [ROOT]   # the ungranted row on the same crew stays parked
    used = _used(queue, ROOT)
    assert len(used) == 1
    assert {k: used[0][k] for k in ("grant_id", "authority_ref", "pool", "task_id",
                                    "used", "max")} == {
        "grant_id": "g-1", "authority_ref": "bb 20261121t065931z", "pool": "claude",
        "task_id": ROOT, "used": 1, "max": 1}
    assert _events(queue, ROOT, "pool_hold_parked") == []


def test_cap_reached_next_round_parks(tmp_path, monkeypatch, notices):
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _grant(include_lineage=True, max_dispatches=1))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _impl(queue, ROOT)
    with TestClient(app):
        assert _wait(lambda: dispatched == [ROOT])
        _fix(queue)
        assert _wait(lambda: queue.get_task_status(FIX) == "waiting_pool")
        time.sleep(0.2)
    assert dispatched == [ROOT]
    assert queue.count_pool_grant_uses("g-1") == 1
    assert _used(queue, FIX) == []


def test_expired_grant_parks(tmp_path, monkeypatch, notices):
    _parks(tmp_path, monkeypatch, _grant(expires_at=time.time() - 1))


def test_project_mismatch_parks(tmp_path, monkeypatch, notices):
    """Row payload project=athena on a non-Athena server: a grant for athena
    never matches, because only the server identity counts."""
    _parks(tmp_path, monkeypatch, _grant(project="athena"), project="athena")


def test_pool_mismatch_parks(tmp_path, monkeypatch, notices):
    _parks(tmp_path, monkeypatch, _grant(pool="codex"))


def test_task_mismatch_parks(tmp_path, monkeypatch, notices):
    _parks(tmp_path, monkeypatch, _grant(task_id="impl-someone-else"))


@pytest.mark.parametrize("raw", ["{not json",
                                 json.dumps({"schema": 2, "grants": [_grant()]})],
                         ids=["corrupt", "schema-2"])
def test_corrupt_or_wrong_schema_parks(tmp_path, monkeypatch, notices, raw):
    _parks(tmp_path, monkeypatch, raw=raw)


@pytest.mark.parametrize("authority", ["missing", "", "   "])
def test_missing_or_empty_authority_ref_parks(tmp_path, monkeypatch, notices, authority):
    grant = _grant(authority_ref=authority)
    if authority == "missing":
        del grant["authority_ref"]
    _parks(tmp_path, monkeypatch, grant)


@pytest.mark.parametrize("include_lineage", [True, False])
def test_include_lineage_covers_the_fix_round(tmp_path, monkeypatch, notices,
                                              include_lineage):
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _grant(include_lineage=include_lineage))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _fix(queue)
    with TestClient(app):
        if include_lineage:
            assert _wait(lambda: dispatched == [FIX])
        else:
            assert _wait(lambda: queue.get_task_status(FIX) == "waiting_pool")
        time.sleep(0.2)
    assert dispatched == ([FIX] if include_lineage else [])
    assert len(_used(queue, FIX)) == (1 if include_lineage else 0)


def test_parked_row_resumes_when_a_grant_appears(tmp_path, monkeypatch, notices):
    _hold(tmp_path, monkeypatch)
    path = _grants(tmp_path, monkeypatch, raw=json.dumps({"schema": 1, "grants": []}))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _impl(queue, ROOT)
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status(ROOT) == "waiting_pool")
        time.sleep(0.2)
        assert dispatched == []
        path.write_text(json.dumps({"schema": 1, "grants": [_grant()]}))
        assert _wait(lambda: dispatched == [ROOT])
        time.sleep(0.3)
    assert dispatched == [ROOT]
    resumed = _events(queue, ROOT, "pool_hold_resumed")
    assert len(resumed) == 1 and "g-1" in resumed[0]["reason"]
    assert len(_used(queue, ROOT)) == 1


def test_tick_sweep_spends_no_use(tmp_path, monkeypatch, notices):
    """The tick sweep leaves a granted pending row pending without spending a
    use; only the dispatcher's spawn records ``pool_grant_used``."""
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _grant(include_lineage=True))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    _fix(queue)
    with TestClient(app):
        out = app.state.apply_pool_signal()
    assert out["parked"] == [] and queue.get_task_status(FIX) == "pending"
    assert dispatched == []
    assert queue.count_pool_grant_uses("g-1") == 0


# ── review-impl-1047-r0 P1: a grant is an exception to a verified HOLD ─────

def _break_signal(tmp_path, monkeypatch, case):
    if case == "missing":
        _signal(tmp_path, monkeypatch, missing=True)
    elif case == "stale":
        _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "hold", "codex": "open"},
                                                     age=61 * 60))
    elif case == "malformed":
        _signal(tmp_path, monkeypatch, raw="{not json")
    elif case == "future":
        _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "hold", "codex": "open"},
                                                     age=-10 * 60))
    else:   # invalid admissions_effective: a synthesized HOLD, not Quota's verdict
        _signal(tmp_path, monkeypatch, raw=_eff_body({"claude": "weird", "codex": "open"}))


SIGNAL_BREAKS = ["missing", "stale", "malformed", "future", "invalid-effective"]


@pytest.mark.parametrize("case", SIGNAL_BREAKS)
def test_grant_never_bypasses_unknown_or_invalid_signal(tmp_path, monkeypatch, notices,
                                                        case):
    _break_signal(tmp_path, monkeypatch, case)
    _grants(tmp_path, monkeypatch, _grant(max_dispatches=5))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _impl(queue, ROOT)
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status(ROOT) == "waiting_pool")
        time.sleep(0.3)
    assert dispatched == []
    assert _used(queue, ROOT) == []
    assert _events(queue, ROOT, "pool_hold_resumed") == []


@pytest.mark.parametrize("case", SIGNAL_BREAKS)
def test_sweep_does_not_resume_on_unknown_or_invalid_signal(tmp_path, monkeypatch, notices,
                                                            case):
    _break_signal(tmp_path, monkeypatch, case)
    _grants(tmp_path, monkeypatch, _grant(max_dispatches=5))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")
    _impl(queue, ROOT)
    assert queue.park_pool_hold(ROOT, reason="hold")
    with TestClient(app):
        out = app.state.apply_pool_signal()
    assert out["resumed"] == [] and queue.get_task_status(ROOT) == "waiting_pool"
    # A granted pending row is parked too, as with no grant.
    pending = _impl(queue, "impl-1047-pending")
    _grants(tmp_path, monkeypatch, _grant(task_id=pending, max_dispatches=5))
    with TestClient(app):
        out = app.state.apply_pool_signal()
    assert pending in out["parked"]
    assert dispatched == [] and queue.count_pool_grant_uses("g-1") == 0


# ── #1506: issue-scoped grants ────────────────────────────────────────────

REPO = "truhojunbot-tech/agent_crew"


def _issue_grant(**over):
    """No row fields: only ``issues`` names what the grant covers."""
    grant = _grant(issues=[f"{REPO}#1495"], max_dispatches=2)
    del grant["task_id"], grant["include_lineage"]
    grant.update(over)
    return grant


def _issue_row(queue, task_id, **ctx):
    queue.enqueue(TaskRequest(task_id, "implement", "work", branch="main",
                              project="agent_crew", context={"risk_tier": 1, **ctx}))
    return task_id


def test_issue_grant_admits_lineages_of_the_issue_until_the_cap(
        tmp_path, monkeypatch, notices):
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _issue_grant())
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    with TestClient(app):
        _issue_row(queue, "impl-1495-a", repo=REPO, issue=1495)
        assert _wait(lambda: dispatched == ["impl-1495-a"])
        _issue_row(queue, "impl-1495-b", repo=REPO.upper(), issue_number=1495)
        assert _wait(lambda: dispatched == ["impl-1495-a", "impl-1495-b"])
        _issue_row(queue, "impl-1495-c", repo=REPO, issue=1495)
        assert _wait(lambda: queue.get_task_status("impl-1495-c") == "waiting_pool")
        time.sleep(0.2)
    assert dispatched == ["impl-1495-a", "impl-1495-b"]
    assert queue.count_pool_grant_uses("g-1") == 2


@pytest.mark.parametrize("scope", ["issue", "exact"])
def test_expiry_while_waiting_for_spend_lock_parks_without_dispatch(
        tmp_path, monkeypatch, notices, scope):
    _hold(tmp_path, monkeypatch)
    grant = _issue_grant() if scope == "issue" else _grant()
    grant["expires_at"] = time.time() + 60
    _grants(tmp_path, monkeypatch, grant)
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    clock = Mock(wraps=time)
    monkeypatch.setattr(pool_signal, "time", clock)
    monkeypatch.setattr("agent_crew.queue.time", clock)

    # Take the writer only after the gate has matched ROOT. Trace the real
    # spend's BEGIN so the clock advances after any pre-lock time sample.
    holder = queue._connect()
    attempted = Event()
    record = TaskQueue.record_pool_grant_use

    def trace(sql):
        if sql == "BEGIN IMMEDIATE":
            attempted.set()

    def traced_connect():
        conn = queue._connect()
        conn.set_trace_callback(trace)
        return conn

    def delayed_spend(self, task_id, matched):
        if task_id != ROOT:
            return record(self, task_id, matched)
        holder.execute("BEGIN IMMEDIATE")
        with patch.object(self, "_connect", traced_connect):
            return record(self, task_id, matched)

    monkeypatch.setattr(TaskQueue, "record_pool_grant_use", delayed_spend)
    with TestClient(app):
        try:
            if scope == "issue":
                _issue_row(queue, "first", repo=REPO, issue=1495)
                assert _wait(lambda: dispatched == ["first"])
            _issue_row(queue, ROOT, repo=REPO, issue=1495)
            assert attempted.wait(timeout=5)
            clock.time.return_value = grant["expires_at"] + (1 if scope == "issue" else 0)
        finally:
            holder.close()
        assert _wait(lambda: ROOT in dispatched or queue.get_task_status(ROOT) == "waiting_pool")
    assert _used(queue, ROOT) == []
    assert ROOT not in dispatched
    assert queue.get_task_status(ROOT) == "waiting_pool"
    assert queue.count_pool_grant_uses("g-1") == (1 if scope == "issue" else 0)


def test_concurrent_lineages_cannot_both_spend_last_slot(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    grant = _issue_grant()
    assert queue.record_pool_grant_use("first", grant) == 1
    ready = Barrier(2)

    def spend(task_id):
        ready.wait(timeout=5)
        return queue.record_pool_grant_use(task_id, grant)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(spend, ["second", "third"]))
    assert results.count(2) == results.count(None) == 1
    assert queue.count_pool_grant_uses("g-1") == 2


@pytest.mark.parametrize("over, ctx", [
    ({}, {"repo": "truhojunbot-tech/athena", "issue": 1495}),
    ({}, {"repo": REPO, "issue": 149}),
    ({}, {"repo": REPO}),
    ({}, {"issue": 1495}),
    ({}, {}),
    ({"expires_at": 1.0}, {"repo": REPO, "issue": 1495}),
    ({"max_dispatches": 0}, {"repo": REPO, "issue": 1495}),
    ({"project": "athena"}, {"repo": REPO, "issue": 1495}),
    ({"pool": "codex"}, {"repo": REPO, "issue": 1495}),
], ids=["other-repo", "other-issue", "no-issue", "no-repo", "no-context",
        "expired", "exhausted", "project", "pool"])
def test_issue_grant_mismatch_parks(tmp_path, monkeypatch, notices, over, ctx):
    _hold(tmp_path, monkeypatch)
    _grants(tmp_path, monkeypatch, _issue_grant(**over))
    app, queue, dispatched = _app(tmp_path, monkeypatch, CLAUDE_IMPL)
    _issue_row(queue, "impl-x", **ctx)
    with TestClient(app):
        assert _wait(lambda: queue.get_task_status("impl-x") == "waiting_pool")
        time.sleep(0.2)
    assert dispatched == []
    assert queue.count_pool_grant_uses("g-1") == 0


def test_malformed_issues_reject_only_that_entry(tmp_path, monkeypatch):
    bad = [_issue_grant(issues=value) for value in (
        f"{REPO}#1495", None, [], [""], [REPO], [f"{REPO}#"], ["#1495"], [1495],
        [f"{REPO}#1495", ""])]
    bad += [_issue_grant(task_id=""), _issue_grant(include_lineage="yes"),
            _grant(issues="x")]
    _grants(tmp_path, monkeypatch, *bad, _issue_grant(grant_id="issue"),
            _grant(grant_id="both", issues=[f"{REPO}#1495"]), _grant(grant_id="row"))
    grants = pool_signal.load_pool_grants()
    assert [g["grant_id"] for g in grants] == ["issue", "both", "row"]


def test_grant_with_task_id_and_issues_matches_either():
    grant = pool_signal._valid_grant(_grant(issues=[f"{REPO}#1495"]))

    def match(task_id, ref=None):
        return pool_signal.match_pool_grant(
            [grant], project="agent_crew", pool="claude", task_id=task_id,
            lineage_root=None, uses=lambda _g: 0, issue_ref=ref)

    assert match(ROOT) is grant
    assert match("other", f"{REPO}#1495") is grant
    assert match("other") is None
