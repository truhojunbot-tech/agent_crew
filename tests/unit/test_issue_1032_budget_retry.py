"""#741 v6 supersedes expanding retries: the serving deadline stays 300 ms."""
import sqlite3
from agent_crew.memory_hybrid import LATENCY_BUDGET_SECONDS

SLOW_ONCE = LATENCY_BUDGET_SECONDS + 0.05
ALWAYS_SLOW = 1.0

import threading
import time
import pytest
from agent_crew.memory_hybrid import HybridMemoryStorage
from agent_crew.memory_runtime import MemoryRecord, MemoryScope


@pytest.mark.parametrize('stage', ['_candidates','effective_rows','render_head'])
@pytest.mark.parametrize('with_marker', [False, True])
def test_slow_stage_returns_under_one_deadline_without_retry(tmp_path, stage, with_marker):
    s=HybridMemoryStorage(str(tmp_path/'m.db'),embedder=None)
    s.put(MemoryRecord('episodic','signal',{'text':'signal'},MemoryScope(project='p')))
    original=getattr(s,stage)
    entered, release, finished=threading.Event(),threading.Event(),threading.Event()
    calls=[]
    def blocked(*args,**kwargs):
        calls.append(1);entered.set()
        assert release.wait(3)
        try:
            return original(*args,**kwargs)
        finally:
            finished.set()
    setattr(s,stage,blocked)
    marker=threading.Event() if with_marker else None
    start=time.perf_counter()
    result=s.retrieve_ranked(MemoryScope(project='p'),'signal','test',1,1500,fallback_marker=marker)
    elapsed=time.perf_counter()-start
    assert entered.is_set()
    assert result['mode']=='fallback'
    assert result['vector_unavailable']=='not_serving_owner'
    assert elapsed<.300
    assert s.budget_retry_count==0 and s.fallback_count==1
    release.set();assert finished.wait(3)
    assert result['mode']=='fallback' and s.last_retrieval_mode=='fallback'
    s.close()


@pytest.mark.parametrize('superseded', [False, True])
def test_timeout_retains_only_revalidated_authority_head(tmp_path, superseded):
    s = HybridMemoryStorage(str(tmp_path/'m.db'), embedder=None)
    scope = MemoryScope(project='p')
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, scope))
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = s._candidates
    def blocked(*args):
        entered.set()
        if superseded:
            import sqlite3
            with sqlite3.connect(s.path) as db:
                db.execute("UPDATE adr001_memory SET superseded_by='new'")
        assert release.wait(3)
        try:
            return original(*args)
        finally:
            finished.set()
    s._candidates = blocked
    state = {}
    try:
        started = time.perf_counter()
        result = s.retrieve_ranked(scope, 'signal', 'test', 1, 1500, response_state=state)
        assert time.perf_counter()-started < .300
        assert entered.is_set() and result['mode'] == 'fallback'
        assert [r['key'] for r in result['head']] == ([] if superseded else ['owner_principle:one'])
        assert result['head_verification'] == 'verified'
    finally:
        release.set()
        assert finished.wait(3)
        s.close()


@pytest.mark.parametrize('superseded', [False, True])
@pytest.mark.parametrize('outer_timeout', [False, True])
def test_http_timeout_preserves_verified_head(tmp_path, monkeypatch, superseded, outer_timeout):
    import json
    import sqlite3
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    path = str(tmp_path/'m.db')
    s = HybridMemoryStorage(path, embedder=None)
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, MemoryScope(project='p')))
    s.close()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', path)
    monkeypatch.setattr('agent_crew.memory_hybrid.configured_embedder', lambda: None)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    wrapper_done = threading.Event()
    original = HybridMemoryStorage._candidates
    def blocked(self, *args):
        entered.set()
        if superseded:
            with sqlite3.connect(path) as db:
                db.execute("UPDATE adr001_memory SET superseded_by='new'")
        assert release.wait(3)
        try:
            return original(self, *args)
        finally:
            finished.set()
    monkeypatch.setattr(HybridMemoryStorage, '_candidates', blocked)
    retrieve = HybridMemoryStorage.retrieve_ranked
    snapshots = []
    def delayed_return(self, *args, **kwargs):
        result = retrieve(self, *args, **kwargs)
        snapshots.append(kwargs['response_state']['head_fallback'])
        if outer_timeout:
            assert release.wait(3)
        wrapper_done.set()
        return result
    monkeypatch.setattr(HybridMemoryStorage, 'retrieve_ranked', delayed_return)
    app = create_app(path+'.tasks', project='p', watchdog_disabled=True, anomaly_disabled=True)
    try:
        with TestClient(app) as client:
            result = client.post('/memory/retrieve_ranked', headers={'X-Agent-Crew-Project':'p'},
                json={'scope':{'project':'p'}, 'query':'signal', 'k':1, 'byte_budget':1500}).json()
            assert entered.is_set() and result['mode'] == 'fallback'
            assert [r['key'] for r in result['head']] == ([] if superseded else ['owner_principle:one'])
            assert result['head_verification'] == 'verified'
            assert result['latency_ms'] <= 300
            assert isinstance(snapshots[0], bytes)
            assert json.loads(snapshots[0])[0] == result['head']
            release.set()
            assert finished.wait(3) and wrapper_done.wait(3)
    finally:
        release.set()


def test_timeout_head_validation_late_result_is_unverified(tmp_path):
    s = HybridMemoryStorage(str(tmp_path/'m.db'), embedder=None)
    scope = MemoryScope(project='p')
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text':'standing'}, scope))
    candidates_entered, validation_entered, release = [threading.Event() for _ in range(3)]
    original_candidates, original_effective = s._candidates, s.effective_rows
    def candidates(*args):
        candidates_entered.set()
        assert release.wait(3)
        return original_candidates(*args)
    def effective(*args, **kwargs):
        validation_entered.set()
        assert release.wait(3)
        return original_effective(*args, **kwargs)
    s._candidates, s.effective_rows = candidates, effective
    state = {}
    try:
        start = time.perf_counter()
        result = s.retrieve_ranked(scope, 'standing', 'test', 1, 1500, response_state=state)
        assert time.perf_counter()-start < .300
        assert candidates_entered.is_set() and validation_entered.is_set()
        assert result['head'] == [] and result['head_verification'] == 'unverified'
        assert 'head_fallback' not in state
    finally:
        release.set()
        s.close()


# Review c7585463897: the head is verified only by a successful final head
# rejoin, never by the worker having completed.
def _seed(path, middle=False):
    s = HybridMemoryStorage(path, embedder=None)
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, MemoryScope(project='p')))
    if middle:
        s.put(MemoryRecord('episodic', 'note:signal', {'text': 'signal'}, MemoryScope(project='p')))
    return s


def _failing_rejoin(original, target, calls):
    """Fail only the final head rejoin ('head') or only the middle one ('middle')."""
    import sqlite3
    def effective(self, rows, scope, **kwargs):
        is_head = any(r['key'] == 'owner_principle:one' for r in rows)
        calls.append(('head' if is_head else 'middle', 'deadline' in kwargs, time.perf_counter()))
        if rows and 'deadline' not in kwargs and (target == 'head') == is_head:
            raise sqlite3.OperationalError('injected rejoin failure')
        return original(self, rows, scope, **kwargs)
    return effective


@pytest.mark.parametrize('outer_timeout', [False, True])
def test_http_failed_final_head_rejoin_is_never_verified(tmp_path, monkeypatch, outer_timeout):
    import json
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    path = str(tmp_path/'m.db')
    _seed(path).close()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', path)
    monkeypatch.setattr('agent_crew.memory_hybrid.configured_embedder', lambda: None)
    calls = []
    monkeypatch.setattr(HybridMemoryStorage, 'effective_rows',
                        _failing_rejoin(HybridMemoryStorage.effective_rows, 'head', calls))
    release, wrapper_done = threading.Event(), threading.Event()
    retrieve = HybridMemoryStorage.retrieve_ranked
    snapshots, completed_at = [], []
    def delayed_return(self, *args, **kwargs):
        result = retrieve(self, *args, **kwargs)
        snapshots.append(kwargs['response_state']['head_fallback'])
        completed_at.append(time.perf_counter())
        if outer_timeout:
            assert release.wait(3)
        wrapper_done.set()
        return result
    monkeypatch.setattr(HybridMemoryStorage, 'retrieve_ranked', delayed_return)
    app = create_app(path+'.tasks', project='p', watchdog_disabled=True, anomaly_disabled=True)
    try:
        with TestClient(app) as client:
            result = client.post('/memory/retrieve_ranked', headers={'X-Agent-Crew-Project':'p'},
                json={'scope':{'project':'p'}, 'query':'signal', 'k':1, 'byte_budget':1500}).json()
            # The worker completed fast; its failed rejoin is what got published.
            assert any(kind == 'head' and not bounded for kind, bounded, _ in calls)
            assert json.loads(snapshots[0])[:2] == [[], 'unverified']
            assert result['head'] == [] and result['head_verification'] == 'unverified'
            assert result['mode'] == 'fallback'
            if outer_timeout:
                assert result['latency_ms'] == 300.0
            release.set()
            assert wrapper_done.wait(3)
            # No SQLite rejoin was started after the worker had completed.
            assert all(at <= completed_at[0] for *_, at in calls)
    finally:
        release.set()


def test_storage_failed_final_head_rejoin_is_unverified(tmp_path, monkeypatch):
    import json
    s = _seed(str(tmp_path/'m.db'))
    calls = []
    monkeypatch.setattr(HybridMemoryStorage, 'effective_rows',
                        _failing_rejoin(HybridMemoryStorage.effective_rows, 'head', calls))
    state = {}
    try:
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 1, 1500,
                                   response_state=state)
        assert ('head', False) in [c[:2] for c in calls]
        assert result['head'] == [] and result['head_verification'] == 'unverified'
        assert result['mode'] == 'fallback'
        assert json.loads(state['head_fallback'])[:2] == [[], 'unverified']
    finally:
        s.close()


def test_storage_verified_nonempty_head(tmp_path):
    import json
    s = _seed(str(tmp_path/'m.db'))
    state = {}
    try:
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 1, 1500,
                                   response_state=state)
        assert [r['key'] for r in result['head']] == ['owner_principle:one']
        assert result['head_verification'] == 'verified'
        rows, verification, _ = json.loads(state['head_fallback'])
        assert [r['key'] for r in rows] == ['owner_principle:one'] and verification == 'verified'
    finally:
        s.close()


def test_storage_head_superseded_before_rejoin_is_verified_empty(tmp_path):
    import json
    import sqlite3
    s = _seed(str(tmp_path/'m.db'))
    original = s._candidates
    def superseding(*args):
        with sqlite3.connect(s.path) as db:
            db.execute("UPDATE adr001_memory SET superseded_by='new'")
        return original(*args)
    s._candidates = superseding
    state = {}
    try:
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 1, 1500,
                                   response_state=state)
        assert result['head'] == [] and result['head_verification'] == 'verified'
        assert json.loads(state['head_fallback'])[:2] == [[], 'verified']
    finally:
        s.close()


def test_middle_only_rejoin_failure_keeps_verified_head(tmp_path, monkeypatch):
    s = _seed(str(tmp_path/'m.db'), middle=True)
    calls = []
    monkeypatch.setattr(HybridMemoryStorage, 'effective_rows',
                        _failing_rejoin(HybridMemoryStorage.effective_rows, 'middle', calls))
    try:
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 5, 1500)
        assert ('middle', False) in [c[:2] for c in calls]
        assert [r['key'] for r in result['head']] == ['owner_principle:one']
        assert result['head_verification'] == 'verified'
        assert result['middle'] == [] and result['mode'] == 'fallback'
    finally:
        s.close()


@pytest.fixture
def store(tmp_path):
    storage = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    storage.put(MemoryRecord("episodic", "signal:one", {"text": "signal"},
                             MemoryScope(project="alfred")))
    return storage


def query(store, **kwargs):
    return store.retrieve_ranked(MemoryScope(project="alfred"), "signal",
                                 "implementer", 20, 20000, **kwargs)


def slow_candidates(store, delays):
    """Replace the candidate lookup with one that sleeps per call, then delegates."""
    original = store._candidates
    calls = []

    def stub(db, scope, query=""):
        calls.append(time.perf_counter())
        time.sleep(delays[min(len(calls), len(delays)) - 1])
        return original(db, scope, query)

    store._candidates = stub
    return calls


def test_inprocess_combined_budget_needs_no_retry(store):
    calls = slow_candidates(store, [SLOW_ONCE, 0.0])
    result = query(store)
    assert result["mode"] == "fallback"
    assert [row["key"] for row in result["middle"]] == []
    assert len(calls) == 1
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0
    assert store.last_retrieval_mode == "fallback"


def test_inprocess_deadline_exhaustion_is_partial(store):
    calls = slow_candidates(store, [ALWAYS_SLOW])
    result = query(store)
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0
    assert store.last_retrieval_mode == "fallback"


def test_non_timeout_error_is_never_retried(store):
    calls = []

    def broken(db, scope, query=""):
        calls.append(1)
        raise sqlite3.OperationalError("database is locked")

    store._candidates = broken
    result = query(store)
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0


def test_budget_exceeded_at_final_rejoin_is_partial(store):
    original = store._rejoin_authority
    calls = []
    def slow_rejoin(*args):
        calls.append(1)
        time.sleep(ALWAYS_SLOW)
        return original(*args)
    store._rejoin_authority = slow_rejoin
    result = query(store)
    assert result["status"] == "PARTIAL"
    assert result["head"] == result["middle"] == []
    assert len(calls) == 1


def test_no_retry_once_the_caller_already_served_a_fallback(store):
    """A dispatcher that timed out at 300 ms has already answered; do not spend a retry."""
    calls = slow_candidates(store, [SLOW_ONCE])
    marker = threading.Event()
    marker.set()
    result = query(store, fallback_marker=marker)
    assert result["mode"] == "fallback"
    assert len(calls) == 0
    assert store.fallback_count == 0  # the caller's fallback is the one counted
    assert getattr(store, "budget_retry_count", 0) == 0


def test_marker_set_during_the_first_attempt_is_not_retried(store):
    """Review of PR #1074: the server's 300 ms ``wait_for`` fires while the
    worker's first attempt is still inside a 350 ms candidate read. The
    timeout handler records the counted fallback and sets the marker; the
    worker must not spend a second 600 ms pass on a result nobody reads."""
    marker = threading.Event()
    original = store._candidates
    calls = []

    def stub(db, scope, query=""):
        calls.append(1)
        time.sleep(SLOW_ONCE)
        store._record_fallback(marker)  # what _ranked_timeout_response does at 300 ms
        return original(db, scope, query)

    store._candidates = stub
    result = query(store, fallback_marker=marker)
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert store.fallback_count == 1  # the caller's count; the worker adds none
    assert getattr(store, "budget_retry_count", 0) == 0


def test_deadline_bound_caller_gets_no_retry_before_its_marker_is_set(store):
    """The marker is set from the caller's event loop, which under load may run
    after the worker reaches the retry boundary. A caller that passed a marker
    is deadline-bound regardless, so the retry is off for it, not merely
    suppressed once the marker happens to be visible."""
    calls = slow_candidates(store, [SLOW_ONCE, 0.0])
    marker = threading.Event()
    result = query(store, fallback_marker=marker)
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert marker.is_set()
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0


def test_latency_ms_is_end_to_end(store):
    """A slow read returns within one deadline; elapsed time covers the whole call."""
    slow_candidates(store, [SLOW_ONCE, 0.0])
    started = time.perf_counter()
    result = query(store)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert result["mode"] == "fallback"
    assert result["latency_ms"] == LATENCY_BUDGET_SECONDS * 1000
    assert result["attempt_latency_ms"] <= elapsed_ms < result["latency_ms"]
    assert elapsed_ms - result["attempt_latency_ms"] < 50
    assert result["attempt_latency_ms"] <= result["latency_ms"]


def test_latency_fields_agree_without_a_retry(store):
    result = query(store)
    assert result["mode"] == "lexical_only"
    assert result["attempt_latency_ms"] <= result["latency_ms"]
    assert result["latency_ms"] - result["attempt_latency_ms"] < 50


def test_hand_built_store_needs_no_new_attributes(tmp_path):
    """alfred/tools/decision_rule_gate.py builds the store with __new__ and sets
    only path/embedder/model_id/fallback_count/_fallback_lock."""
    seeded = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None)
    seeded.put(MemoryRecord("procedural", "rule:deploy", {"text": "deploy rule"},
                            MemoryScope(project="alfred", fleet="fleet")))
    store = HybridMemoryStorage.__new__(HybridMemoryStorage)
    store.path = seeded.path
    store.embedder = None
    store.model_id = ""
    store.fallback_count = 0
    store._fallback_lock = threading.Lock()
    slow_candidates(store, [SLOW_ONCE, 0.0])
    result = store.retrieve_ranked(MemoryScope(project="alfred", fleet="fleet"),
                                   "rule deploy", "coordinator", 96, 65536)
    assert result["mode"] == "fallback"
    assert result["middle"] == []
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0
