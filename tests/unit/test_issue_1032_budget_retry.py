"""#741 v6 supersedes expanding retries: the serving deadline stays 300 ms."""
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
