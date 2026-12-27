"""PR #1198 integration review (A01 + A05 v6): two P1 regressions.

1. The publication fence (pin.condition / registry._lock / _authority_lock)
   must not be held across the final SQLite/filesystem rejoin.
2. A timeout head is verified only by A01's identity and family proof, never
   by a rowid-only effectiveness check of the captured payload.
"""
import asyncio
import json
import sqlite3
import threading
import time

import pytest

from agent_crew.memory_hybrid import HybridMemoryStorage, retrieve_ranked_bounded
from agent_crew.memory_runtime import MemoryRecord, MemoryScope
from agent_crew.memory_vectors import registry_for

from tests.unit.test_issue_741_v6 import publish, seed, store


def test_paused_rejoin_does_not_hold_publication_fence(tmp_path):
    s = store(tmp_path/'m.db')
    try:
        seed(s); publish(s)
        s.put(MemoryRecord('episodic', 'third', {'text': 'semantic needle third many words'},
                           MemoryScope(project='p')))
        publish(s)
        assert s.retrieve_ranked(MemoryScope(project='p'), 'needle', 'test', 1, 1500)['mode'] == 'hybrid'
        entered, release = threading.Event(), threading.Event()
        original = s._rejoin_authority
        calls = []
        def paused(*args):
            calls.append(1)
            if len(calls) == 1:
                entered.set()
                assert release.wait(3)
            return original(*args)
        s._rejoin_authority = paused
        out = []
        worker = threading.Thread(target=lambda: out.append(s._retrieve_ranked_once(
            MemoryScope(project='p'), 'needle', 'test', 1, 1500, 5.0)))
        worker.start()
        try:
            assert entered.wait(3)
            conflicted = threading.Event()
            def conflict():
                registry_for(s.embedder).observe([1]*384)
                conflicted.set()
            threading.Thread(target=conflict, daemon=True).start()
            # The conflict transition must not wait for the stalled rejoin.
            assert conflicted.wait(1), 'registry conflict blocked behind the final rejoin'
        finally:
            release.set()
            worker.join(5)
        result = out[0]
        assert result['mode'] != 'hybrid' and not result['vector_used']
        assert result['vector_unavailable'] == 'registry_conflict'
        assert result['middle'][0]['key'] == 'lexical'
    finally:
        s.close()


def _mutate(path, mutation):
    with sqlite3.connect(path) as db:
        if mutation == 'value':
            db.execute("UPDATE adr001_memory SET value=? WHERE key='owner_principle:one'",
                       (json.dumps({'text': 'altered'}),))
        elif mutation == 'incarnation':
            db.execute("UPDATE adr001_memory SET incarnation=COALESCE(incarnation,'')||'-x' "
                       "WHERE key='owner_principle:one'")
        else:
            # A second effective member of the same logical family (key@vN).
            cols = [r[1] for r in db.execute('PRAGMA table_info(adr001_memory)') if r[1] != 'key']
            listed = ','.join(cols)
            db.execute(f"INSERT INTO adr001_memory(key,{listed}) SELECT key||'@v2-'||printf('%032x', 0),{listed} "
                       "FROM adr001_memory WHERE key='owner_principle:one'")


def _seed(path):
    s = HybridMemoryStorage(path, embedder=None)
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'},
                       MemoryScope(project='p')))
    return s


def _stall_candidates(monkeypatch, path, mutation):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = HybridMemoryStorage._candidates
    def blocked(self, *args):
        entered.set()
        _mutate(path, mutation)
        assert release.wait(3)
        try:
            return original(self, *args)
        finally:
            finished.set()
    monkeypatch.setattr(HybridMemoryStorage, '_candidates', blocked)
    return entered, release, finished


def _assert_not_served_verified(result):
    assert result['head'] == [] and result['head_verification'] == 'unverified'


MUTATIONS = ['value', 'incarnation', 'competing']


@pytest.mark.parametrize('mutation', MUTATIONS)
def test_storage_timeout_head_altered_before_publish_is_unverified(tmp_path, monkeypatch, mutation):
    path = str(tmp_path/'m.db')
    s = _seed(path)
    entered, release, finished = _stall_candidates(monkeypatch, path, mutation)
    state = {}
    try:
        started = time.perf_counter()
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 1, 1500,
                                   response_state=state)
        assert time.perf_counter()-started < .300
        assert entered.is_set() and result['mode'] == 'fallback'
        _assert_not_served_verified(result)
        assert 'head_fallback' not in state
    finally:
        release.set()
        assert finished.wait(3)
        s.close()


@pytest.mark.parametrize('mutation', MUTATIONS)
def test_dispatch_seam_timeout_head_altered_is_unverified(tmp_path, monkeypatch, mutation):
    """retrieve_ranked_bounded is the call the dispatcher makes (server.py)."""
    path = str(tmp_path/'m.db')
    s = _seed(path)
    entered, release, finished = _stall_candidates(monkeypatch, path, mutation)
    try:
        result = asyncio.run(retrieve_ranked_bounded(
            s, MemoryScope(project='p'), 'signal', 'implementer', 1, 1500))
        assert entered.is_set() and result['mode'] == 'fallback'
        _assert_not_served_verified(result)
    finally:
        release.set()
        assert finished.wait(3)
        s.close()


@pytest.mark.parametrize('mutation', MUTATIONS)
def test_http_timeout_head_altered_is_unverified(tmp_path, monkeypatch, mutation):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    path = str(tmp_path/'m.db')
    _seed(path).close()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', path)
    monkeypatch.setattr('agent_crew.memory_hybrid.configured_embedder', lambda: None)
    entered, release, finished = _stall_candidates(monkeypatch, path, mutation)
    app = create_app(path+'.tasks', project='p', watchdog_disabled=True, anomaly_disabled=True)
    try:
        with TestClient(app) as client:
            result = client.post('/memory/retrieve_ranked', headers={'X-Agent-Crew-Project': 'p'},
                json={'scope': {'project': 'p'}, 'query': 'signal', 'k': 1,
                      'byte_budget': 1500}).json()
            assert entered.is_set() and result['mode'] == 'fallback'
            _assert_not_served_verified(result)
            release.set()
            assert finished.wait(3)
    finally:
        release.set()


def test_final_rejoin_timeout_never_keeps_head_verified(tmp_path):
    s = _seed(str(tmp_path/'m.db'))
    original = s._rejoin_authority
    def timing_out(rows, scope, deadline, cancel):
        raise TimeoutError('rejoin deadline')
    s._rejoin_authority = timing_out
    try:
        result = s._retrieve_ranked_once(MemoryScope(project='p'), 'signal', 'test', 1, 1500, .295)
        assert result['status'] == 'PARTIAL' and result['reason'] == 'deadline'
        assert result['head'] == [] and result['head_verification'] == 'unverified'
    finally:
        s._rejoin_authority = original
        s.close()
