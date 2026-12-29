"""Deterministic ONNX-session fixtures exercising the production runtime path."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agent_crew.memory_hybrid import HybridMemoryStorage, StorageRole
from agent_crew.memory_runtime import MemoryRecord, MemoryScope
from agent_crew.memory_vectors import (OnnxMiniLMEmbedder, ProducerContract,
    registry_for, ServingLease, decode)


class Tokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[2 if 'semantic' in text or text == 'needle' else 1], attention_mask=[1])


class Session:
    dimension = 2
    def get_outputs(self):
        return [SimpleNamespace(shape=[None, None, 2])]
    def get_inputs(self):
        return [SimpleNamespace(name='input_ids'), SimpleNamespace(name='attention_mask')]
    def run(self, _, feeds):
        ids = feeds['input_ids']
        output = np.zeros((*ids.shape, self.dimension), dtype=np.float32)
        for i in range(len(ids)):
            output[i, :, 0 if ids[i, 0] == 1 else 1] = 1
        return [output]


def model():
    # Real runtime methods with deterministic session/tokenizer dependencies.
    e = object.__new__(OnnxMiniLMEmbedder)
    e.model_id = 'fixture'
    e.contract = ProducerContract('fixture', 'model-bytes', 'tokenizer-bytes')
    e.session, e.tokenizer, e.timings_ms = Session(), Tokenizer(), []
    return e


def store(path, role=StorageRole.SERVING, *, budget_clock=None):
    return HybridMemoryStorage(str(path), embedder=model(), role=role, budget_clock=budget_clock)


def seed(s):
    for key, text in [('lexical', 'needle needle lexical'), ('semantic', 'semantic needle')]:
        s.put(MemoryRecord('episodic', key, {'text': text}, MemoryScope(project='p')))


def response(s):
    return s.retrieve_ranked(MemoryScope(project='p'), 'needle', 'test', 1, 1500)


def publish(s):
    assert s.backfill_vectors()['status'] == 'OK'
    assert s.ingest_vectors()['status'] == 'OK'


def test_f1_live_conflict_warm_coverage_base_write(tmp_path):
    s = store(tmp_path/'m.db')
    try:
        seed(s); publish(s)
        assert s.vector_status()['finished']
        epoch = s.serving_model().epoch
        s.embedder.session.dimension = 384
        r = response(s)
        assert r['mode'] == 'lexical_only'
        assert r['vector_unavailable'] == 'registry_conflict'
        assert s.serving_model().epoch == epoch + 1
        assert s.vector_status()['covered'] is None
        s.embedder.session.dimension = 2
        s.embedder('again')
        assert s.serving_model().state == 'CONFLICT'
        count = len(s.embedder.timings_ms)
        seed(s)
        assert len(s.embedder.timings_ms) == count
    finally:
        s.close()


def test_f2_targets_and_missing_gloss(tmp_path):
    s = store(tmp_path/'m.db')
    try:
        s.put(MemoryRecord('authoritative','a',{'text':'원문','gloss_en':'English gloss'},MemoryScope(project='p')))
        s.put(MemoryRecord('checkpoint','c',{'text':'checkpoint'},MemoryScope(project='p')))
        assert s.vector_coverage()['total'] == 2
        publish(s)
        assert s.vector_coverage()['covered'] == 2
        with sqlite3.connect(s.path) as db:
            db.execute('DELETE FROM adr001_vec_gloss')
        assert s.vector_coverage()['missing'] == 1
    finally:
        s.close()


def test_f3_blob_rejection_and_symbolic(tmp_path):
    e = model()
    e.session.get_outputs = lambda: [SimpleNamespace(shape=[None,None,'D'])]
    registry = registry_for(e)
    assert registry.model.state == 'UNKNOWN'
    with pytest.raises(ValueError, match='STORED_BLOB'):
        registry.observe(np.ones(4,dtype=np.float32).tobytes())
    registry.observe([1,0,0,0]); assert registry.model.dimension == 4
    registry.observe([1]*384); assert registry.model.state == 'CONFLICT'
    registry.observe([1]*4); assert registry.model.state == 'CONFLICT'
    for value in (b'x', [0,0], [float('nan')], [float('inf')]):
        assert decode(value) is None


def test_f5_untrusted_and_mismatched_contract(tmp_path):
    from agent_crew.memory_vectors import EndpointEmbedder
    path = tmp_path/'m.db'
    s = store(path)
    try:
        seed(s)
        w = store(path, StorageRole.WORKER)
        w.embedder.contract = ProducerContract('fixture','model-bytes','other-tokenizer')
        assert w.backfill_vectors()['staged'] == 2
        assert s.ingest_vectors()['admitted'] == 0
        s.embedder = EndpointEmbedder('http://127.0.0.1:1', 'fixture')
        assert s.backfill_vectors()['status'] == 'ENDPOINT_UNPROVEN'
        assert response(s)['vector_unavailable'] == 'ENDPOINT_UNPROVEN'
        assert s.vector_coverage()['covered'] == 0
    finally:
        s.close()


def test_f6_commit_does_not_hold_registry_and_retains_staging(tmp_path,record_property):
    s = store(tmp_path/'m.db')
    try:
        seed(s); s.backfill_vectors()
        reached, release = threading.Event(), threading.Event()
        def commit(db):
            reached.set()
            assert release.wait(3)
            time.sleep(.3)
            db.commit()
        s._commit_vectors = commit
        results = []
        t = threading.Thread(target=lambda: results.append(s.ingest_vectors()))
        t.start(); assert reached.wait(3)
        start = time.perf_counter()
        s.embedder.session.dimension=384
        s.embedder('probe')
        elapsed = time.perf_counter()-start
        record_property("conflict_transition_ms",elapsed*1000)
        assert elapsed < .010
        assert response(s)['vector_unavailable'] == 'registry_conflict'
        release.set(); t.join(3); assert not t.is_alive()
        assert results[0]['status'] == 'fenced_after_commit'
        assert not s._admission
        with sqlite3.connect(s.path) as db:
            assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0] == 2
    finally:
        s.close()


def test_f7_masked_batch_equality():
    e = model()
    class Masked:
        def encode(self,text):
            return SimpleNamespace(ids=[1,2] if text == 'short' else [1,2,1],
                                   attention_mask=[1,0] if text == 'short' else [1,1,1])
    e.tokenizer = Masked()
    single = e.embed_kind('short','passage')
    batch = e.embed_many(['short','long'])
    np.testing.assert_allclose(single,batch[0],atol=1e-6)
    assert abs(np.linalg.norm(single)-1) < 1e-6
    e.session.run = lambda _, feeds: [np.ones((1,2))]
    with pytest.raises(ValueError, match='token-pooling'):
        e('short')


def test_f8_persistent_inode_and_close_pin(tmp_path):
    path=tmp_path/'m.db'
    first = ServingLease(path)
    inode = os.stat(first.path).st_ino
    with first.pin() as pin:
        assert pin
        t = threading.Thread(target=first.close); t.start()
        deadline = time.monotonic()+1
        while not first.closing and time.monotonic()<deadline:
            time.sleep(.001)
        other=ServingLease(path)
        assert not other.valid()
        assert t.is_alive()
        other.close()
    t.join(2); assert not t.is_alive()
    last=ServingLease(path)
    assert last.valid() and os.stat(last.path).st_ino == inode
    last.close()
    assert Path(last.path).exists()


def test_f9_atomic_capacity_expiry_and_base_write(tmp_path):
    s=store(tmp_path/'m.db',StorageRole.WORKER)
    seed(s); s.staging_row_cap=2
    assert s.backfill_vectors()['staged']==2
    assert s.backfill_vectors()['status']=='STAGING_FULL'
    with sqlite3.connect(s.path) as db:
        assert db.execute('SELECT count(*) FROM adr001_vec').fetchone()[0]==0
        db.execute('UPDATE adr001_vec_staging SET expires_at=0')
    result=s.backfill_vectors()
    assert result['staged']==2 and result['expired_purged']==2
    seed(s)
    assert s.missing_vector_count() is None


def child_reader(path, role, pipe):
    s=store(path,StorageRole(role))
    try:
        result=response(s)
        with s._vector_db() as db:
            candidates=s._candidates(db,MemoryScope(project='p'),'needle')
        direct,used=s._rank_middle(candidates,'needle')
        pipe.send((result, used, len(s.embedder.timings_ms),s.serving_model().state))
    finally:
        s.close(); pipe.close()


def test_f10_independent_known_nonowners_actual_selection(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s); publish(s)
        s.put(MemoryRecord('episodic','third',{'text':'semantic needle third many words'},MemoryScope(project='p')))
        publish(s)
        healthy=response(s)
        assert healthy['mode']=='hybrid'
        s.embedder.session.dimension=384
        s.embedder('probe')
        lexical=response(s)
        assert healthy['middle'][0]['key'] != lexical['middle'][0]['key']
        assert lexical['vector_unavailable']=='registry_conflict'
        for role in ('SERVING','WORKER'):
            ctx=mp.get_context('spawn'); parent,child=ctx.Pipe()
            p=ctx.Process(target=child_reader,args=(s.path,role,child)); p.start()
            assert parent.poll(10)
            result,used,calls,state=parent.recv()
            p.join(10); assert p.exitcode==0
            assert state=='KNOWN' and not used and calls==0
            assert result['vector_unavailable']=='not_serving_owner'
            assert [r['key'] for r in result['middle']]==[r['key'] for r in lexical['middle']]
            assert result['latency_ms']<300
    finally:
        s.close()


def test_f10_late_render_reselects_lexical(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s); publish(s)
        s.put(MemoryRecord('episodic','third',{'text':'semantic needle third many words'},MemoryScope(project='p')))
        publish(s)
        assert response(s)['middle'][0]['key']=='semantic'
        original=s.effective_rows
        def fence(rows, scope):
            registry_for(s.embedder).observe([1]*384)
            return original(rows,scope)
        s.effective_rows=fence
        r=response(s)
        assert r['mode']=='lexical_only' and r['vector_unavailable']=='registry_conflict'
        assert r['middle'][0]['key']=='lexical'
    finally:
        s.close()


def crash_owner(path, pipe, placement):
    s=store(path)
    def barrier():
        pipe.send('committed')
        pipe.recv()
    if placement=='fenced':
        def commit(db):
            s.embedder.session.dimension=384
            s.embedder('probe')
            db.commit()
        s._commit_vectors=commit
        s._after_fence=barrier
    elif placement=='before_check':
        s._after_materialize=barrier
    else:
        s._after_admission=barrier
    s.ingest_vectors()


@pytest.mark.parametrize('placement',['before_check','after_admission','fenced'])
def test_f11_kill_restart_empty_admission_idempotent(tmp_path,placement):
    path=tmp_path/'m.db'
    w=store(path,StorageRole.WORKER); seed(w); w.backfill_vectors()
    ctx=mp.get_context('spawn'); parent,child=ctx.Pipe()
    p=ctx.Process(target=crash_owner,args=(str(path),child,placement)); p.start()
    try:
        assert parent.poll(10) and parent.recv()=='committed'
        p.kill(); p.join(10); assert not p.is_alive()
        s=store(path)
        try:
            assert not s._admission
            assert s.vector_coverage()['covered']==0
            assert response(s)['mode']=='lexical_only'
            assert s.ingest_vectors()['admitted']==2
            assert s.vector_coverage()['covered']==2
            assert response(s)['mode']=='hybrid'
            assert s.ingest_vectors()['admitted']==0
            with sqlite3.connect(path) as db:
                assert db.execute('SELECT count(*) FROM adr001_vec').fetchone()[0]==2
                assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0]==0
        finally:
            s.close()
    finally:
        if p.is_alive():
            p.kill(); p.join(10)


def test_f6_slow_inference_deadline_discards_late_result(tmp_path):
    from tests.unit.test_issue_1032_budget_retry import FakeBudgetClock

    # Only 5 ms separate the vector timeout and the outer fallback. Put both
    # waits and the slow inference on the same clock, independent of host load.
    clock = FakeBudgetClock()
    s = store(tmp_path / 'm.db', budget_clock=clock.seam)
    try:
        seed(s)
        publish(s)
        run = s.embedder.session.run
        completed = len(s.embedder.timings_ms)

        def slow_run(outputs, feeds):
            clock.sleep(.5)
            return run(outputs, feeds)

        s.embedder.session.run = slow_run
        started = clock.clock()
        r = response(s)
        assert 0 < clock.clock() - started < .300
        assert r['mode'] == 'lexical_only'
        assert r['vector_unavailable'] == 'VECTOR_BUDGET_EXCEEDED'
        assert len(s.embedder.timings_ms) == completed
        before = json.dumps(r, sort_keys=True)

        clock.advance(.5)
        clock.drain()
        assert len(s.embedder.timings_ms) == completed + 1
        assert json.dumps(r, sort_keys=True) == before
    finally:
        clock.close()
        s.close()


def test_f7_corrupt_current_cache_refuses_eval(tmp_path):
    from scripts.eval_embedding_models import preembed_vectors
    s=store(tmp_path/'m.db')
    try:
        seed(s);publish(s)
        with sqlite3.connect(s.path) as db:
            db.execute("UPDATE adr001_vec SET vec=x'00'")
        with pytest.raises(ValueError,match='corrupt'):
            preembed_vectors(s.path,s.embedder,s.model_id,storage=s)
    finally:
        s.close()


def process_stage(path, ready, start, pipe):
    w=store(path,StorageRole.WORKER)
    w.staging_row_cap=3
    ready.set()
    assert start.wait(5)
    pipe.send(w.backfill_vectors())
    pipe.close()


def test_f9_four_workers_serialize_retained_capacity(tmp_path):
    path=tmp_path/'m.db';w=store(path,StorageRole.WORKER);seed(w)
    ctx=mp.get_context('spawn');start=ctx.Event();children=[]
    for _ in range(4):
        ready=ctx.Event();parent,child=ctx.Pipe()
        p=ctx.Process(target=process_stage,args=(str(path),ready,start,child));p.start()
        children.append((p,ready,parent))
    try:
        for _,ready,_ in children:
            assert ready.wait(10)
        start.set()
        results=[]
        for p,_,pipe in children:
            assert pipe.poll(10);results.append(pipe.recv())
            p.join(10);assert p.exitcode==0
        assert sum(r['staged'] for r in results)==2
        assert all(r['status'] in ('OK','LOCKED','STAGING_FULL') for r in results)
        with sqlite3.connect(path) as db:
            assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0]==2
    finally:
        for p,_,_ in children:
            if p.is_alive():
                p.kill();p.join(5)


def factory_reader(path, pipe):
    from agent_crew.memory_hybrid import memory_storage_from_env
    from agent_crew.memory_runtime import HybridMemoryStorage as Reexport
    os.environ['AGENT_CREW_MEMORY_BACKEND']='hybrid'
    results=[]
    for s in (memory_storage_from_env(path,embedder=model()),Reexport(path,embedder=model())):
        results.append((response(s),s.role.value,len(s.embedder.timings_ms)))
        s.close()
    pipe.send(results);pipe.close()


def test_f10_fresh_factory_and_reexport_are_workers(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s);publish(s)
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
        p=ctx.Process(target=factory_reader,args=(s.path,child));p.start()
        try:
            assert parent.poll(10)
            for result,role,calls in parent.recv():
                assert result['mode']=='lexical_only' and result['vector_unavailable']=='not_serving_owner'
                assert role=='WORKER' and calls==0
            p.join(10);assert p.exitcode==0
        finally:
            if p.is_alive():
                p.kill();p.join(5)
    finally:
        s.close()


def http_reader(path, pipe):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    import agent_crew.memory_hybrid as hybrid
    os.environ['AGENT_CREW_MEMORY_BACKEND']='hybrid'
    os.environ['AGENT_CREW_MEMORY_DB']=path
    local=model()
    hybrid.configured_embedder=lambda: local
    with TestClient(create_app(path+'.tasks',project='p',watchdog_disabled=True)) as client:
        result=client.post('/memory/retrieve_ranked',headers={'X-Agent-Crew-Project':'p'},
                           json={'scope':{'project':'p'},'query':'needle','k':1,'byte_budget':1500})
        pipe.send((result.status_code,result.json(),len(local.timings_ms)))
    pipe.close()


def test_f10_fresh_http_server_cannot_use_other_owners_cache(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s);publish(s)
        s.embedder.session.dimension=384;s.embedder('probe')
        baseline=response(s)
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
        p=ctx.Process(target=http_reader,args=(s.path,child));p.start()
        try:
            assert parent.poll(20)
            status,result,calls=parent.recv()
            assert status==200 and result['mode']=='lexical_only'
            assert result['vector_unavailable']=='not_serving_owner' and calls==0
            assert [r['key'] for r in result['middle']]==[r['key'] for r in baseline['middle']]
            p.join(10);assert p.exitcode==0
        finally:
            if p.is_alive():
                p.kill();p.join(5)
    finally:
        s.close()


@pytest.mark.parametrize('mutation',['expired','deleted','changed','superseded','contract','corrupt','unknown','conflict','lock_loss'])
def test_f11_restart_refuses_stale_recovery(tmp_path,mutation):
    path=tmp_path/'m.db';s=store(path);seed(s);s.backfill_vectors()
    s._after_materialize=lambda: registry_for(s.embedder).observe([1]*384)
    assert s.ingest_vectors()['status']=='fenced_after_commit';s.close()
    with sqlite3.connect(path) as db:
        if mutation=='expired':
            db.execute('UPDATE adr001_vec_staging SET expires_at=0')
        elif mutation=='deleted':
            db.execute('DELETE FROM adr001_memory')
        elif mutation=='changed':
            db.execute("UPDATE adr001_memory SET value=?",(json.dumps({'text':'new'}),))
        elif mutation=='superseded':
            db.execute("UPDATE adr001_memory SET superseded_by='replacement'")
        elif mutation=='contract':
            db.execute("UPDATE adr001_vec_staging SET contract_id='different'")
        elif mutation=='corrupt':
            db.execute("UPDATE adr001_vec_staging SET primary_vec=x'00'")
    s=store(path)
    try:
        if mutation=='unknown':
            s.embedder=model();s.embedder.session.get_outputs=lambda:[]
        elif mutation=='conflict':
            s.embedder.session.dimension=384;s.embedder('probe')
        elif mutation=='lock_loss':
            os.rename(s._lease.path,s._lease.path+'.old')
            Path(s._lease.path).touch()
        result=s.ingest_vectors()
        assert result['admitted']==0 and not s._admission
        assert response(s)['mode']!='hybrid'
        assert s.vector_coverage()['covered'] in (None,0)
    finally:
        s.close()


def stopped_owner(path, pipe):
    lease=ServingLease(path)
    pipe.send((lease.valid(),os.stat(lease.path).st_ino))
    pipe.recv()
    lease.close()


def test_f8_sigstop_no_reclaim_sigkill_same_inode_and_fork(tmp_path):
    import signal
    path=tmp_path/'m.db';ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
    p=ctx.Process(target=stopped_owner,args=(str(path),child));p.start()
    try:
        assert parent.poll(10);valid,inode=parent.recv();assert valid
        os.kill(p.pid,signal.SIGSTOP)
        time.sleep(.1)
        contender=ServingLease(path)
        assert not contender.valid();contender.close()
        assert os.stat(str(path)+'.ingest_owner.lock').st_ino==inode
        os.kill(p.pid,signal.SIGCONT)
        p.kill();p.join(10);assert not p.is_alive()
        lease=ServingLease(path);assert lease.valid()
        assert os.stat(lease.path).st_ino==inode
        read,write=os.pipe()
        pid=os.fork()
        if pid==0:
            os.close(read)
            os.write(write,b'1' if lease.valid() or lease.fd is not None else b'0')
            os.close(write);os._exit(0)
        os.close(write)
        assert os.read(read,1)==b'0';os.close(read);os.waitpid(pid,0)
        assert lease.valid();lease.close()
    finally:
        if p.is_alive():
            p.kill();p.join(5)


def test_f8_inode_replacement_never_unlinked_by_close(tmp_path):
    s=store(tmp_path/'m.db')
    seed(s);publish(s)
    os.rename(s._lease.path,s._lease.path+'.held')
    Path(s._lease.path).touch();inode=os.stat(s._lease.path).st_ino
    assert response(s)['vector_unavailable']=='not_serving_owner'
    assert s.vector_coverage()['covered'] is None
    assert s.ingest_vectors()['status']=='not_serving_owner'
    s.close();assert os.stat(s._lease.path).st_ino==inode


def test_f9_ttl_byte_cap_and_physical_measurement(tmp_path,record_property):
    s=store(tmp_path/'m.db',StorageRole.WORKER);seed(s)
    first=s.backfill_vectors();assert first['staged']==2
    size=first['retained_bytes'];s.staging_byte_cap=size
    for _ in range(5):
        before=Path(s.path).stat().st_size
        assert s.backfill_vectors()['status']=='STAGING_FULL'
        with sqlite3.connect(s.path) as db:
            count,payload=db.execute('SELECT count(*),sum(payload_bytes) FROM adr001_vec_staging').fetchone()
            assert count==2 and payload==size
            db.execute('UPDATE adr001_vec_staging SET expires_at=0')
        result=s.backfill_vectors();assert result['staged']==2 and result['retained_bytes']==size
    record_property('retained_payload_bytes',size)
    record_property('sqlite_file_bytes',Path(s.path).stat().st_size)
    s.staging_byte_cap=1
    with sqlite3.connect(s.path) as db:
        db.execute('DELETE FROM adr001_vec_staging')
    assert s.backfill_vectors()['status']=='STAGING_FULL'


def http_owner(path, pipe):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    import agent_crew.memory_hybrid as hybrid
    os.environ['AGENT_CREW_MEMORY_BACKEND']='hybrid'
    os.environ['AGENT_CREW_MEMORY_DB']=path
    local=model();hybrid.configured_embedder=lambda:local
    instances=[];init=hybrid.HybridMemoryStorage.__init__
    def capture(self,*args,**kwargs):
        init(self,*args,**kwargs);instances.append(self)
    hybrid.HybridMemoryStorage.__init__=capture
    app=create_app(path+'.tasks',project='p',watchdog_disabled=True,anomaly_disabled=True)
    s=instances[-1]
    try:
        publish(s)
        # No lifespan needed: exercise the production HTTP route without maintenance races.
        client=TestClient(app)
        def post():
            return client.post('/memory/retrieve_ranked',headers={'X-Agent-Crew-Project':'p'},
                json={'scope':{'project':'p'},'query':'needle','k':2,'byte_budget':4500}).json()
        healthy=post()
        s.refresh_vector_status()
        assert client.get('/health').json()['hybrid_memory']['vectors']['finished']
        local.session.dimension=384;local('probe')
        denied=post()
        health=client.get('/health').json()['hybrid_memory']['vectors']
        pipe.send((healthy,denied,health));pipe.recv()
        client.close()
    finally:
        s.close();pipe.close()


def test_f10_http_owner_selection_scope_overflow_and_warm_health(tmp_path,record_property):
    path=tmp_path/'m.db';w=store(path,StorageRole.WORKER);seed(w)
    for key,value,scope,layer in [
        ('third',{'text':'semantic needle third many words'},'p','episodic'),
        ('foreign',{'text':'needle semantic'},'other','episodic'),
        ('standing',{'kind':'standing_decision','text':'x'*2200},'p','decision'),
        ('owner_principle:p',{'text':'principle'},'p','procedural')]:
        w.put(MemoryRecord(layer,key,value,MemoryScope(project=scope)))
    ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
    p=ctx.Process(target=http_owner,args=(str(path),child));p.start()
    try:
        assert parent.poll(20)
        healthy,denied,health=parent.recv()
        assert healthy['mode']=='hybrid' and healthy['vector_unavailable'] is None
        assert denied['mode']=='lexical_only' and denied['vector_unavailable']=='registry_conflict'
        assert [r['key'] for r in healthy['middle']]==['standing','semantic']
        assert [r['key'] for r in denied['middle']]==['standing','lexical']
        assert health['covered'] is None and not health['finished']
        record_property('healthy_http_ms',healthy['latency_ms'])
        record_property('conflicted_http_ms',denied['latency_ms'])
        record_property('vector_schema_ms',health['vector_schema_ms'])
        assert healthy['latency_ms']<300 and denied['latency_ms']<300
        parent.send('close');p.join(10);assert p.exitcode==0
    finally:
        if p.is_alive():
            p.kill();p.join(5)


def test_f7_real_onnx_batch_equality_and_artifact_contract(tmp_path):
    onnx=pytest.importorskip('onnx')
    from tokenizers import Tokenizer as RealTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    tokens=RealTokenizer(WordLevel({'[UNK]':0,'alpha':1,'beta':2},unk_token='[UNK]'))
    tokens.pre_tokenizer=Whitespace();tokenizer_path=tmp_path/'tokenizer.json'
    tokens.save(str(tokenizer_path))
    table=onnx.numpy_helper.from_array(np.asarray([[1,1],[1,0],[0,1]],dtype=np.float32),'table')
    graph=onnx.helper.make_graph([onnx.helper.make_node('Gather',['table','input_ids'],['output'])],
        'fixture',[onnx.helper.make_tensor_value_info('input_ids',onnx.TensorProto.INT64,['N','T'])],
        [onnx.helper.make_tensor_value_info('output',onnx.TensorProto.FLOAT,['N','T',2])],[table])
    proto=onnx.helper.make_model(graph,opset_imports=[onnx.helper.make_opsetid('',13)])
    proto.ir_version=10;model_path=tmp_path/'model.onnx'
    onnx.save_model(proto,str(model_path),save_as_external_data=True,all_tensors_to_one_file=True,
                    location='weights.bin',size_threshold=0)
    e=OnnxMiniLMEmbedder(model_path,tokenizer_path,'real-fixture')
    single=e('alpha');batch=e.embed_many(['alpha','alpha beta beta'])
    np.testing.assert_allclose(single,batch[0],atol=1e-5)
    assert registry_for(e).model.is_known
    original=e.contract.id
    tokens.add_tokens(['extra']);tokens.save(str(tokenizer_path))
    other=OnnxMiniLMEmbedder(model_path,tokenizer_path,'real-fixture')
    assert other.contract.id!=original


def test_f5_real_endpoint_and_worker_cli_make_no_request(tmp_path,monkeypatch):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import subprocess
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(1)
            self.send_response(200);self.end_headers();self.wfile.write(b'{"embedding":[1,0]}')
    endpoint=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=endpoint.serve_forever);thread.start()
    try:
        path=tmp_path/'m.db';s=store(path);seed(s);s.close()
        monkeypatch.setenv('AGENT_CREW_MEMORY_EMBED_ENDPOINT',f'http://127.0.0.1:{endpoint.server_port}')
        result=subprocess.run(['python3','scripts/backfill_memory_vectors.py',str(path)],
                              capture_output=True,text=True,timeout=10)
        assert result.returncode==1
        data=json.loads(result.stdout)
        assert data['status']=='ENDPOINT_UNPROVEN' and data['staged']==0 and data['live_writes']==0
        assert data['coverage'] is None and data['finished'] is None
        assert not calls
        with sqlite3.connect(path) as db:
            assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0]==0
            assert db.execute('SELECT count(*) FROM adr001_vec').fetchone()[0]==0
    finally:
        endpoint.shutdown();thread.join(3);endpoint.server_close()


def test_f8_drop_refuses_owner_preserves_lock_and_reopens(tmp_path):
    from scripts.drop_hybrid_memory import drop_hybrid_schema
    path=tmp_path/'m.db';s=store(path)
    inode=os.stat(s._lease.path).st_ino
    with pytest.raises(RuntimeError,match='owner'):
        drop_hybrid_schema(path,apply=True)
    s.close()
    assert not drop_hybrid_schema(path,apply=True)['dry_run']
    assert os.stat(str(path)+'.ingest_owner.lock').st_ino==inode
    s=store(path);assert s.vector_coverage()['finished'];s.close()


@pytest.mark.parametrize('boundary',['conflict','closing','inode','binding'])
def test_f10_late_barrier_reselects_different_key(tmp_path,boundary):
    s=store(tmp_path/'m.db');closer=None
    try:
        seed(s)
        s.put(MemoryRecord('episodic','third',{'text':'semantic needle third many words'},MemoryScope(project='p')))
        publish(s);assert response(s)['middle'][0]['key']=='semantic'
        original=s.effective_rows;fired=False
        def barrier(rows,scope):
            nonlocal fired,closer
            if not fired:
                fired=True
                if boundary=='conflict':
                    s.embedder.session.dimension=384;s.embedder('probe')
                elif boundary=='binding':
                    s.embedder=model()
                elif boundary=='closing':
                    closer=threading.Thread(target=s.close);closer.start()
                    deadline=time.monotonic()+1
                    while not s._lease.closing and time.monotonic()<deadline:
                        time.sleep(.001)
                else:
                    os.rename(s._lease.path,s._lease.path+'.old');Path(s._lease.path).touch()
            return original(rows,scope)
        s.effective_rows=barrier
        r=response(s)
        assert r['mode']=='lexical_only' and r['middle'][0]['key']=='lexical'
        assert r['vector_unavailable']==({'conflict':'registry_conflict','binding':'AUTHORITY_EPOCH_CHANGED'}.get(boundary,'not_serving_owner'))
    finally:
        if closer:
            closer.join(3);assert not closer.is_alive()
        s.close()


def test_f6_coverage_scan_conflict_discards_counts(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s);publish(s);assert s.vector_status()['finished']
        original=s._admitted
        def conflict(*args):
            result=original(*args)
            s.embedder.session.dimension=384;s.embedder('probe')
            return result
        s._admitted=conflict
        coverage=s.vector_status()
        assert coverage['status']=='registry_conflict' and coverage['covered'] is None
        assert not coverage['finished']
    finally:
        s.close()


@pytest.mark.parametrize('entry',['direct','eval'])
def test_f11_direct_and_eval_fence_leave_recovery_source(tmp_path,entry):
    from scripts.eval_embedding_models import preembed_vectors
    path=tmp_path/'m.db';s=store(path);seed(s);s.backfill_vectors()
    def conflict():
        s.embedder.session.dimension=384;s.embedder('probe')
    s._after_materialize=conflict
    if entry=='direct':
        assert s._write_vectors_if_current()['status']=='fenced_after_commit'
    else:
        with pytest.raises(ValueError,match='fenced_after_commit'):
            preembed_vectors(path,s.embedder,s.model_id,storage=s)
    assert not s._admission
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0]>=2
    s.close();s=store(path)
    try:
        assert s.vector_coverage()['covered']==0
        assert s.ingest_vectors()['admitted']==2
        assert s.vector_coverage()['covered']==2
    finally:
        s.close()
    # A clean restart after acknowledgment must rebuild admission too.
    s=store(path)
    try:
        assert s.vector_coverage()['covered']==0
        publish(s)
        assert s.vector_coverage()['covered']==2
    finally:
        s.close()


def test_f3_symbolic_owner_requires_live_probe_before_ingest_and_rank(tmp_path):
    path=tmp_path/'m.db';s=store(path);seed(s)
    s.embedder.session.get_outputs=lambda:[SimpleNamespace(shape=[None,None,'D'])]
    s.embedder.session.dimension=4
    w=store(path,StorageRole.WORKER)
    w.embedder.session.get_outputs=lambda:[SimpleNamespace(shape=[None,None,4])]
    w.embedder.session.dimension=4
    assert w.backfill_vectors()['staged']==2
    try:
        assert s.ingest_vectors()['status']=='UNKNOWN_DIMENSION'
        assert response(s)['vector_unavailable']=='UNKNOWN_DIMENSION'
        s.embedder.embed_kind('probe','query')
        assert s.serving_model().dimension==4
        assert s.ingest_vectors()['admitted']==2
        assert response(s)['mode']=='hybrid'
        s.embedder.session.dimension=384
        assert response(s)['vector_unavailable']=='registry_conflict'
        s.embedder.session.dimension=4;s.embedder('probe')
        assert s.serving_model().state=='CONFLICT'
    finally:
        s.close()


def test_f1_conflicting_static_metadata_is_sticky():
    e=model();e.dimension=384
    assert registry_for(e).model.state=='CONFLICT'
    e.dimension=2;e('probe')
    assert registry_for(e).model.state=='CONFLICT'


def test_f11_admission_does_not_accumulate_deleted_row_history(tmp_path):
    s=store(tmp_path/'m.db')
    try:
        seed(s);publish(s);assert len(s._admission)==2
        with sqlite3.connect(s.path) as db:
            db.execute('DELETE FROM adr001_memory')
        assert s.ingest_vectors()['status']=='OK'
        assert not s._admission
    finally:
        s.close()


def test_postcommit_close_wins_publication_and_restart(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db')
    seed(s)
    assert s.backfill_vectors()['staged'] == 2
    materialized, checked, resume, closing = [threading.Event() for _ in range(4)]
    s._after_materialize = materialized.set
    original = s._denial
    def denial(*args, **kwargs):
        result = original(*args, **kwargs)
        if materialized.is_set() and not checked.is_set() and result is None:
            checked.set()
            assert resume.wait(3)
        return result
    monkeypatch.setattr(s, '_denial', denial)
    # close() notifies through Condition.wait only after setting closing.
    wait = s._lease.condition.wait
    def closing_wait(*args, **kwargs):
        closing.set()
        return wait(*args, **kwargs)
    monkeypatch.setattr(s._lease.condition, 'wait', closing_wait)
    results = []
    ingest = threading.Thread(target=lambda: results.append(s.ingest_vectors()))
    ingest.start()
    assert checked.wait(3)
    closer = threading.Thread(target=s.close)
    closer.start()
    try:
        assert closing.wait(3)
        contender = ServingLease(s.path)
        assert not contender.valid()
        contender.close()
        assert closer.is_alive()
    finally:
        resume.set()
        ingest.join(3)
        closer.join(3)
    assert not ingest.is_alive() and not closer.is_alive()
    assert results[0]['status'] == 'fenced_after_commit'
    assert results[0]['admitted'] == 0 and not s._admission
    with sqlite3.connect(s.path) as db:
        assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0] == 2
    restarted = store(s.path)
    try:
        assert restarted.vector_coverage()['covered'] == 0
        assert restarted.ingest_vectors()['admitted'] == 2
        assert restarted.vector_coverage()['finished']
    finally:
        restarted.close()


@pytest.mark.parametrize('purge', [False, True])
@pytest.mark.parametrize('uncertain', [False, True])
def test_stage_commit_failure_does_not_report_mutations(tmp_path, monkeypatch, purge, uncertain):
    s = store(tmp_path/'m.db', StorageRole.WORKER)
    seed(s)
    if purge:
        s.staging_row_cap = 2
        assert s.backfill_vectors()['staged'] == 2
        with sqlite3.connect(s.path) as db:
            db.execute('UPDATE adr001_vec_staging SET expires_at=0')
    original = s._vector_db
    class FailedCommit:
        def __init__(self):
            self.db = original()
        def __getattr__(self, name):
            return getattr(self.db, name)
        def commit(self):
            if uncertain:
                self.db.commit()
            raise sqlite3.OperationalError('injected commit failure')
    monkeypatch.setattr(s, '_vector_db', lambda *args: FailedCommit())
    result = s.backfill_vectors()
    assert result['status'] == 'LOCKED'
    assert result['staged'] == result['staged_vectors'] == result['expired_purged'] == 0
    assert result['retained_rows'] is None and result['retained_bytes'] is None
    with sqlite3.connect(s.path) as db:
        rows, expired = db.execute('SELECT count(*),coalesce(sum(expires_at=0),0) '
                                   'FROM adr001_vec_staging').fetchone()
    assert rows == (2 if purge or uncertain else 0)
    assert expired == (2 if purge and not uncertain else 0)


def test_stage_failure_keeps_only_confirmed_prior_batches(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db', StorageRole.WORKER)
    seed(s)
    original = s._vector_db
    commits = []
    class SecondCommitFails:
        def __init__(self):
            self.db = original()
        def __getattr__(self, name):
            return getattr(self.db, name)
        def commit(self):
            commits.append(1)
            if len(commits) == 2:
                raise sqlite3.OperationalError('second batch commit busy')
            self.db.commit()
    monkeypatch.setattr(s, '_vector_db', lambda *args: SecondCommitFails())
    result = s.backfill_vectors(batch_size=1)
    assert result['status'] == 'LOCKED'
    assert result['staged'] == result['staged_vectors'] == 1
    assert result['retained_rows'] is None and result['retained_bytes'] is None
    with sqlite3.connect(s.path) as db:
        assert db.execute('SELECT count(*) FROM adr001_vec_staging').fetchone()[0] == 1


@pytest.mark.parametrize("delimiter", ["#", pytest.param("?", marks=pytest.mark.skipif(
    os.name != "posix", reason="question mark filename requires POSIX"))])
@pytest.mark.parametrize("adapter", [False, True])
def test_lexical_delimiter_path_is_readonly(tmp_path, monkeypatch, delimiter, adapter):
    path = tmp_path / ("memory" + delimiter + "scope.db")
    s = store(path)
    try:
        seed(s)
        with sqlite3.connect(path) as db:
            candidates = s._candidates(db, MemoryScope(project="p"), "needle")
        reader = object.__new__(HybridMemoryStorage) if adapter else s
        reader.path = str(path)
        connect = sqlite3.connect
        checked = []

        def checked_connect(*args, **kwargs):
            db = connect(*args, **kwargs)
            if kwargs.get("uri"):
                try:
                    with pytest.raises(sqlite3.OperationalError, match="readonly"):
                        db.execute("CREATE TABLE forbidden_write (value)")
                    checked.append(True)
                except BaseException:
                    db.close()
                    raise
            return db

        monkeypatch.setattr(sqlite3, "connect", checked_connect)
        ranked, _ = reader._rank_middle(candidates, "needle")
        assert {r["key"] for r in ranked} == {"lexical", "semantic"}
        assert ranked[0]["key"] == "lexical"
        assert checked
        assert not (tmp_path / "memory").exists()
    finally:
        s.close()


def test_ingest_live_universe_projects_only_rowids(tmp_path, monkeypatch):
    s = store(tmp_path / "memory.db")
    try:
        seed(s)
        s.put(MemoryRecord("checkpoint", "excluded", {"text": "noise"},
                           MemoryScope(project="p")))
        assert s.backfill_vectors()["status"] == "OK"
        statements = []
        original = s._vector_db

        def traced(*args, **kwargs):
            db = original(*args, **kwargs)
            db.set_trace_callback(statements.append)
            return db

        monkeypatch.setattr(s, "_vector_db", traced)
        assert s.ingest_vectors()["admitted"] == 2
        # Empty admission avoids a full-universe scan; staged effectiveness
        # checks project only m.rowid via bounded IN queries (#1431).
        full_scans = [sql for sql in statements
                      if sql.startswith("SELECT m.rowid") and "JOIN adr001_fts f" in sql
                      and "m.rowid IN (" not in sql and "WHERE m.layer=" not in sql]
        assert full_scans == []
        bounded_checks = [sql for sql in statements
                          if sql.startswith("SELECT m.rowid") and "JOIN adr001_fts f" in sql
                          and "m.rowid IN (" in sql]
        assert len(bounded_checks) == 1
        assert bounded_checks[0].split(" FROM ", 1)[0] == "SELECT m.rowid"

        # Non-empty admission reconciles admitted rowids with bounded rowid-only
        # projections, never enumerating the full un-admitted universe.
        s.put(MemoryRecord("episodic", "extra", {"text": "extra row"},
                           MemoryScope(project="p")))
        assert s.backfill_vectors()["status"] == "OK"
        statements.clear()
        assert s.ingest_vectors()["admitted"] == 1
        full_scans = [sql for sql in statements
                      if sql.startswith("SELECT m.rowid") and "JOIN adr001_fts f" in sql
                      and "m.rowid IN (" not in sql and "WHERE m.layer=" not in sql]
        assert full_scans == []
        bounded_checks = [sql for sql in statements
                          if sql.startswith("SELECT m.rowid") and "JOIN adr001_fts f" in sql
                          and "m.rowid IN (" in sql]
        assert len(bounded_checks) >= 1
        assert all(sql.split(" FROM ", 1)[0] == "SELECT m.rowid" for sql in bounded_checks)
        with original() as db:
            assert {r["rowid"] for r in s._universe(db, rowids_only=True)} == {
                r["rowid"] for r in s._universe(db)}
    finally:
        s.close()


def test_health_coverage_cache_refresh_and_single_flight(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    import agent_crew.memory_hybrid as hybrid

    s = store(tmp_path/'m.db')
    seed(s)
    publish(s)
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', s.path)
    monkeypatch.setattr(hybrid, 'HybridMemoryStorage', lambda *a, **kw: s)
    app = create_app(str(tmp_path/'tasks.db'), project='p',
                     watchdog_disabled=True, anomaly_disabled=True)
    entered, release = threading.Event(), threading.Event()
    original = s.vector_coverage
    calls = []

    def slow_coverage():
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original()

    monkeypatch.setattr(s, 'vector_coverage', slow_coverage)
    try:
        with TestClient(app) as client, ThreadPoolExecutor(3) as pool:
            # The existing maintenance loop, not an HTTP request, starts refresh.
            assert entered.wait(5)
            started = time.perf_counter()
            pending = list(pool.map(lambda _: client.get('/health').json()
                                    ['hybrid_memory']['vectors'], range(2)))
            assert time.perf_counter() - started < 1
            assert all(p['status'] == 'PENDING' and p['as_of'] is None
                       and p['age_s'] is None for p in pending)
            assert s.refresh_vector_status()['status'] == 'PENDING'
            assert len(calls) == 1
            release.set()
            # Wait for completion through the refresh lock, without polling.
            with s._coverage_refresh_lock:
                pass
            cached = client.get('/health').json()['hybrid_memory']['vectors']
            assert cached['status'] == 'KNOWN' and cached['finished']
            assert cached['as_of'] <= time.time()
            assert 0 <= cached['age_s'] < 2
            assert set(cached) == set(s.vector_status()) | {'as_of', 'age_s'}
            cached['ingest'].clear()
            assert s.cached_vector_status()['ingest']
    finally:
        release.set()
        s.close()


def test_coverage_scan_releases_pin_and_revalidates(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db')
    seed(s)
    publish(s)
    original = s._universe

    def close_during_scan(*args, **kwargs):
        assert s._lease.active == 0
        closer = threading.Thread(target=s.close)
        closer.start()
        closer.join(1)
        assert not closer.is_alive()
        return original(*args, **kwargs)

    monkeypatch.setattr(s, '_universe', close_during_scan)
    try:
        result = s.vector_coverage()
        assert result['status'] == 'not_serving_owner'
        assert result['covered'] is None
    finally:
        s.close()


def test_coverage_cache_staleness_and_exact_missing(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db')
    try:
        seed(s)
        publish(s)
        assert s.refresh_vector_status()['missing'] == 0
        cached = s.cached_vector_status()
        with sqlite3.connect(s.path) as db:
            db.execute('DELETE FROM adr001_vec')
        assert s.missing_vector_count() == 2
        assert s.cached_vector_status()['missing'] == 0
        monkeypatch.setattr(time, 'monotonic', lambda: s._coverage_cache[2] + 60)
        stale = s.cached_vector_status()
        assert stale['as_of'] == cached['as_of'] and stale['age_s'] == 60
        assert s.refresh_vector_status()['missing'] == 2
    finally:
        s.close()


def test_coverage_refresh_error_keeps_age_and_allows_retry(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db')
    try:
        seed(s)
        publish(s)
        s.refresh_vector_status()
        before = s.cached_vector_status()
        original = s.vector_coverage

        def failed():
            raise OSError('coverage scan failed')

        monkeypatch.setattr(s, 'vector_coverage', failed)
        with pytest.raises(OSError, match='coverage scan failed'):
            s.refresh_vector_status()
        after = s.cached_vector_status()
        assert after['as_of'] == before['as_of']
        assert after['age_s'] >= before['age_s']
        monkeypatch.setattr(s, 'vector_coverage', original)
        assert s.refresh_vector_status()['status'] == 'KNOWN'
    finally:
        s.close()


@pytest.mark.parametrize('change,expected', [
    ('conflict', 'registry_conflict'), ('close', 'not_serving_owner'),
    ('revoke', 'not_serving_owner'), ('binding', 'AUTHORITY_EPOCH_CHANGED'),
    ('publication', 'AUTHORITY_EPOCH_CHANGED'),
])
def test_health_invalidates_coverage_during_scan(tmp_path, monkeypatch, change, expected):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    import agent_crew.memory_hybrid as hybrid

    s = store(tmp_path/'m.db')
    seed(s)
    publish(s)
    s.refresh_vector_status()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', s.path)
    monkeypatch.setattr(hybrid, 'HybridMemoryStorage', lambda *a, **kw: s)
    app = create_app(str(tmp_path/'tasks.db'), project='p',
                     watchdog_disabled=True, anomaly_disabled=True)
    entered, release = threading.Event(), threading.Event()
    original = s._universe

    def slow_scan(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(s, '_universe', slow_scan)
    client = TestClient(app)  # Explicit refresh; no lifespan maintenance race.
    try:
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(s.refresh_vector_status)
            try:
                assert entered.wait(5)
                if change == 'conflict':
                    s.embedder.session.dimension = 384
                    s.embedder('probe')
                elif change == 'close':
                    s.close()
                elif change == 'revoke':
                    s._lease.revoked = True
                elif change == 'binding':
                    s.embedder = model()
                else:
                    with s._authority_lock:
                        s._publication += 1
                started = time.perf_counter()
                result = client.get('/health').json()['hybrid_memory']['vectors']
                assert time.perf_counter() - started < 1
                assert result['status'] == expected
                assert result['covered'] is None and not result['finished']
            finally:
                release.set()
                future.result(5)
    finally:
        client.close()
        s.close()


def test_coverage_age_includes_scan_duration(tmp_path, monkeypatch):
    s = store(tmp_path/'m.db')
    seed(s)
    publish(s)
    clock = [1000.0]
    original = s.vector_coverage

    def slow_scan():
        clock[0] += 53
        return original()

    monkeypatch.setattr(time, 'time', lambda: clock[0])
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(s, 'vector_coverage', slow_scan)
    try:
        result = s.refresh_vector_status()
        assert result['status'] == 'KNOWN'
        assert result['as_of'] == 1000
        assert result['age_s'] == 53
    finally:
        s.close()


@pytest.mark.parametrize('lock_name', ['lease', 'registry', 'authority', 'registry_map'])
def test_cached_coverage_does_not_wait_for_authority_lock(tmp_path, lock_name):
    s = store(tmp_path/'m.db')
    seed(s)
    publish(s)
    s.refresh_vector_status()
    from agent_crew.memory_vectors import _REGISTRY_LOCK
    lock = {'lease': s._lease.condition, 'registry': registry_for(s.embedder)._lock,
            'authority': s._authority_lock, 'registry_map': _REGISTRY_LOCK}[lock_name]
    entered, release = threading.Event(), threading.Event()

    def hold_lock():
        with lock:
            entered.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    try:
        assert entered.wait(5)
        started = time.perf_counter()
        result = s.cached_vector_status()
        assert time.perf_counter() - started < .1
        assert result['status'] == 'UNKNOWN' and not result['finished']
        assert result['covered'] is None
    finally:
        release.set()
        holder.join(5)
        s.close()
