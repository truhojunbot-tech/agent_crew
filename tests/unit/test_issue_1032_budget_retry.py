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
