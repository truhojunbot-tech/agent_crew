"""#741 v6 supersedes expanding retries: the serving deadline stays 300 ms.

#1388: deadline tests run against an injected virtual clock and wait/sleep
seam (HostLoadGate pattern) instead of real wall-time margins.
"""
import asyncio
import json
import math
import sqlite3
import threading
import pytest

from agent_crew import memory_hybrid
from agent_crew.memory_hybrid import (
    HybridMemoryStorage,
    LATENCY_BUDGET_SECONDS,
    RetrievalBudgetClock,
    _RANKED_EXECUTOR,
)
from agent_crew.memory_runtime import MemoryRecord, MemoryScope

SLOW_ONCE = LATENCY_BUDGET_SECONDS + 0.05
ALWAYS_SLOW = 1.0


class _ClockEvent(threading.Event):
    """Event that wakes the virtual clock coordinator immediately when set.

    The coordinator condition lives under its own name: threading.Event keeps
    its private condition in ``_cond``, and sharing it would let any other
    event's set() wake this event's wait() while it is still unset.
    """

    def __init__(self, cond: threading.Condition):
        super().__init__()
        self._clock_cond = cond

    def set(self) -> None:
        super().set()
        with self._clock_cond:
            self._clock_cond.notify_all()


class FakeBudgetClock:
    """Deterministic virtual clock/wait/sleep coordinator for retrieval tests.

    Virtual time never advances with wall-clock time. It advances to the
    earliest pending deadline only at quiescence: when all tracked worker
    threads are parked AND the caller is waiting on a deadline (or sleeping).
    """

    def __init__(self, start: float = 1000.0):
        self._cond = threading.Condition()
        self._now = float(start)
        self._runnable = 0
        self._waiters = []
        self._sleepers = []
        self._worker_threads = set()
        self._spawned = []
        self._closed = False
        self.seam = RetrievalBudgetClock(
            clock=self.clock,
            sleep=self.sleep,
            wait_event=self.wait_event,
            wait_future=self.wait_future,
            spawn=self.spawn,
            submit=self.submit,
            make_event=self.event,
        )

    def clock(self) -> float:
        with self._cond:
            return self._now

    def event(self) -> threading.Event:
        return _ClockEvent(self._cond)

    def _pump(self) -> None:
        if self._closed or self._runnable > 0:
            return
        # Quiescence requires the caller (a non-worker thread) to be parked on
        # a deadline or a sleep. A worker waiter alone is not enough: the
        # caller may be between computing its remaining budget and
        # registering it, and advancing then would stretch its deadline.
        caller_waiting = any(not w["is_worker"] for w in self._waiters) or any(
            not s["is_worker"] for s in self._sleepers
        )
        if not caller_waiting:
            return
        # Do not jump past an already-due or completed waiter/sleeper before it
        # wakes up, unregisters itself, and resumes running.
        if any(w["done"]() or w["deadline"] <= self._now for w in self._waiters):
            return
        if any(
            (s["release"] is not None and s["release"].is_set())
            or s["wakeup"] <= self._now
            for s in self._sleepers
        ):
            return
        targets = [w["deadline"] for w in self._waiters]
        targets.extend(
            s["wakeup"] for s in self._sleepers if math.isfinite(s["wakeup"])
        )
        if not targets:
            return
        earliest = min(targets)
        if earliest > self._now:
            self._now = earliest
            self._cond.notify_all()
            for w in self._waiters:
                if w["on_wake"] is not None and w["deadline"] <= self._now:
                    w["on_wake"]()

    def spawn(self, fn) -> None:
        with self._cond:
            self._runnable += 1

        def runner():
            tid = threading.get_ident()
            with self._cond:
                self._worker_threads.add(tid)
            try:
                fn()
            finally:
                with self._cond:
                    self._worker_threads.discard(tid)
                    self._runnable -= 1
                    self._pump()
                    self._cond.notify_all()

        t = threading.Thread(target=runner, daemon=True)
        with self._cond:
            self._spawned.append(t)
        t.start()

    def submit(self, fn):
        with self._cond:
            self._runnable += 1

        def runner():
            tid = threading.get_ident()
            with self._cond:
                self._worker_threads.add(tid)
            try:
                return fn()
            finally:
                with self._cond:
                    self._worker_threads.discard(tid)

        fut = _RANKED_EXECUTOR.submit(runner)

        def on_done(_f):
            with self._cond:
                self._runnable -= 1
                self._pump()
                self._cond.notify_all()

        fut.add_done_callback(on_done)
        with self._cond:
            self._spawned.append(fut)
        return fut

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        tid = threading.get_ident()
        with self._cond:
            is_worker = tid in self._worker_threads
            sleeper = {
                "wakeup": self._now + seconds,
                "release": None,
                "is_worker": is_worker,
            }
            self._sleepers.append(sleeper)
            if is_worker:
                self._runnable -= 1
            try:
                self._pump()
                while self._now < sleeper["wakeup"] and not self._closed:
                    self._cond.wait()
            finally:
                self._sleepers.remove(sleeper)
                if is_worker:
                    self._runnable += 1

    def block(self, release: threading.Event) -> bool:
        """Park a test stage on ``release`` so the virtual clock sees quiescence."""
        tid = threading.get_ident()
        with self._cond:
            if release.is_set():
                return True
            is_worker = tid in self._worker_threads
            sleeper = {
                "wakeup": math.inf,
                "release": release,
                "is_worker": is_worker,
            }
            self._sleepers.append(sleeper)
            if is_worker:
                self._runnable -= 1
            try:
                self._pump()
                while not release.is_set() and not self._closed:
                    self._cond.wait()
                return release.is_set()
            finally:
                self._sleepers.remove(sleeper)
                if is_worker:
                    self._runnable += 1

    def wait_event(self, event: threading.Event, timeout: float) -> bool:
        if event.is_set():
            return True
        if timeout <= 0:
            return event.is_set()
        tid = threading.get_ident()
        with self._cond:
            if event.is_set():
                return True
            is_worker = tid in self._worker_threads
            waiter = {
                "deadline": self._now + timeout,
                "done": event.is_set,
                "on_wake": None,
                "is_worker": is_worker,
            }
            self._waiters.append(waiter)
            if is_worker:
                self._runnable -= 1
            try:
                self._pump()
                while (
                    not event.is_set()
                    and self._now < waiter["deadline"]
                    and not self._closed
                ):
                    self._cond.wait()
                return event.is_set()
            finally:
                self._waiters.remove(waiter)
                if is_worker:
                    self._runnable += 1

    async def wait_future(self, future, timeout: float):
        if future.done():
            return future.result()
        if timeout <= 0:
            raise asyncio.TimeoutError()
        loop = asyncio.get_running_loop()
        wake = loop.create_future()

        def _signal():
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    lambda: None if wake.done() else wake.set_result(None)
                )

        future.add_done_callback(lambda _f: _signal())
        with self._cond:
            waiter = {
                "deadline": self._now + timeout,
                "done": future.done,
                "on_wake": _signal,
                "is_worker": threading.get_ident() in self._worker_threads,
            }
            self._waiters.append(waiter)
            self._pump()
            already_due = (
                future.done()
                or self._now >= waiter["deadline"]
                or self._closed
            )
        try:
            if not already_due:
                await wake
        finally:
            with self._cond:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
        if future.done():
            return future.result()
        raise asyncio.TimeoutError()

    def advance(self, seconds: float) -> None:
        with self._cond:
            self._now += seconds
            self._cond.notify_all()
            for w in self._waiters:
                if w["on_wake"] is not None and w["deadline"] <= self._now:
                    w["on_wake"]()

    def drain(self, timeout: float = 10.0) -> None:
        with self._cond:
            spawned = list(self._spawned)
        for handle in spawned:
            if isinstance(handle, threading.Thread):
                handle.join(timeout)
            else:
                try:
                    handle.result(timeout=timeout)
                except Exception:
                    pass

    def close(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            for w in list(self._waiters):
                if w["on_wake"] is not None:
                    w["on_wake"]()
        self.drain(timeout=timeout)


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    fc = FakeBudgetClock()
    monkeypatch.setattr(memory_hybrid, "_DEFAULT_BUDGET_CLOCK", fc.seam)
    try:
        yield fc
    finally:
        fc.close()


@pytest.mark.parametrize('stage', ['_candidates', 'effective_rows', 'render_head'])
@pytest.mark.parametrize('with_marker', [False, True])
def test_slow_stage_returns_under_one_deadline_without_retry(tmp_path, fake_clock, stage, with_marker):
    s = HybridMemoryStorage(str(tmp_path / 'm.db'), embedder=None, budget_clock=fake_clock.seam)
    s.put(MemoryRecord('episodic', 'signal', {'text': 'signal'}, MemoryScope(project='p')))
    original = getattr(s, stage)
    entered, release, finished = fake_clock.event(), fake_clock.event(), fake_clock.event()
    calls = []

    def blocked(*args, **kwargs):
        calls.append(1)
        entered.set()
        assert fake_clock.block(release)
        try:
            return original(*args, **kwargs)
        finally:
            finished.set()

    setattr(s, stage, blocked)
    marker = fake_clock.event() if with_marker else None
    try:
        start = fake_clock.clock()
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 1, 1500, fallback_marker=marker)
        elapsed = fake_clock.clock() - start
        assert entered.is_set()
        assert result['mode'] == 'fallback'
        assert result['vector_unavailable'] == 'not_serving_owner'
        assert elapsed < .300
        assert s.budget_retry_count == 0 and s.fallback_count == 1
        release.set()
        assert finished.wait(10)
        assert result['mode'] == 'fallback' and s.last_retrieval_mode == 'fallback'
    finally:
        release.set()
        fake_clock.drain()
        s.close()


@pytest.mark.parametrize('superseded', [False, True])
def test_timeout_retains_only_revalidated_authority_head(tmp_path, fake_clock, superseded):
    s = HybridMemoryStorage(str(tmp_path / 'm.db'), embedder=None, budget_clock=fake_clock.seam)
    scope = MemoryScope(project='p')
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, scope))
    entered, release, finished = fake_clock.event(), fake_clock.event(), fake_clock.event()
    original = s._candidates

    def blocked(*args):
        entered.set()
        if superseded:
            with sqlite3.connect(s.path) as db:
                db.execute("UPDATE adr001_memory SET superseded_by='new'")
        assert fake_clock.block(release)
        try:
            return original(*args)
        finally:
            finished.set()

    s._candidates = blocked
    state = {}
    try:
        started = fake_clock.clock()
        result = s.retrieve_ranked(scope, 'signal', 'test', 1, 1500, response_state=state)
        assert fake_clock.clock() - started < .300
        assert entered.is_set() and result['mode'] == 'fallback'
        assert [r['key'] for r in result['head']] == ([] if superseded else ['owner_principle:one'])
        assert result['head_verification'] == 'verified'
    finally:
        release.set()
        assert finished.wait(10)
        fake_clock.drain()
        s.close()


def test_clock_event_wait_is_not_satisfied_by_another_event(fake_clock):
    finished, other = fake_clock.event(), fake_clock.event()
    timer = threading.Timer(.05, other.set)
    timer.start()
    try:
        assert finished.wait(.5) is False and not finished.is_set()
        assert other.is_set()
    finally:
        timer.cancel()


def _park_caller_until_worker_parked(fake_clock):
    """Delay the caller between computing its budget and registering it.

    Waits until the worker is parked on its own deadline (or virtual time has
    moved), then registers the caller's already-computed timeout.
    """
    import time
    real_wait_future = fake_clock.wait_future

    async def late_wait_future(future, timeout):
        started = fake_clock.clock()
        limit = time.monotonic() + 10
        while time.monotonic() < limit:
            with fake_clock._cond:
                if fake_clock._now > started or (
                    fake_clock._runnable == 0
                    and any(w["is_worker"] for w in fake_clock._waiters)
                ):
                    break
            time.sleep(.001)
        return await real_wait_future(future, timeout)

    fake_clock.seam.wait_future = late_wait_future


@pytest.mark.parametrize('superseded', [False, True])
@pytest.mark.parametrize('outer_timeout', [False, True])
@pytest.mark.parametrize('late_caller', [False, True])
def test_http_timeout_preserves_verified_head(tmp_path, monkeypatch, fake_clock, superseded, outer_timeout,
                                              late_caller):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    path = str(tmp_path / 'm.db')
    s = HybridMemoryStorage(path, embedder=None, budget_clock=fake_clock.seam)
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, MemoryScope(project='p')))
    s.close()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', path)
    monkeypatch.setattr('agent_crew.memory_hybrid.configured_embedder', lambda: None)
    entered, release, finished = fake_clock.event(), fake_clock.event(), fake_clock.event()
    wrapper_done = fake_clock.event()
    original = HybridMemoryStorage._candidates

    def blocked(self, *args):
        entered.set()
        if superseded:
            with sqlite3.connect(path) as db:
                db.execute("UPDATE adr001_memory SET superseded_by='new'")
        assert fake_clock.block(release)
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
            assert fake_clock.block(release)
        wrapper_done.set()
        return result

    monkeypatch.setattr(HybridMemoryStorage, 'retrieve_ranked', delayed_return)
    if late_caller:
        _park_caller_until_worker_parked(fake_clock)
    app = create_app(path + '.tasks', project='p', watchdog_disabled=True, anomaly_disabled=True)
    try:
        with TestClient(app) as client:
            # Release parked workers before the client shuts down, or a failed
            # assertion turns into a hang in lifespan shutdown.
            try:
                started = fake_clock.clock()
                result = client.post(
                    '/memory/retrieve_ranked',
                    headers={'X-Agent-Crew-Project': 'p'},
                    json={'scope': {'project': 'p'}, 'query': 'signal', 'k': 1, 'byte_budget': 1500},
                ).json()
                # Actual virtual time spent, not only the self-reported latency.
                elapsed = fake_clock.clock() - started
                assert entered.is_set() and result['mode'] == 'fallback'
                assert [r['key'] for r in result['head']] == ([] if superseded else ['owner_principle:one'])
                assert result['head_verification'] == 'verified'
                assert result['latency_ms'] <= 300
                if outer_timeout:
                    assert elapsed == pytest.approx(LATENCY_BUDGET_SECONDS)
                else:
                    assert elapsed <= LATENCY_BUDGET_SECONDS
                assert isinstance(snapshots[0], bytes)
                assert json.loads(snapshots[0])[0] == result['head']
                release.set()
                assert finished.wait(10) and wrapper_done.wait(10)
            finally:
                release.set()
    finally:
        release.set()
        fake_clock.drain()


def test_timeout_head_validation_late_result_is_unverified(tmp_path, fake_clock):
    s = HybridMemoryStorage(str(tmp_path / 'm.db'), embedder=None, budget_clock=fake_clock.seam)
    scope = MemoryScope(project='p')
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing'}, scope))
    candidates_entered, validation_entered, release = [fake_clock.event() for _ in range(3)]
    original_candidates, original_effective = s._candidates, s.effective_rows

    def candidates(*args):
        candidates_entered.set()
        assert fake_clock.block(release)
        return original_candidates(*args)

    def effective(*args, **kwargs):
        validation_entered.set()
        assert fake_clock.block(release)
        return original_effective(*args, **kwargs)

    s._candidates, s.effective_rows = candidates, effective
    state = {}
    try:
        start = fake_clock.clock()
        result = s.retrieve_ranked(scope, 'standing', 'test', 1, 1500, response_state=state)
        assert fake_clock.clock() - start < .300
        assert candidates_entered.is_set() and validation_entered.is_set()
        assert result['head'] == [] and result['head_verification'] == 'unverified'
        assert 'head_fallback' not in state
    finally:
        release.set()
        fake_clock.drain()
        s.close()


# Review c7585463897: the head is verified only by a successful final head
# rejoin, never by the worker having completed.
def _seed(path, middle=False, *, budget_clock=None):
    s = HybridMemoryStorage(path, embedder=None, budget_clock=budget_clock)
    s.put(MemoryRecord('procedural', 'owner_principle:one', {'text': 'standing signal'}, MemoryScope(project='p')))
    if middle:
        s.put(MemoryRecord('episodic', 'note:signal', {'text': 'signal'}, MemoryScope(project='p')))
    return s


def _failing_rejoin(original, target, calls, clock):
    """Fail only the final head rejoin ('head') or only the middle one ('middle')."""
    def effective(self, rows, scope, **kwargs):
        is_head = any(r['key'] == 'owner_principle:one' for r in rows)
        calls.append(('head' if is_head else 'middle', 'deadline' in kwargs, clock()))
        if rows and 'deadline' not in kwargs and (target == 'head') == is_head:
            raise sqlite3.OperationalError('injected rejoin failure')
        return original(self, rows, scope, **kwargs)
    return effective


@pytest.mark.parametrize('outer_timeout', [False, True])
def test_http_failed_final_head_rejoin_is_never_verified(tmp_path, monkeypatch, fake_clock, outer_timeout):
    from fastapi.testclient import TestClient
    from agent_crew.server import create_app
    path = str(tmp_path / 'm.db')
    _seed(path, budget_clock=fake_clock.seam).close()
    monkeypatch.setenv('AGENT_CREW_MEMORY_BACKEND', 'hybrid')
    monkeypatch.setenv('AGENT_CREW_MEMORY_DB', path)
    monkeypatch.setattr('agent_crew.memory_hybrid.configured_embedder', lambda: None)
    calls = []
    monkeypatch.setattr(
        HybridMemoryStorage,
        'effective_rows',
        _failing_rejoin(HybridMemoryStorage.effective_rows, 'head', calls, fake_clock.clock),
    )
    release, wrapper_done = fake_clock.event(), fake_clock.event()
    retrieve = HybridMemoryStorage.retrieve_ranked
    snapshots, completed_at = [], []

    def delayed_return(self, *args, **kwargs):
        result = retrieve(self, *args, **kwargs)
        snapshots.append(kwargs['response_state']['head_fallback'])
        completed_at.append(fake_clock.clock())
        if outer_timeout:
            assert fake_clock.block(release)
        wrapper_done.set()
        return result

    monkeypatch.setattr(HybridMemoryStorage, 'retrieve_ranked', delayed_return)
    app = create_app(path + '.tasks', project='p', watchdog_disabled=True, anomaly_disabled=True)
    try:
        with TestClient(app) as client:
            # Release parked workers before the client shuts down, or a failed
            # assertion turns into a hang in lifespan shutdown.
            try:
                result = client.post(
                    '/memory/retrieve_ranked',
                    headers={'X-Agent-Crew-Project': 'p'},
                    json={'scope': {'project': 'p'}, 'query': 'signal', 'k': 1, 'byte_budget': 1500},
                ).json()
                # The worker completed fast; its failed rejoin is what got published.
                assert any(kind == 'head' and not bounded for kind, bounded, _ in calls)
                assert json.loads(snapshots[0])[:2] == [[], 'unverified']
                assert result['head'] == [] and result['head_verification'] == 'unverified'
                assert result['mode'] == 'fallback'
                if outer_timeout:
                    assert result['latency_ms'] == 300.0
                release.set()
                assert wrapper_done.wait(10)
                # No SQLite rejoin was started after the worker had completed.
                assert all(at <= completed_at[0] for *_, at in calls)
            finally:
                release.set()
    finally:
        release.set()
        fake_clock.drain()


def test_storage_failed_final_head_rejoin_is_unverified(tmp_path, monkeypatch, fake_clock):
    s = _seed(str(tmp_path / 'm.db'), budget_clock=fake_clock.seam)
    calls = []
    monkeypatch.setattr(
        HybridMemoryStorage,
        'effective_rows',
        _failing_rejoin(HybridMemoryStorage.effective_rows, 'head', calls, fake_clock.clock),
    )
    state = {}
    try:
        result = s.retrieve_ranked(
            MemoryScope(project='p'), 'signal', 'test', 1, 1500, response_state=state
        )
        assert ('head', False) in [c[:2] for c in calls]
        assert result['head'] == [] and result['head_verification'] == 'unverified'
        assert result['mode'] == 'fallback'
        assert json.loads(state['head_fallback'])[:2] == [[], 'unverified']
    finally:
        s.close()


def test_storage_verified_nonempty_head(tmp_path, fake_clock):
    s = _seed(str(tmp_path / 'm.db'), budget_clock=fake_clock.seam)
    state = {}
    try:
        result = s.retrieve_ranked(
            MemoryScope(project='p'), 'signal', 'test', 1, 1500, response_state=state
        )
        assert [r['key'] for r in result['head']] == ['owner_principle:one']
        assert result['head_verification'] == 'verified'
        rows, verification, _ = json.loads(state['head_fallback'])
        assert [r['key'] for r in rows] == ['owner_principle:one'] and verification == 'verified'
    finally:
        s.close()


def test_storage_head_superseded_before_rejoin_is_verified_empty(tmp_path, fake_clock):
    s = _seed(str(tmp_path / 'm.db'), budget_clock=fake_clock.seam)
    original = s._candidates

    def superseding(*args):
        with sqlite3.connect(s.path) as db:
            db.execute("UPDATE adr001_memory SET superseded_by='new'")
        return original(*args)

    s._candidates = superseding
    state = {}
    try:
        result = s.retrieve_ranked(
            MemoryScope(project='p'), 'signal', 'test', 1, 1500, response_state=state
        )
        assert result['head'] == [] and result['head_verification'] == 'verified'
        assert json.loads(state['head_fallback'])[:2] == [[], 'verified']
    finally:
        s.close()


def test_middle_only_rejoin_failure_keeps_verified_head(tmp_path, monkeypatch, fake_clock):
    s = _seed(str(tmp_path / 'm.db'), middle=True, budget_clock=fake_clock.seam)
    calls = []
    monkeypatch.setattr(
        HybridMemoryStorage,
        'effective_rows',
        _failing_rejoin(HybridMemoryStorage.effective_rows, 'middle', calls, fake_clock.clock),
    )
    try:
        result = s.retrieve_ranked(MemoryScope(project='p'), 'signal', 'test', 5, 1500)
        assert ('middle', False) in [c[:2] for c in calls]
        assert [r['key'] for r in result['head']] == ['owner_principle:one']
        assert result['head_verification'] == 'verified'
        assert result['middle'] == [] and result['mode'] == 'fallback'
    finally:
        s.close()


@pytest.fixture
def store(tmp_path, fake_clock):
    storage = HybridMemoryStorage(
        str(tmp_path / "memory.db"), embedder=None, budget_clock=fake_clock.seam
    )
    storage.put(
        MemoryRecord(
            "episodic", "signal:one", {"text": "signal"}, MemoryScope(project="alfred")
        )
    )
    yield storage
    fake_clock.close()
    storage.close()


def query(store, **kwargs):
    return store.retrieve_ranked(
        MemoryScope(project="alfred"), "signal", "implementer", 20, 20000, **kwargs
    )


def slow_candidates(store, delays):
    """Replace the candidate lookup with one that sleeps on the budget clock, then delegates."""
    original = store._candidates
    bc = store._budget_clock()
    calls = []

    def stub(db, scope, query=""):
        calls.append(bc.clock())
        bc.sleep(delays[min(len(calls), len(delays)) - 1])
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
    bc = store._budget_clock()
    calls = []

    def slow_rejoin(*args):
        calls.append(1)
        bc.sleep(ALWAYS_SLOW)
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


def test_marker_set_during_the_first_attempt_is_not_retried(store, fake_clock):
    """Review of PR #1074: the server's 300 ms ``wait_for`` fires while the
    worker's first attempt is still inside a 350 ms candidate read. The
    timeout handler records the counted fallback and sets the marker; the
    worker must not spend a second 600 ms pass on a result nobody reads."""
    marker = fake_clock.event()
    original = store._candidates
    bc = store._budget_clock()
    calls = []

    def stub(db, scope, query=""):
        calls.append(1)
        bc.sleep(SLOW_ONCE)
        store._record_fallback(marker)  # what _ranked_timeout_response does at 300 ms
        return original(db, scope, query)

    store._candidates = stub
    result = query(store, fallback_marker=marker)
    fake_clock.advance(SLOW_ONCE)
    fake_clock.drain()
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert store.fallback_count == 1  # the caller's count; the worker adds none
    assert getattr(store, "budget_retry_count", 0) == 0


def test_deadline_bound_caller_gets_no_retry_before_its_marker_is_set(store, fake_clock):
    """The marker is set from the caller's event loop, which under load may run
    after the worker reaches the retry boundary. A caller that passed a marker
    is deadline-bound regardless, so the retry is off for it, not merely
    suppressed once the marker happens to be visible."""
    calls = slow_candidates(store, [SLOW_ONCE, 0.0])
    marker = fake_clock.event()
    result = query(store, fallback_marker=marker)
    assert result["mode"] == "fallback"
    assert len(calls) == 1
    assert marker.is_set()
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0


def test_latency_ms_is_end_to_end(store, fake_clock):
    """A slow read returns within one deadline; elapsed time covers the whole call."""
    slow_candidates(store, [SLOW_ONCE, 0.0])
    started = fake_clock.clock()
    result = query(store)
    elapsed_ms = (fake_clock.clock() - started) * 1000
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


def test_hand_built_store_needs_no_new_attributes(tmp_path, fake_clock):
    """alfred/tools/decision_rule_gate.py builds the store with __new__ and sets
    only path/embedder/model_id/fallback_count/_fallback_lock."""
    seeded = HybridMemoryStorage(str(tmp_path / "memory.db"), embedder=None, budget_clock=fake_clock.seam)
    seeded.put(
        MemoryRecord(
            "procedural",
            "rule:deploy",
            {"text": "deploy rule"},
            MemoryScope(project="alfred", fleet="fleet"),
        )
    )
    store = HybridMemoryStorage.__new__(HybridMemoryStorage)
    store.path = seeded.path
    store.embedder = None
    store.model_id = ""
    store.fallback_count = 0
    store._fallback_lock = threading.Lock()
    assert "_budget_clock_override" not in store.__dict__
    slow_candidates(store, [SLOW_ONCE, 0.0])
    result = store.retrieve_ranked(
        MemoryScope(project="alfred", fleet="fleet"),
        "rule deploy",
        "coordinator",
        96,
        65536,
    )
    assert result["mode"] == "fallback"
    assert result["middle"] == []
    assert store.fallback_count == 1
    assert getattr(store, "budget_retry_count", 0) == 0
    seeded.close()


def test_direct_clock_and_sleep_injection_enforces_budget(tmp_path):
    """HostLoadGate-style direct clock/sleep injection bounds _retrieve_ranked_once."""
    now = [500.0]
    sleeps = []

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    s = HybridMemoryStorage(
        str(tmp_path / "memory.db"), embedder=None, clock=clock, sleep=sleep
    )
    try:
        s.put(
            MemoryRecord(
                "episodic", "signal:one", {"text": "signal"}, MemoryScope(project="p")
            )
        )
        original = s._candidates
        calls = []

        def slow(db, scope, query=""):
            calls.append(s._budget_clock().clock())
            s._budget_clock().sleep(SLOW_ONCE)
            return original(db, scope, query)

        s._candidates = slow
        result = s._retrieve_ranked_once(
            MemoryScope(project="p"),
            "signal",
            "test",
            5,
            1500,
            LATENCY_BUDGET_SECONDS,
            fallback_marker=threading.Event(),
        )
        assert result["mode"] == "fallback"
        assert calls == [500.0]
        assert sleeps == [SLOW_ONCE]
        assert s.fallback_count == 1
        assert s.budget_retry_count == 0
    finally:
        s.close()
