"""SQLite work per owner poll, including the idle paths that miss the fast path."""
import sqlite3
from contextlib import closing

from agent_crew.memory_ingest import run_configured_ingest
from agent_crew.memory_vectors import StorageRole, sha
from tests.unit.test_issue_749_ingester_caller import CORE, _config, _repo, _tasks
from tests.unit.test_issue_1431_idle_cpu_loop import _admitted_digest, _seed, _store


def _settle(owner, limit=80):
    for _ in range(limit):
        if owner.maintain_vectors()["action"] == "idle":
            return
    raise AssertionError("owner failed to reach idle")


def test_idle_reads_do_not_scale_with_memory_size(tmp_path, monkeypatch):
    """Count SQLite VM work on all connections, including the persistent watcher."""
    def measure(size):
        root = tmp_path / str(size)
        root.mkdir()
        repo = root / "repo"
        config = _config(root, task_dbs=[_tasks(root / "tasks.db")],
                         repos={CORE: _repo(repo, "CLAUDE.md")},
                         explicit_files={CORE: ["local.md"]})
        (repo / "local.md").write_text("working document")
        assert run_configured_ingest(config) == (1, 2)
        path = root / "memory.db"
        with closing(_store(path)) as owner, closing(sqlite3.connect(path)) as writer:
            writer.executemany(
                "INSERT INTO adr001_memory(layer,key,value,scope,version,created) "
                """VALUES ('episodic', ?, '{}', '{"project":"p"}', 1, 1)""",
                ((f"row-{i}",) for i in range(size)))
            writer.commit()
            # Reproduce a mostly covered owner with one missing tail row.
            assert owner.backfill_vectors(limit=size + 2)["staged"] == size + 2
            assert owner.ingest_vectors(batch_size=size + 2)["admitted"] == size + 2
            assert owner.maintain_vectors()["missing"] == 1
            assert owner._backfill_in_progress
            counts = {}
            calls = 0
            connect = sqlite3.connect

            def progress():
                nonlocal calls
                calls += 1
                return 0

            def metered(*args, **kwargs):
                db = connect(*args, **kwargs)
                db.set_progress_handler(progress, 100)
                return db

            def sample(name, fn, **kwargs):
                nonlocal calls
                calls = 0
                result = fn(**kwargs)
                counts[name] = calls
                return result

            with monkeypatch.context() as patch:
                patch.setattr(sqlite3, "connect", metered)
                owner._change_db.set_progress_handler(progress, 100)
                tick = owner.maintain_vectors
                for name, kwargs in (
                    ("paced", {"allow_bulk": False}),
                    ("covered slice", {}),
                    ("coverage timer elapsed", {"coverage_refresh_interval": 0}),
                ):
                    assert sample(name, tick, **kwargs)["in_progress"]
                _settle(owner)
                assert sample("unchanged", tick)["action"] == "idle"
                assert sample("health", owner.cached_vector_status)["finished"]
                stamps = {}

                def scheduled():
                    return run_configured_ingest(config, task_stamps=stamps)

                assert sample("source checks", scheduled) == (0, 0)
                assert sample("unchanged sources", scheduled) == (0, 0)
                with closing(_store(path, StorageRole.WORKER)) as worker:
                    assert sample("non-owner", worker.maintain_vectors)["action"] == "denied"
                    _seed(worker, 1, "worker")
                    assert worker.backfill_vectors(rowids=[size + 4])["staged"] == 1
                    assert sample("worker staging", tick)["missing"] == 0
                    sample("worker confirmation", tick)
                    _settle(owner)
                    assert owner.cached_vector_status()["covered"] == size + 4
                # Simulate a scheduled expiry without relying on wall-clock sleeps.
                # Expired rows are already outside the vector universe.
                owner._procedural_expiries[size + 10] = 0
                sample("expiry", tick)
                assert not owner._has_expired_procedural()
                for name, sql in (
                    ("unrelated commit", "PRAGMA user_version=2"),
                    ("checkpoint", """INSERT INTO adr001_memory(layer,key,value,scope)
                                      VALUES ('checkpoint','cp','{}','{}')"""),
                    ("metadata batch", "UPDATE adr001_memory SET version=version+1 WHERE rowid<=32"),
                    ("live edit", """UPDATE adr001_memory SET value='{"text":"changed"}' WHERE rowid=7"""),
                    ("revocations", "DELETE FROM adr001_memory WHERE rowid BETWEEN 8 AND 39"),
                ):
                    writer.execute(sql)
                    writer.commit()
                    sample(name, tick)
                    sample(name + " confirmation", tick)
                    _settle(owner)
                    assert owner.cached_vector_status()["covered"] == owner.vector_coverage()["total"]
                assert _admitted_digest(owner, 7) == sha('{"text":"changed"}')
                assert _admitted_digest(owner, 8) is None
            return counts

    small, large = measure(512), measure(4096)
    # Allow SQLite version / B-tree variation and sub-100-op rounding per connection.
    assert {key: (small[key], value) for key, value in large.items()
            if value > small[key] * 1.25 + 10} == {}


def test_restart_catches_offline_changes_and_writes_behind_cursor(tmp_path):
    path = tmp_path / "memory.db"
    with closing(_store(path)) as first:
        _seed(first, 70)
        _settle(first)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE adr001_memory SET value='{}' WHERE rowid=1")
        db.execute("DELETE FROM adr001_memory WHERE rowid=2")
        db.execute("INSERT INTO adr001_memory(layer,key,value,scope) VALUES ('episodic','new','{}','{}')")
        db.commit()
        with closing(_store(path)) as restarted:
            assert restarted.maintain_vectors()["in_progress"]
            db.execute("UPDATE adr001_memory SET value='{\"text\":\"late\"}' WHERE rowid=3")
            db.commit()
            _settle(restarted)
            assert _admitted_digest(restarted, 1) == sha("{}")
            assert _admitted_digest(restarted, 2) is None
            assert _admitted_digest(restarted, 3) == sha('{"text":"late"}')
            assert _admitted_digest(restarted, 71) == sha("{}")
            assert restarted.vector_coverage()["covered"] == 70


def test_scheduled_task_replay_skips_only_unchanged_successes(tmp_path, monkeypatch):
    from agent_crew import memory_ingest

    source = _tasks(tmp_path / "tasks.db")
    config = _config(tmp_path, task_dbs=[source])
    stamps = {}
    replay = memory_ingest.backfill_task_outcomes
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("busy")
        return replay(*args, **kwargs)

    monkeypatch.setattr(memory_ingest, "backfill_task_outcomes", counted)
    with closing(sqlite3.connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        assert run_configured_ingest(config, task_stamps=stamps) == (0, 0)
        assert run_configured_ingest(config, task_stamps=stamps) == (1, 0)
        # Let the scheduler observe the destination after its initial writes.
        assert run_configured_ingest(config, task_stamps=stamps) == (0, 0)
        before = len(calls)
        assert run_configured_ingest(config, task_stamps=stamps) == (0, 0)
        assert len(calls) == before
        db.execute("UPDATE tasks SET summary='corrected'")
        db.commit()
        assert run_configured_ingest(config, task_stamps=stamps) == (1, 0)
        db.execute("UPDATE tasks SET summary='while stopped'")
        db.commit()
        assert run_configured_ingest(config, task_stamps={}) == (1, 0)
