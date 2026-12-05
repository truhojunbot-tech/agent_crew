"""#1144: agent slot counts reloadable from AGENT_CREW_AGENT_SLOTS_FILE."""

import json
import logging
import os
import time

import pytest
from fastapi.testclient import TestClient

import agent_crew.server as server
from tests.unit.test_issue_875_agent_slots import _wait, crew  # noqa: F401


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_AGENT_SLOTS", raising=False)
    monkeypatch.delenv("AGENT_CREW_AGENT_SLOTS_FILE", raising=False)
    for cache in (server._AGENT_SLOTS_PARSED, server._AGENT_SLOTS_FILE_CACHE,
                  server._AGENT_SLOTS_FILE_WARNED, server._AGENT_SLOTS_EFFECTIVE):
        cache.clear()
    yield


def _write(path, content, bump=0):
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    if bump:
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + bump))


def _count_reads(monkeypatch):
    reads = []
    real = server._read_agent_slots_file

    def counting(path):
        reads.append(path)
        return real(path)

    monkeypatch.setattr(server, "_read_agent_slots_file", counting)
    return reads


def test_env_only_unchanged_and_silent(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=server.logger.name)
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"Claude": 3, "codex": 1}')
    assert server._agent_slot_counts() == {"claude": 3, "codex": 1}
    assert server._agent_slot_counts() == {"claude": 3, "codex": 1}
    monkeypatch.delenv("AGENT_CREW_AGENT_SLOTS")
    assert server._agent_slot_counts() == {}
    assert not [r for r in caplog.records if "agent_slots" in r.getMessage()]


def test_valid_file_overrides_env_and_reloads(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=server.logger.name)
    f = tmp_path / "slots.json"
    _write(f, {" Claude ": 2})
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"claude": 3}')
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))
    reads = _count_reads(monkeypatch)
    assert server._agent_slot_counts() == {"claude": 2}
    assert server._agent_slot_counts() == {"claude": 2}
    assert len(reads) == 1   # unchanged file is not re-parsed

    _write(f, {"claude": 4}, bump=10**9)
    assert server._agent_slot_counts() == {"claude": 4}
    assert server._agent_slot_counts() == {"claude": 4}
    assert len(reads) == 2

    infos = [r.getMessage() for r in caplog.records
             if r.levelno == logging.INFO and r.getMessage().startswith("agent_slots ")]
    assert infos == ['agent_slots source=file counts={"claude": 2}',
                     'agent_slots source=file counts={"claude": 4}']


@pytest.mark.parametrize("content", [
    "not json", '["claude"]', '{"claude": 0}', '{"claude": -1}',
    '{"claude": "2"}', '{"claude": 2.0}', '{"claude": true}',
])
def test_invalid_file_falls_back_to_env_warning_once(tmp_path, monkeypatch, caplog,
                                                       content):
    caplog.set_level(logging.INFO, logger=server.logger.name)
    f = tmp_path / "slots.json"
    _write(f, content)
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"claude": 3}')
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))
    reads = _count_reads(monkeypatch)
    for _ in range(5):
        assert server._agent_slot_counts() == {"claude": 3}
    assert len(reads) == 1
    warns = [r for r in caplog.records if r.levelno == logging.WARNING
             and "AGENT_CREW_AGENT_SLOTS_FILE" in r.getMessage()]
    assert len(warns) == 1
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO
             and r.getMessage().startswith("agent_slots ")]
    assert infos == ['agent_slots source=env counts={"claude": 3}']


def test_missing_file_falls_back_then_recovers(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=server.logger.name)
    f = tmp_path / "slots.json"
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"claude": 3}')
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))
    for _ in range(3):
        assert server._agent_slot_counts() == {"claude": 3}
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1
    _write(f, {"claude": 2})
    assert server._agent_slot_counts() == {"claude": 2}
    # a new distinct bad content warns again, once
    _write(f, '{"claude": 0}', bump=10**9)
    assert server._agent_slot_counts() == {"claude": 3}
    assert server._agent_slot_counts() == {"claude": 3}
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 2


def test_invalid_file_without_env_never_means_zero(tmp_path, monkeypatch):
    f = tmp_path / "slots.json"
    _write(f, '{"claude": 0}')
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))
    assert server._agent_slot_counts() == {}   # 1 slot per agent, as today


def test_unexpected_error_does_not_escape(tmp_path, monkeypatch, caplog):
    f = tmp_path / "slots.json"
    _write(f, {"claude": 2})
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS", '{"claude": 3}')
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))

    def boom(path):
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "_read_agent_slots_file", boom)
    assert server._agent_slot_counts() == {"claude": 3}
    assert server._agent_slot_counts() == {"claude": 3}
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1


def test_dispatcher_uses_file_slots(crew, tmp_path, monkeypatch):  # noqa: F811
    app, _queue, started, release, claude_wt = crew
    f = tmp_path / "slots.json"
    _write(f, {"claude": 2})
    monkeypatch.setenv("AGENT_CREW_AGENT_SLOTS_FILE", str(f))
    with TestClient(app):
        try:
            assert _wait(lambda: len(started) == 2)
            time.sleep(0.2)
            assert len(started) == 2
            assert sorted(started.values()) == [claude_wt, claude_wt + "-2"]
            assert app.state.dispatcher_active_workers == {"claude", "claude-2"}
        finally:
            release.set()
