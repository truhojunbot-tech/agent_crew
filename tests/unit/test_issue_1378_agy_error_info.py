"""#1378: a successful attempt carries no provider failure in error_info.

- agy runners: only the terminal ``event: result`` record and the
  ``AGY_ERROR:`` envelope classify; echoed tool JSON such as
  ``{"type":"error"}`` does not.
- The dispatcher annotates provider failure only when the attempt failed
  (timeout, non-zero exit, or no result posted).
"""
import json
import os
import sqlite3
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
pytestmark = [pytest.mark.usefixtures("legacy_gemini_tester_policy"),
              pytest.mark.usefixtures("pinned_task_transport")]
from fastapi.testclient import TestClient

from agent_crew.failure_kind import provider_failure_from_log
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app

_SUCCESS = {"event": "result", "result": {"status": "SUCCESS", "num_turns": 3}}


@pytest.mark.parametrize("agent", ["agy-claude", "agy", "gemini"])
@pytest.mark.parametrize("tool_line", [
    {"type": "error"},
    {"type": "error", "message": "command failed"},
    {"status": "ERROR", "error": "tool step failed"},
])
def test_tool_output_json_is_not_provider_failure(tmp_path, agent, tool_line):
    log = tmp_path / "dispatch.log"
    log.write_text("\n".join(map(json.dumps, [
        {"event": "init"}, tool_line, _SUCCESS])) + "\n")
    assert provider_failure_from_log(str(log), agent=agent) is None


@pytest.mark.parametrize("agent", ["agy-claude", "agy"])
def test_agy_quota_envelope_is_still_provider_limit(tmp_path, agent):
    log = tmp_path / "dispatch.log"
    log.write_text(
        '{"type":"error"}\n'
        'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,"retry_after":30}\n')
    failure = provider_failure_from_log(str(log), agent=agent, failed_at=1000)
    assert failure == {"kind": "provider_limit", "provider_code": "resource_exhausted",
                       "retry_after": 30, "retry_at": 1030}


@pytest.mark.parametrize("agent", ["agy-claude", "agy"])
def test_agy_terminal_error_result_is_still_classified(tmp_path, agent):
    log = tmp_path / "dispatch.log"
    log.write_text(json.dumps({"event": "result", "result": {
        "status": "ERROR", "num_turns": 0}}) + "\n")
    assert provider_failure_from_log(str(log), agent=agent)["kind"] == "agent_failed"


def test_non_agy_providers_still_read_free_json_lines(tmp_path):
    log = tmp_path / "dispatch.log"
    log.write_text('{"type":"error","message":"boom"}\n')
    assert provider_failure_from_log(str(log), agent="codex")["kind"] == "agent_failed"


# ── dispatcher: annotate only failed attempts ────────────────────────────

_ERROR_LINE = b'{"type":"error","message":"tool said error"}\n'


def _state(tmp_path) -> str:
    wts = {}
    for name in ("claude", "codex", "gemini"):
        wt = tmp_path / name
        wt.mkdir()
        (wt / ".git").mkdir()
        wts[name] = str(wt)
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({
        "role_agents": {"implementer": "codex", "reviewer": "claude", "tester": "gemini"},
        "worktrees": wts}))
    return str(state_file)


def _error_info(db, task_id) -> dict:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT error_info FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    finally:
        conn.close()
    return json.loads(row[0]) if row and row[0] else {}


def _dispatch(tmp_db, tmp_path, port, *, task_id, post_result, returncode):
    spawned = threading.Event()

    async def fake_subprocess(*args, **kwargs):
        stdout = kwargs.get("stdout")
        stdout.write(_ERROR_LINE)
        stdout.flush()
        if post_result:
            TaskQueue(tmp_db).submit_result(task_id, TaskResult(
                task_id=task_id, status="completed", summary="done"))
        proc = MagicMock(returncode=returncode, kill=MagicMock())
        from tests.dispatch_stdin import CapturedStdin
        proc.stdin = CapturedStdin(kwargs.get("stdin"))
        proc.wait = AsyncMock(return_value=returncode)
        spawned.set()
        return proc

    with patch.dict(os.environ, {"AGENT_CREW_DISPATCHER": "1",
                                 "AGENT_CREW_DISPATCH_INTERVAL": "0.05",
                                 "AGENT_CREW_WORKTREE_SYNC_DISABLED": "1"}), \
            patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess), \
            patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
        app = create_app(db_path=tmp_db, pane_map={}, port=port,
                         state_path=_state(tmp_path), watchdog_disabled=True,
                         anomaly_disabled=True)
        with TestClient(app) as client:
            resp = client.post("/tasks", json={
                "task_id": task_id, "task_type": "implement", "description": "d",
                "branch": "main", "priority": 3, "context": {}, "project": "test_project"})
            assert resp.status_code == 201
            assert spawned.wait(30)
            deadline = time.time() + 10
            while time.time() < deadline:
                if TaskQueue(tmp_db).get_task_status(task_id) != "in_progress":
                    break
                time.sleep(0.05)
            # Let the dispatcher finish its post-exit bookkeeping.
            time.sleep(0.5)
    return TaskQueue(tmp_db).get_task_status(task_id), _error_info(tmp_db, task_id)


def test_successful_attempt_gets_no_provider_error_info(tmp_db, tmp_path, *, unused_tcp_port):
    status, info = _dispatch(tmp_db, tmp_path, unused_tcp_port, task_id="t-1378-ok",
                             post_result=True, returncode=0)
    assert status == "completed"
    assert "provider" not in info and info.get("kind") != "agent_failed", info


def test_failed_attempt_is_still_annotated(tmp_db, tmp_path, *, unused_tcp_port):
    status, info = _dispatch(tmp_db, tmp_path, unused_tcp_port, task_id="t-1378-fail",
                             post_result=False, returncode=1)
    assert status == "failed"
    assert info.get("reason") == "provider_error"
    assert info.get("kind") == "agent_failed"
    assert info.get("provider_code") == "unknown"


def test_result_landing_during_log_parse_is_not_annotated(tmp_db, tmp_path, *, unused_tcp_port):
    """Review of PR #1408: a zero exit with no result yet samples in_progress,
    then a concurrent /result commits completed while the log is parsed. The
    annotation must not stamp the completed row with agent_failed."""
    import agent_crew.server as server_mod
    task_id = "t-1378-race"
    real_parse = server_mod.provider_failure_from_log

    def parse_after_result(*args, **kwargs):
        if TaskQueue(tmp_db).get_task_status(task_id) == "in_progress":
            TaskQueue(tmp_db).submit_result(task_id, TaskResult(
                task_id=task_id, status="completed", summary="done"))
        return real_parse(*args, **kwargs)

    with patch.object(server_mod, "provider_failure_from_log", side_effect=parse_after_result):
        status, info = _dispatch(tmp_db, tmp_path, unused_tcp_port, task_id=task_id,
                                 post_result=False, returncode=0)
    assert status == "completed"
    assert "provider" not in info and info.get("kind") != "agent_failed", info


def test_annotate_error_info_require_status_skips_other_status(tmp_db):
    q = TaskQueue(tmp_db)
    from agent_crew.protocol import TaskRequest
    q.enqueue(TaskRequest(task_id="t-1378-req", task_type="implement",
                          description="d", branch="main", priority=3, context={}))
    assert q.annotate_error_info("t-1378-req", {"kind": "x"},
                                 require_status="in_progress") is False
    assert "kind" not in _error_info(tmp_db, "t-1378-req")
    assert q.annotate_error_info("t-1378-req", {"kind": "x"}) is True
    assert _error_info(tmp_db, "t-1378-req")["kind"] == "x"
