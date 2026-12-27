"""#1326: ChatGPT review on pool reroute and release of parked extra rounds."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import pool_signal
from tests.conftest import gemini_pace_signal
from tests.unit.test_issue_1033_pool_hold import _events
from tests.unit.test_issue_1047_pool_grant import _grant, _grants
from tests.unit.test_issue_1081cr_lineage_admission import exhausted, extra, q  # noqa: F401
from tests.unit.test_issue_1171_gemini_implement_projects import ROLES
from tests.unit.test_issue_1301_waiting_pool_reroute import enqueue, moves, setup_crew

pytestmark = pytest.mark.gemini_policy


def _reroute(tmp_path, monkeypatch, *, reviewer, chatgpt):
    monkeypatch.setitem(ROLES, "reviewer", "chatgpt")
    app, queue = setup_crew(tmp_path, monkeypatch)
    signal = gemini_pace_signal(.033)
    effective = {"claude": "hold", "codex": "hold"}
    if chatgpt is not None:
        effective["chatgpt"] = chatgpt
    signal["balance"] = {"numbers": {"admissions_effective": effective}}
    Path(pool_signal.pool_signal_path()).write_text(json.dumps(signal))
    enqueue(queue, reviewer=reviewer)
    assert queue.get_task_status("fix") == "waiting_pool"
    _grants(tmp_path, monkeypatch, _grant(pool="codex", task_id="fix"))
    with TestClient(app):
        app.state.apply_pool_signal()
    return queue


@pytest.mark.parametrize("reviewer", ["codex", "chatgpt"])
def test_codex_grant_can_bind_open_chatgpt(tmp_path, monkeypatch, reviewer):
    queue = _reroute(tmp_path, monkeypatch, reviewer=reviewer, chatgpt="open")
    row = queue.get_task("fix")
    assert row.status == "pending"
    assert row.context["agent_override"] == row.context["implementer_agent"] == "codex"
    assert row.context["reviewer_agent"] == "chatgpt"
    event, = moves(queue)
    assert (event["from"], event["to"], event["reviewer_agent"]) == ("gemini", "codex", "chatgpt")
    assert event["pool_reading"]["codex"]["grant_id"] == "g-1"
    assert event["pool_reading"]["chatgpt"]["rule"] == "open"
    assert queue.count_pool_grant_uses("g-1") == 0


@pytest.mark.parametrize("chatgpt", ["hold", "unknown", None])
def test_even_current_chatgpt_reviewer_needs_open_pool(tmp_path, monkeypatch, chatgpt):
    queue = _reroute(tmp_path, monkeypatch, reviewer="chatgpt", chatgpt=chatgpt)
    assert queue.get_task_status("fix") == "waiting_pool"
    assert not moves(queue)


def test_codex_cannot_review_its_own_reroute(tmp_path, monkeypatch):
    queue = _reroute(tmp_path, monkeypatch, reviewer="codex", chatgpt="hold")
    assert queue.get_task_status("fix") == "waiting_pool"
    assert not moves(queue)


@pytest.fixture
def round_queue(q):  # noqa: F811
    exhausted(q)
    q.enqueue(extra("parked"))
    return q


def test_cancel_never_dispatched_waiting_pool_releases_once(round_queue):
    admission, = _events(round_queue, "root", "lineage_extra_round_admitted")
    assert round_queue.park_pool_hold("parked", reason="held")
    assert round_queue.cancel("parked", expected_status="waiting_pool")
    assert not round_queue.cancel("parked")
    release, = _events(round_queue, "root", "lineage_extra_round_released")
    assert release["admission_event_id"] == admission["event_id"]
    assert round_queue.enqueue(extra("replacement")) == "replacement"


@pytest.mark.parametrize("event", ["claimed", "dispatched"])
def test_prior_execution_event_alone_vetoes_waiting_pool_release(round_queue, event):
    # Leave the execution snapshot empty so only the event can veto release.
    round_queue.record_exec_event("parked", event)
    assert _events(round_queue, "parked", event)
    assert round_queue.park_pool_hold("parked", reason="held")
    assert round_queue.cancel("parked", expected_status="waiting_pool")
    assert not _events(round_queue, "root", "lineage_extra_round_released")


def test_claimed_round_reparked_before_spawn_does_not_release(round_queue):
    assert round_queue.dequeue().task_id == "parked"
    assert round_queue.park_pool_hold("parked", reason="held")
    assert round_queue.cancel("parked", expected_status="waiting_pool")
    assert not _events(round_queue, "root", "lineage_extra_round_released")
