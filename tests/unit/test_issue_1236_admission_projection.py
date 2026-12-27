"""#1236: implement admission can discard head node evidence before parsing."""
import json
import sqlite3
import tracemalloc
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import (
    exhausted, extra, q, task,  # noqa: F401
)
from tests.unit.test_issue_1194_lineage_read_once import insert

SCRIPT = {"head": {"node_outcomes": {"node": "x" * 50_000}, "sha": "abc"}}


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("large", [True, False])
def test_http_admission_corpus(q, monkeypatch, raw, large):
    if raw:
        monkeypatch.setattr(gate, "_ADMISSION_CONTEXT", "context")
    exhausted(q, **({"script_test": SCRIPT} if large else {}))
    with TestClient(create_app(str(q.db_path), project="agent_crew")) as client:
        def post(request):
            return client.post("/tasks", json=request.__dict__,
                               headers={"X-Agent-Crew-Project": "agent_crew"})

        assert post(extra("grant")).status_code == 201
        conflict = post(task("sibling", pr_number=222, issue=2222))
        assert conflict.status_code == 201, conflict.text
        duplicate = post(task("duplicate", pr_number=222, issue=2222))
        assert duplicate.status_code == 409
        assert duplicate.json()["detail"]["error"] == "LINEAGE_SIBLING_ACTIVE"
        refused = post(extra("repeat"))
        assert refused.status_code == 409
        assert refused.json()["detail"]["reason"] == "review_already_used"
    if large:
        assert q.get_task("root").context["script_test"] == SCRIPT


def test_malformed_context_keeps_metadata_refusal(q):
    with q._connect() as conn:
        insert(conn, "broken", 1, raw_context="{bad")
    with pytest.raises(gate.LineageHumanGateError, match="invalid_lineage_metadata"):
        q.enqueue(extra("incoming", "broken"))


def test_commit_during_parse_rechecks_changed_gate_field(q, monkeypatch):
    exhausted(q, script_test=SCRIPT)
    original = gate._lineage_links
    seen = []

    def race(ctx):
        if "script_test" in ctx:
            seen.append(ctx.get("owner_gate"))
            if len(seen) == 1:
                with sqlite3.connect(q.db_path, timeout=0) as writer:
                    writer.execute("UPDATE tasks SET context=json_set(context, '$.owner_gate', "
                                   "'HOLD') WHERE task_id='root'")
        return original(ctx)

    monkeypatch.setattr(gate, "_lineage_links", race)
    with pytest.raises(gate.LineageHumanGateError, match="owner_gate"):
        q.enqueue(extra("incoming"))
    assert seen == [None, "HOLD"]
    assert q.get_task("incoming") is None


def test_admission_peak(q, monkeypatch):
    blob = json.dumps({"script_test": SCRIPT})
    with q._connect() as conn:
        conn.executemany(
            "INSERT INTO tasks (task_id, task_type, description, context, status, created_at, "
            "project, receipt_id) VALUES (?, 'test', 'd', ?, 'completed', 1, 'agent_crew', ?)",
            ((f"row{i}", blob, f"receipt{i}") for i in range(2000)))

    def peak(name, pr):
        tracemalloc.start()
        try:
            assert q.enqueue(task(name, pr_number=pr)) == name
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    projected = peak("projected", 222)
    monkeypatch.setattr(gate, "_ADMISSION_CONTEXT", "context")
    raw = peak("raw", 333)
    print(f"admission peak bytes: {projected=}, {raw=}")
    assert projected < raw * 0.4


def test_unshared_sibling_projects_before_decode(q, monkeypatch):
    with q._connect() as conn:
        insert(conn, "broken", 1, raw_context="{bad")
        insert(conn, "active", 2, pr=222, context={"script_test": SCRIPT})
        conn.execute("UPDATE tasks SET status='pending' WHERE task_id='active'")
    seen = []

    def loads(value):
        seen.append(value)
        return json.loads(value)

    monkeypatch.setattr(gate, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    monkeypatch.setattr(q, "_admission_project", lambda task: "other")
    with pytest.raises(gate.LineageSiblingActiveError, match="sibling_active:active"):
        q.enqueue(task("incoming", pr_number=222))
    assert any('"sha"' in value for value in seen)
    assert all("node_outcomes" not in value for value in seen)


def test_recheck_reuses_context_without_retaining_json(q):
    with q._connect() as conn:
        insert(conn, "test", 1, context={"script_test": SCRIPT})
        first = gate.refresh_project_rows(conn, "agent_crew", None)
        second = gate.refresh_project_rows(conn, "agent_crew", first)
    row, ctx, _, _ = first[0]
    assert "context" not in row.keys()
    assert ctx == {"script_test": {"head": {"sha": "abc"}}}
    assert second[0][1] is ctx
