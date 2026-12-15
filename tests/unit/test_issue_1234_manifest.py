"""Recorded REST bodies. c7733918763 is the crew mirror of c7733787941."""
# ruff: noqa: F811  (shared pytest fixtures)
import hashlib
import json
import time
from pathlib import Path

import pytest

from agent_crew import chatgpt_review as review
from agent_crew import pipeline, server
from tests.unit.test_issue_1000_chatgpt_reviewer import (  # noqa: F401
    _dispatch,
    _enqueue,
    gh,
    notices,
    queue,
)

TASK = "review-impl-athena878-account-read-parallel-codex-r0"
HEAD = "dec1f3fb2fc084a7dbd9158695ccdb44a85147aa"


@pytest.fixture
def replay(queue, gh, monkeypatch, notices):
    monkeypatch.setenv(review._ENV_CARRIER, "pr")
    monkeypatch.setattr("tests.unit.test_issue_1000_chatgpt_reviewer.SHA", HEAD)
    _enqueue(queue, task_id=TASK, risk_tier=1)
    assert _dispatch(queue, gh).action == "dispatched"
    source = (Path(__file__).parents[1] / "fixtures/athena_1292.json").read_text()
    verdict, addendum, mirror = json.loads(source)
    client = review.GhClient()
    fixes = []
    ticks = []

    def submit(tid, result, *, before_commit):
        queue.submit_result(tid, result, before_commit=before_commit)
        fixes.append(pipeline.auto_enqueue_fix(
            queue, tid, head_sha_fn=lambda _: HEAD, pr_state_fn=lambda _: "open"))

    def poll(*rows):
        def api(args):
            if len(args) == 1:
                cid = int(args[0].split("/")[-1])
                row = max((r for r in rows if r["id"] == cid), key=lambda r: r["updated_at"])
                return json.dumps({**row, "body": row.get("full_body", row["body"])})
            assert "--paginate" in args and "updated_at" in args[-1]
            return "\n".join(json.dumps({"body_length": len(r["body"]), **r}) for r in rows)
        monkeypatch.setattr(client, "_api", api)
        ticks.append(1)
        review.reconcile_chatgpt_reviews(queue, gh=client, submit_review_result_fn=submit,
                                         now=time.time() + 600 * len(ticks))
        fix_id, = fixes
        return queue.get_task(fix_id)

    return poll, verdict, addendum, mirror


@pytest.mark.parametrize("reverse", [False, True])
def test_consumer(replay, queue, reverse):
    poll, v, a, m = replay
    rows = [v, a, a, m]
    fix = poll(*(rows[::-1] if reverse else rows))
    manifest = queue.get_task_context(TASK)["findings_manifest"]
    assert manifest == fix.context["findings_manifest"]
    items = manifest["items"]
    assert [x["finding_id"] for x in items] == ["F1", "c7733801846.1", "c7733801846.2"]
    message = server._format_task_message(fix, 8105)
    for item, row in zip(items, [v, a, a]):
        assert item["comment_id"] == row["id"]
        assert item["updated_at"] == row["updated_at"]
        assert item["sha256"] == hashlib.sha256(row["body"].encode()).hexdigest()
        assert item["finding_id"] in fix.description and item["sha256"] in message
    assert a["body"] in message and v["body"].split("\n\n", 1)[1] in message
    assert fix.context["review_findings"].count(a["body"]) == 1
    claimed = queue.dequeue(role="implementer", skip_task_ids={"impl-1000"})
    assert claimed.task_id == fix.task_id
    assert claimed.context["findings_manifest"] == manifest
    assert a["body"] in server._format_task_message(claimed, 8105)


def test_newest_version(replay):
    poll, v, a, m = replay
    edit = dict(a, updated_at=m["updated_at"], body=a["body"].replace("Actual", "Edited"))
    fix = poll(v, edit, a)
    assert edit["body"] in fix.description and a["body"] not in fix.description
    assert hashlib.sha256(edit["body"].encode()).hexdigest() in fix.description


@pytest.mark.parametrize("fault", ["oversize", "short", "lost_tail"])
def test_incomplete(replay, notices, fault):
    poll, v, a, _m = replay
    if fault == "oversize":
        a["body"] += "x" * 70000
    elif fault == "lost_tail":
        a["full_body"] = a["body"]
        a["body"] = a["body"][:-500]
    else:
        a["body_length"] = len(a["body"])
        a["body"] = a["body"][:-500]
    fix = poll(v, a)
    assert fix.status == "needs_human"
    assert "INCOMPLETE_HANDOFF" in fix.description
    assert any(t == fix.task_id and k == "INCOMPLETE_HANDOFF" for t, k, _ in notices)


def test_other_sha(replay):
    poll, v, a, _m = replay
    fix = poll(v, dict(a, body=a["body"].replace(HEAD, "b" * 40)))
    assert "Actual caller" not in fix.description
    assert fix.context["findings_manifest"]["out_of_scope"] == [a["id"]]


def test_late_same_round(replay, queue, notices):
    poll, v, a, m = replay
    fix = poll(v)
    assert queue.dequeue(role="implementer", skip_task_ids={"impl-1000"}).task_id == fix.task_id
    poll(v, a, m)
    updated = poll(v, a, m)
    assert updated.status == "in_progress"
    assert a["body"] in server._format_task_message(updated, 8105)
    assert updated.context["findings_manifest"] == queue.get_task_context(TASK)["findings_manifest"]
    assert updated.context["review_follow_up"]["kind"] == "SAME_ROUND_FOLLOW_UP"
    assert [k.split(":")[0] for tid, k, _ in notices if tid == fix.task_id] == ["SAME_ROUND_FOLLOW_UP"]


def test_late_edit_supersedes_pending_text_without_another_verdict(replay, queue):
    poll, v, a, m = replay
    fix = poll(v, a)
    edit = dict(a, updated_at=m["updated_at"], body=a["body"] + "\nFinal acceptance Ω")
    updated = poll(v, edit, a)
    assert updated.task_id == fix.task_id and updated.status == "pending"
    assert updated.context["review_findings"][-1] == edit["body"]
    assert updated.description.count("Actual caller hard timeout") == 1
    assert "Final acceptance Ω" in updated.description
    assert queue.get_result(TASK).findings[-1] == a["body"]
