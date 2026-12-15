"""Recorded REST bodies. c7733918763 is the crew mirror of c7733787941."""
# ruff: noqa: F811  (shared pytest fixtures)
import hashlib
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import chatgpt_review as review
from agent_crew import pipeline, server
from agent_crew.protocol import TaskResult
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
    monkeypatch.setattr(review, "GhClient", lambda: client)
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
                if row.get("read_failed"):
                    return None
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


def test_adopted_boundary(queue, gh, monkeypatch, notices):
    from tests.unit import test_issue_1036_sibling_reply_adoption as sib
    monkeypatch.setenv(review._ENV_CARRIER, "pr")
    at = sib._close_r0_request_changes(queue, gh, "pr")

    def add(task, offset, body):
        gh.reply(*sib._thread("pr"), f"[CHATGPT] task={task} sha={sib.SHA}\n{body}",
                 created_at=at + offset)

    add(sib.R0, -5, "superseded")
    add(sib.R0, 10, "F2 first")
    gh.reply(*sib._thread("pr"), sib._reply(text="C1 first\nC2 second"), created_at=at + 20)
    add(sib.R0, 30, "1. item\n2. item\nC1 repeated")
    cid = gh.next_id
    add("foreign", 40, "foreign")
    sib._open_r1(queue, gh, now=at + 50)
    _, submitted = sib._reconcile_r1(queue, gh, now=at + 60)
    (_, result), = submitted
    assert len(result.findings) == 3
    assert all("superseded" not in f and "foreign" not in f for f in result.findings)
    manifest = queue.get_task_context(sib.R1)["findings_manifest"]
    assert manifest["boundary"]["request_id"] == queue.get_task_context(sib.R0)["chatgpt_request_comment_id"]
    assert [i["finding_id"] for i in manifest["items"]] == [
        "C1", "C2", "F2", f"c{cid}.1", f"c{cid}.2", f"c{cid}.C1"]
    fix = pipeline.auto_enqueue_fix(queue, sib.R1, head_sha_fn=lambda _: sib.SHA,
                                    pr_state_fn=lambda _: "open")
    add(sib.R0, 70, "C3 later")
    review.reconcile_chatgpt_reviews(queue, gh=gh, now=at + 1000)
    updated = queue.get_task(fix)
    assert updated.context["findings_manifest"]["items"][:-1] == manifest["items"]
    assert "C3 later" in updated.description


def test_partial_header(replay):
    poll, v, a, _ = replay
    cut = dict(a, body=a["body"][:5], body_length=len(a["body"]), full_body=a["body"])
    other = a["body"].replace(TASK, "foreign")
    foreign = dict(cut, id=a["id"] + 1, full_body=other, body_length=len(other))
    wrong = dict(cut, id=a["id"] + 2, full_body=a["body"].replace(HEAD, "b" * 40))
    fix = poll(v, cut, foreign, wrong)
    assert a["body"] in fix.description
    assert fix.context["findings_manifest"]["out_of_scope"] == [wrong["id"]]
    assert len(fix.context["review_findings"]) == 2


def test_missing_and_changed_verdict(replay):
    poll, v, a, _ = replay
    initial = poll(v, a)
    for rows in [(v,), (a,), (dict(v, body=v["body"].replace("request_changes", "approve")), a)]:
        held = poll(*rows)
        assert a["body"] in held.context["last_verified_review"]["findings"]
        assert held.context["findings_manifest"]["status"] == "INCOMPLETE_HANDOFF"
        assert held.context["findings_manifest"]["items"] == initial.context["findings_manifest"]["items"]
    recovered = poll(v, a)
    assert recovered.status == "needs_human"
    assert recovered.context["review_follow_up"]["disposition"] == "AWAITING_COORDINATOR"


def test_pool_resume(replay, queue, tmp_path, monkeypatch):
    from tests.unit.test_issue_1033_pool_hold import CLAUDE_IMPL, _signal, _state
    poll, v, a, m = replay
    fix = poll(v)
    assert queue.park_pool_hold(fix.task_id, reason="hold")
    parked = poll(v, a)
    assert a["body"] in parked.description
    _signal(tmp_path, monkeypatch, "open")
    app = server.create_app(queue._db_path, state_path=_state(tmp_path, CLAUDE_IMPL),
                            project="agent_crew", pane_map={}, watchdog_disabled=True,
                            anomaly_disabled=True)
    edit = dict(a, updated_at=m["updated_at"], body=a["body"] + "\nC2 edited")
    poll(v, dict(edit, body_length=99999))
    with TestClient(app):
        assert not app.state.apply_pool_signal()["resumed"]
        poll(v, edit)
        # A final edit between the watchdog and the reopen must also reach the claim.
        edit["body"] += "\nC3 resume-time edit"
        assert app.state.apply_pool_signal()["resumed"] == [fix.task_id]
        assert not app.state.apply_pool_signal()["resumed"]
    claimed = queue.dequeue(role="implementer", skip_task_ids={"impl-1000"})
    assert edit["body"] in server._format_task_message(claimed, 8105)


_real_notice = server.coordinator_notice_once


def test_crash_before_notice(replay, queue, monkeypatch):
    poll, v, a, _ = replay
    fix = poll(v)
    claimed = queue.dequeue(role="implementer", skip_task_ids={"impl-1000"})
    original = server._format_task_message(claimed, 8105)
    monkeypatch.setattr(review, "_notice", lambda *args: None)
    updated = poll(v, a)
    restarted = type(queue)(queue._db_path)
    (tid, kind), = restarted.retryable_coordinator_notices()
    assert tid == fix.task_id and a["body"] not in original
    sent = []
    for ok in (False, True, True):
        _real_notice(restarted, tid, kind, "delivery retry", lambda msg, ok=ok: sent.append(msg) or ok)
    assert len(sent) == 2 and "Re-read" in sent[0]
    assert not restarted.retryable_coordinator_notices()
    assert updated.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
    app = server.create_app(queue._db_path, project="agent_crew", pane_map={},
                            watchdog_disabled=True, anomaly_disabled=True)
    assert "review_ack=" in original
    with pytest.raises(ValueError, match="INCOMPLETE_HANDOFF"):
        restarted.submit_result(tid, TaskResult(tid, "completed", "stale"))
    with TestClient(app) as client:
        response = client.get(f"/tasks/{tid}", headers={"X-Agent-Crew-Project": "agent_crew"})
    ctx = response.json()["context"]
    assert a["body"] in ctx["review_findings"]
    revision = ctx["review_follow_up"]["revision"]
    restarted.submit_result(tid, TaskResult(tid, "completed", f"review_ack={revision}"))
    assert restarted.get_task_context(tid)["review_follow_up"]["disposition"] == "ACKNOWLEDGED"


def test_initial_failed_header_read_and_recovery(replay, queue):
    poll, v, a, m = replay
    partial = dict(a, body=a["body"][:100], body_length=len(a["body"]), full_body=a["body"])
    held = poll(v, dict(partial, read_failed=True), dict(m, truncated=True))
    assert held.status == "needs_human"
    assert held.context["findings_manifest"]["incomplete"] == [a["id"]]
    recovered = poll(v, partial)
    assert recovered.task_id == held.task_id and recovered.status == "needs_human"
    assert recovered.context["review_follow_up"]["disposition"] == "AWAITING_COORDINATOR"
    assert a["body"] in recovered.description
    assert queue.dequeue(role="implementer", skip_task_ids={"impl-1000"}) is None


def test_claim_during_refresh_and_running_incomplete(replay, queue, monkeypatch):

    poll, v, a, _ = replay
    fix = poll(v)
    update = queue.update_open_fix

    def race(*args):
        assert queue.dequeue(role="implementer", skip_task_ids={"impl-1000"}).task_id == fix.task_id
        return update(*args)

    monkeypatch.setattr(queue, "update_open_fix", race)
    changed = poll(v, a)
    assert changed.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
    monkeypatch.setattr(queue, "update_open_fix", update)
    held = poll(v)
    revision = held.context["review_follow_up"]["revision"]
    with pytest.raises(ValueError, match="source verification pending"):
        queue.submit_result(fix.task_id, TaskResult(fix.task_id, "completed", f"review_ack={revision}"))
    queue.requeue(fix.task_id)
    assert queue.dequeue(role="implementer", skip_task_ids={"impl-1000"}) is None
