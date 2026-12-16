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


def _setup_running_fix(replay, queue, monkeypatch):
    """Create a dispatched, running manifest fix with a live fake GitHub feed."""
    from tests.dispatch_provenance import record_dispatch_provenance

    poll, v, a, m = replay
    fix = poll(v)
    claimed = queue.dequeue(role="implementer", skip_task_ids={"impl-1000"})
    assert claimed.task_id == fix.task_id
    record_dispatch_provenance(queue, fix.task_id)
    # Mark review poll fresh so a non-forced periodic poll would be skipped.
    queue.patch_context(TASK, {"chatgpt_last_poll_at": time.time()})
    queue.patch_context(fix.task_id, {"reviewer_agent": "chatgpt"})

    state = {"rows": [v], "list_calls": 0, "fail_list": False, "source_hook": None}
    client = review.GhClient()

    def api(args):
        if len(args) == 1:
            cid = int(args[0].split("/")[-1])
            row = max((r for r in state["rows"] if r["id"] == cid), key=lambda r: r["updated_at"])
            if state["source_hook"] is not None:
                return state["source_hook"](row)
            if row.get("read_failed"):
                return None
            return json.dumps({**row, "body": row.get("full_body", row["body"])})
        state["list_calls"] += 1
        if state["fail_list"]:
            return None
        return "\n".join(json.dumps({"body_length": len(r["body"]), **r}) for r in state["rows"])

    monkeypatch.setattr(client, "_api", api)
    monkeypatch.setattr(review, "GhClient", lambda: client)
    monkeypatch.setattr(pipeline, "pr_is_actionable", lambda *a, **kw: (True, "open"))
    monkeypatch.setattr("agent_crew.github.pr_state", lambda *a, **kw: "open")
    app = server.create_app(queue._db_path, project="agent_crew", pane_map={},
                            watchdog_disabled=True, anomaly_disabled=True)
    return app, fix, v, a, m, state, client


def _post_result(http, fix, summary="done", status="completed"):
    return http.post(
        f"/tasks/{fix.task_id}/result",
        headers={"X-Agent-Crew-Project": "agent_crew"},
        json={
            "task_id": fix.task_id,
            "status": status,
            "summary": summary,
            "findings": [],
            "branch": fix.branch or "agent/fix",
            "commit": "c" * 40,
            "pr_number": fix.context.get("pr_number"),
        },
    )


def test_late_addendum_before_poll_and_reread_via_server_result(replay, queue, monkeypatch, notices):
    """Addendum posted while running before next poll cannot be lost by GET+POST completion."""
    app, fix, v, a, _m, state, _client = _setup_running_fix(replay, queue, monkeypatch)
    headers = {"X-Agent-Crew-Project": "agent_crew"}
    state["rows"] = [v, a]

    # Periodic non-forced poll is still inside poll_seconds and skips.
    review.reconcile_chatgpt_reviews(queue, now=time.time())
    assert a["body"] not in queue.get_task(fix.task_id).description

    with TestClient(app) as http:
        # Worker re-reads the still-old DB row before next poll, then POSTs completed.
        before = http.get(f"/tasks/{fix.task_id}", headers=headers)
        assert before.status_code == 200
        assert a["body"] not in before.json()["context"]["review_findings"]

        first = _post_result(http, fix, summary="implemented F1 only")
        assert first.status_code == 422
        assert "INCOMPLETE_HANDOFF" in first.json()["detail"]

        # Persisted consumer state stays in_progress with addendum captured; no review enqueued.
        persisted = queue.get_task(fix.task_id)
        assert persisted.status == "in_progress"
        assert a["body"] in persisted.description
        assert a["body"] in persisted.context["review_findings"]
        assert persisted.context["findings_manifest"] == queue.get_task_context(TASK)["findings_manifest"]
        assert persisted.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
        revision = persisted.context["review_follow_up"]["revision"]
        assert [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == []
        assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
        notice_count = len([n for n in notices if n[0] == fix.task_id])
        assert notice_count == 1

        # Stale retry without review_ack stays refused and emits no duplicate notice.
        stale = _post_result(http, fix, summary="implemented F1 only")
        assert stale.status_code == 422
        assert len([n for n in notices if n[0] == fix.task_id]) == notice_count
        assert queue.get_task(fix.task_id).status == "in_progress"

        # Worker re-reads GET /tasks/{id}, sees addendum + revision, and acks before next poll.
        reread = http.get(f"/tasks/{fix.task_id}", headers=headers)
        assert reread.status_code == 200
        assert a["body"] in reread.json()["context"]["review_findings"]
        assert reread.json()["context"]["review_follow_up"]["revision"] == revision

        acked = _post_result(http, fix, summary=f"addressed addendum review_ack={revision}")
        assert acked.status_code == 200, acked.text

    completed = queue.get_task(fix.task_id)
    assert completed.status == "completed"
    assert completed.context["review_follow_up"]["disposition"] == "ACKNOWLEDGED"
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert queue.get_result(TASK).verdict == "request_changes"


def test_same_version_normal_completion_and_duplicate_retry_controls(replay, queue, monkeypatch):
    """Unchanged sources complete normally; duplicate completed retry is idempotent with no extra poll or successor."""
    app, fix, _v, _a, _m, state, _client = _setup_running_fix(replay, queue, monkeypatch)

    with TestClient(app) as http:
        resp1 = _post_result(http, fix, summary="clean fix")
        assert resp1.status_code == 200, resp1.text
        assert state["list_calls"] == 1
        assert queue.get_task(fix.task_id).status == "completed"
        reviews_after_first = [t.task_id for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
        assert len(reviews_after_first) == 1

        # Even if GitHub fails later, duplicate retry of already-completed fix stays idempotent.
        state["fail_list"] = True
        resp2 = _post_result(http, fix, summary="clean fix")
        assert resp2.status_code == 200, resp2.text
        assert state["list_calls"] == 1  # No extra close-poll on already-completed row.

    assert queue.get_task(fix.task_id).status == "completed"
    assert [t.task_id for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == reviews_after_first
    assert [t.task_id for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []


def test_source_read_failure_at_close_and_recovery(replay, queue, monkeypatch, notices):
    """Source-read failure at close fails closed with durable handoff; retry succeeds cleanly on recovery."""
    app, fix, _v, _a, _m, state, _client = _setup_running_fix(replay, queue, monkeypatch)
    state["fail_list"] = True

    with TestClient(app) as http:
        failed = _post_result(http, fix, summary="done during outage")
        assert failed.status_code == 422
        assert "INCOMPLETE_HANDOFF" in failed.json()["detail"]

        held = queue.get_task(fix.task_id)
        assert held.status == "in_progress"
        fu = held.context["review_follow_up"]
        assert fu["disposition"] == "INCOMPLETE_HANDOFF"
        assert fu["reason"] == "close_source_read_failed"
        assert fu["verification_failed"] is True
        assert [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == []
        notice_count = len([n for n in notices if n[0] == fix.task_id])
        assert notice_count == 1

        # Spoofing review_ack while verification_failed is active must still fail closed.
        spoofed = _post_result(http, fix, summary=f"done review_ack={fu['revision']}")
        assert spoofed.status_code == 422
        assert len([n for n in notices if n[0] == fix.task_id]) == notice_count
        with pytest.raises(ValueError, match="source verification pending"):
            queue.submit_result(fix.task_id, TaskResult(fix.task_id, "completed", f"review_ack={fu['revision']}"))

        # Recovery with unchanged sources clears the hold and completes cleanly.
        state["fail_list"] = False
        recovered = _post_result(http, fix, summary="done after recovery")
        assert recovered.status_code == 200, recovered.text

    done = queue.get_task(fix.task_id)
    assert done.status == "completed"
    assert not (done.context.get("review_follow_up") or {}).get("verification_failed")
    assert len([t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]) == 1


def test_source_read_failure_at_close_recovery_with_late_addendum(replay, queue, monkeypatch):
    """If an addendum arrived during a close-read outage, recovery captures it and requires ack."""
    app, fix, v, a, _m, state, _client = _setup_running_fix(replay, queue, monkeypatch)
    state["fail_list"] = True

    with TestClient(app) as http:
        assert _post_result(http, fix, summary="done").status_code == 422
        state["fail_list"] = False
        state["rows"] = [v, a]
        retry = _post_result(http, fix, summary="done")
        assert retry.status_code == 422
        persisted = queue.get_task(fix.task_id)
        assert persisted.status == "in_progress"
        assert a["body"] in persisted.context["review_findings"]
        fu = persisted.context["review_follow_up"]
        assert fu["disposition"] == "INCOMPLETE_HANDOFF"
        assert not fu.get("verification_failed")

        ok = _post_result(http, fix, summary=f"done review_ack={fu['revision']}")
        assert ok.status_code == 200, ok.text
    assert queue.get_task(fix.task_id).context["review_follow_up"]["disposition"] == "ACKNOWLEDGED"


def test_refresh_complete_interleaving_before_submit_cas(replay, queue, monkeypatch):
    """If a concurrent refresh commits between close verification and submit_result CAS, completion is refused."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    real_submit = type(queue).submit_result
    raced = {"done": False}

    def interleaved_submit(self, task_id, result, **kwargs):
        if task_id == fix.task_id and not raced["done"]:
            raced["done"] = True
            state["rows"] = [v, a]
            # Concurrent refresh commits after close verification read [v] but before submit CAS.
            assert review.refresh_manifest_fix(queue, queue.get_task(fix.task_id), client, time.time(), force=True)
        return real_submit(self, task_id, result, **kwargs)

    monkeypatch.setattr(type(queue), "submit_result", interleaved_submit)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="stale completion")
        assert resp.status_code == 422
        assert "INCOMPLETE_HANDOFF" in resp.json()["detail"]

    still_open = queue.get_task(fix.task_id)
    assert still_open.status == "in_progress"
    assert a["body"] in still_open.context["review_findings"]
    assert still_open.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
    assert [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == []


def test_refresh_complete_interleaving_after_close_preserves_unresolved_disposition(replay, queue, monkeypatch, notices):
    """If completion CAS beats an already-started refresh, late addendum becomes explicit UNRESOLVED_AFTER_CLOSE."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]
    real_update = queue.update_open_fix
    fix_before_close = queue.get_task(fix.task_id)

    with TestClient(app) as http:
        def race_update(*args):
            # Completion wins the CAS on old manifest [v] before this already-started refresh commits [v, a].
            state["rows"] = [v]
            resp = _post_result(http, fix, summary="completed old manifest")
            assert resp.status_code == 200, resp.text
            return real_update(*args)

        monkeypatch.setattr(queue, "update_open_fix", race_update)
        state["rows"] = [v, a]
        assert review.refresh_manifest_fix(queue, fix_before_close, client, time.time(), force=True)

        # Duplicate completed retry after UNRESOLVED_AFTER_CLOSE must preserve the disposition and stay idempotent.
        monkeypatch.setattr(queue, "update_open_fix", real_update)
        dup = _post_result(http, fix, summary="completed old manifest")
        assert dup.status_code == 200, dup.text

    completed = queue.get_task(fix.task_id)
    assert completed.status == "completed"
    # Completed row keeps the consumed manifest, never claims the late addendum was consumed.
    assert completed.context["findings_manifest"] == consumed_manifest
    fu = completed.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert fu["reason"] == "source_changed_across_close"
    assert fu["consumed_manifest"] == consumed_manifest
    assert any(item["comment_id"] == a["id"] for item in fu["unconsumed_manifest"]["items"])
    assert a["body"] in fu["unconsumed_findings"]
    assert any(tid == fix.task_id and k.startswith("INCOMPLETE_HANDOFF:") for tid, k, _ in notices)
    # Exactly 1 successor review, no extra fix round, no second verdict for old HEAD.
    assert len([t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]) == 1
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
    assert queue.get_result(TASK).verdict == "request_changes"


def test_source_changed_mid_close_snapshot_is_incomplete_handoff(replay, queue, monkeypatch):
    """If a comment changes between paginated list and full-source fetch at close, refuse completion."""
    app, fix, v, a, m, state, _client = _setup_running_fix(replay, queue, monkeypatch)
    state["rows"] = [v, a]
    # Simulate edit between comments() and complete_source(): updated_at shifted mid-snapshot.
    state["source_hook"] = lambda row: json.dumps({**row, "updated_at": m["updated_at"]})

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="completed before edit settled")
        assert resp.status_code == 422
        assert "INCOMPLETE_HANDOFF" in resp.json()["detail"]

    held = queue.get_task(fix.task_id)
    assert held.status == "in_progress"
    assert held.context["findings_manifest"]["status"] == "INCOMPLETE_HANDOFF"
    assert held.context["findings_manifest"]["incomplete"] == [a["id"]]
    assert held.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
    assert [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == []


def test_recovered_coordinator_held_row_continues_reconciling_edits(replay, queue, notices):
    """A recovered needs_human/AWAITING_COORDINATOR row stays in open_manifest_fixes until disposed."""
    poll, v, a, m = replay
    partial = dict(a, body=a["body"][:100], body_length=len(a["body"]), full_body=a["body"])
    held = poll(v, dict(partial, read_failed=True))
    assert held.status == "needs_human"
    assert held.context["findings_manifest"]["status"] == "INCOMPLETE_HANDOFF"

    recovered = poll(v, partial)
    assert recovered.status == "needs_human"
    assert not recovered.context["findings_manifest"]["incomplete"]
    assert recovered.context["review_follow_up"]["disposition"] == "AWAITING_COORDINATOR"
    assert recovered.task_id in [t.task_id for t in queue.open_manifest_fixes()]

    # Another edit arrives while the recovered row is still held for coordinator disposition.
    edit = dict(a, updated_at=m["updated_at"], body=a["body"] + "\nC4 coordinator-held edit")
    updated = poll(v, edit)
    assert updated.task_id == recovered.task_id
    assert updated.status == "needs_human"
    assert updated.context["review_follow_up"]["disposition"] == "AWAITING_COORDINATOR"
    assert updated.context["review_follow_up"]["revision"] != recovered.context["review_follow_up"]["revision"]
    assert "C4 coordinator-held edit" in updated.description
    assert updated.context["findings_manifest"] == queue.get_task_context(TASK)["findings_manifest"]
    assert queue.dequeue(role="implementer", skip_task_ids={"impl-1000"}) is None

    # A subsequent unreadable edit moves it back to INCOMPLETE_HANDOFF preserving last_verified_review.
    broken = poll(v, dict(edit, body=edit["body"][:80], body_length=len(edit["body"]), read_failed=True))
    assert broken.status == "needs_human"
    assert broken.context["findings_manifest"]["status"] == "INCOMPLETE_HANDOFF"
    assert broken.context["review_follow_up"]["disposition"] == "INCOMPLETE_HANDOFF"
    assert "C4 coordinator-held edit" in "\n".join(broken.context["last_verified_review"]["findings"])

    # Once disposed (cancelled), it drops out of open_manifest_fixes.
    assert queue.cancel(broken.task_id)
    assert broken.task_id not in [t.task_id for t in queue.open_manifest_fixes()]


def test_close_boundary_preserves_stop_and_replay_idempotency(replay, queue, monkeypatch):
    """Under STOP, close-boundary still catches a late addendum; replay drains without re-polling."""
    app, fix, v, a, _m, state, _client = _setup_running_fix(replay, queue, monkeypatch)
    stop_epoch = queue.set_stop_epoch(True, incident="test stop")
    state["rows"] = [v, a]

    with TestClient(app) as http:
        refused = _post_result(http, fix, summary="done before ack")
        assert refused.status_code == 422
        assert "INCOMPLETE_HANDOFF" in refused.json()["detail"]
        revision = queue.get_task_context(fix.task_id)["review_follow_up"]["revision"]

        accepted = _post_result(http, fix, summary=f"done review_ack={revision}")
        assert accepted.status_code == 200, accepted.text
        assert accepted.json().get("suppressed_by_pause") is True
        assert queue.get_task(fix.task_id).status == "completed"
        assert queue.get_task_context(fix.task_id)["review_follow_up"]["disposition"] == "ACKNOWLEDGED"
        assert [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == []

        # Resume and replay outbox: must not re-poll GitHub (even if GitHub is down now).
        calls_before_replay = state["list_calls"]
        state["fail_list"] = True
        assert queue.resume_stop(stop_epoch + 1, who="owner:test",
                                 decision_id="D-51-9")["resumed"]
        replayed = http.post("/admin/replay-suppressed",
                             headers={"X-Agent-Crew-Project": "agent_crew"})
        assert replayed.status_code == 200, replayed.text
        assert state["list_calls"] == calls_before_replay

    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1


def _claim_successor_review(queue, monkeypatch):
    from tests.dispatch_provenance import record_dispatch_provenance

    monkeypatch.setattr("agent_crew.github.post_review_comment", lambda *a, **kw: True)
    monkeypatch.setattr("agent_crew.github.pr_has_comment_containing", lambda *a, **kw: False)
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **kw: "c" * 40)
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    rev = queue.dequeue(
        role="reviewer",
        agent="chatgpt",
        role_to_agent={"implementer": "codex", "reviewer": "chatgpt", "tester": "script"},
    )
    assert rev is not None and rev.task_id == reviews[0].task_id
    record_dispatch_provenance(queue, rev.task_id)
    return rev


def _exec_event_count(queue, task_id: str) -> int:
    conn = queue._connect()
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM task_exec_events WHERE task_id=?", (task_id,)
        ).fetchone()[0]
    finally:
        conn.close()


def _post_review_verdict(http, rev, *, verdict="approve", findings=None,
                         summary="Independent review complete at head cccc: all checked findings verified."):
    return http.post(
        f"/tasks/{rev.task_id}/result",
        headers={"X-Agent-Crew-Project": "agent_crew"},
        json={
            "task_id": rev.task_id,
            "status": "completed",
            "verdict": verdict,
            "summary": summary,
            "findings": findings or [],
            "pr_number": rev.context.get("pr_number"),
        },
    )


def _complete_with_source_only_gap(http, queue, fix, state, v, a, monkeypatch):
    """A1 interleaving: final read returns [v]; addendum lands on GitHub before CAS; no other reader runs."""
    real_submit = type(queue).submit_result
    injected = {"done": False}

    def inject_before_cas(self, task_id, result, **kwargs):
        if task_id == fix.task_id and not injected["done"]:
            injected["done"] = True
            # Source-only GitHub addition after final close-read returned [v] and before local DB CAS.
            # No concurrent refresher observes it.
            state["rows"] = [v, a]
        return real_submit(self, task_id, result, **kwargs)

    monkeypatch.setattr(type(queue), "submit_result", inject_before_cas)
    resp = _post_result(http, fix, summary="completed on [v] before addendum landed")
    assert resp.status_code == 200, resp.text
    monkeypatch.setattr(type(queue), "submit_result", real_submit)
    return resp


def test_a1_source_only_addendum_between_final_read_and_cas_via_http(replay, queue, monkeypatch, notices):
    """A1 (HTTP): source-only addendum between final read and CAS is caught post-close by close cursor."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]

    with TestClient(app) as http:
        _complete_with_source_only_gap(http, queue, fix, state, v, a, monkeypatch)

    after_close = queue.get_task(fix.task_id)
    assert after_close.status == "completed"
    assert after_close.context["findings_manifest"] == consumed_manifest
    cursor = after_close.context["manifest_close_cursor"]
    assert cursor["status"] == "open"
    assert cursor["verified_after_close"] is False
    assert cursor["max_comment_id"] >= v["id"]
    assert isinstance(cursor["closed_at"], float)
    assert after_close.task_id in [t.task_id for t in queue.open_manifest_fixes()]

    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    successor_id = reviews[0].task_id

    # Next reconcile visits the completed fix via its open close cursor and records UNRESOLVED_AFTER_CLOSE.
    review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 10)

    persisted = queue.get_task(fix.task_id)
    assert persisted.status == "completed"
    assert persisted.context["findings_manifest"] == consumed_manifest  # Never marked consumed.
    fu = persisted.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert fu["reason"] == "source_changed_across_close"
    assert fu["consumed_manifest"] == consumed_manifest
    assert any(item["comment_id"] == a["id"] for item in fu["unconsumed_manifest"]["items"])
    assert a["body"] in fu["unconsumed_findings"]
    assert any(tid == fix.task_id and k.startswith("INCOMPLETE_HANDOFF:") for tid, k, _ in notices)
    # Propagated into successor review's persisted context.
    successor = queue.get_task(successor_id)
    assert successor.context["unresolved_after_close"] == fu
    # No extra fix dispatched, no second verdict for old HEAD, still 1 successor review.
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
    assert [t.task_id for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK] == [successor_id]
    assert queue.get_result(TASK).verdict == "request_changes"


def test_a1_source_only_addendum_between_final_read_and_cas_via_mcp(replay, queue, monkeypatch, notices):
    """A1 (MCP): real MCP submit_result path persists close cursor and reconciles UNRESOLVED_AFTER_CLOSE."""
    from agent_crew.mcp_server import build_mcp_server
    from tests.unit.test_mcp_server import _call_tool

    _app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]
    real_submit = type(queue).submit_result
    injected = {"done": False}

    def inject_before_cas(self, task_id, result, **kwargs):
        if task_id == fix.task_id and not injected["done"]:
            injected["done"] = True
            state["rows"] = [v, a]
        return real_submit(self, task_id, result, **kwargs)

    monkeypatch.setattr(type(queue), "submit_result", inject_before_cas)
    mcp = build_mcp_server(queue._db_path)
    ack = _call_tool(
        mcp, "submit_result",
        task_id=fix.task_id,
        status="completed",
        summary="completed via MCP before addendum landed",
        findings=[],
        branch=fix.branch or "agent/fix",
        commit="c" * 40,
        pr_number=fix.context.get("pr_number"),
    )
    monkeypatch.setattr(type(queue), "submit_result", real_submit)
    assert ack["acknowledged"] is True

    persisted_close = queue.get_task(fix.task_id)
    assert persisted_close.status == "completed"
    assert persisted_close.context["manifest_close_cursor"]["status"] == "open"
    assert fix.task_id in [t.task_id for t in queue.open_manifest_fixes()]

    review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 10)
    persisted = queue.get_task(fix.task_id)
    assert persisted.context["findings_manifest"] == consumed_manifest
    fu = persisted.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert a["body"] in fu["unconsumed_findings"]
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert reviews[0].context["unresolved_after_close"] == fu
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []


def test_a2_close_cursor_survives_restart_before_reconcile(replay, queue, monkeypatch, notices):
    """A2: durable close cursor survives process restart and reconciles UNRESOLVED_AFTER_CLOSE."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]

    with TestClient(app) as http:
        _complete_with_source_only_gap(http, queue, fix, state, v, a, monkeypatch)

    # Simulate restart: brand new TaskQueue instance pointing at the same SQLite DB.
    restarted = type(queue)(queue._db_path)
    assert fix.task_id in [t.task_id for t in restarted.open_manifest_fixes()]
    restarted_fix = restarted.get_task(fix.task_id)
    assert restarted_fix.context["manifest_close_cursor"]["status"] == "open"

    review.reconcile_chatgpt_reviews(restarted, gh=client, now=time.time() + 10)

    persisted = restarted.get_task(fix.task_id)
    assert persisted.context["findings_manifest"] == consumed_manifest
    fu = persisted.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert a["body"] in fu["unconsumed_findings"]
    assert any(tid == fix.task_id and k.startswith("INCOMPLETE_HANDOFF:") for tid, k, _ in notices)
    reviews = [t for t in restarted.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert reviews[0].context["unresolved_after_close"] == fu
    assert [t for t in restarted.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []


def test_a3_read_failure_at_reconcile_keeps_cursor_open_and_recovers(replay, queue, monkeypatch, notices):
    """A3: source-read failure at reconcile keeps close cursor open and records handoff on recovery."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]

    with TestClient(app) as http:
        _complete_with_source_only_gap(http, queue, fix, state, v, a, monkeypatch)

    t1 = time.time() + 10
    state["fail_list"] = True
    review.reconcile_chatgpt_reviews(queue, gh=client, now=t1)

    during_outage = queue.get_task(fix.task_id)
    cursor = during_outage.context["manifest_close_cursor"]
    assert cursor["status"] == "open"
    assert cursor["verified_after_close"] is False
    assert cursor["last_read_error"] == "source_read_failed"
    assert during_outage.task_id in [t.task_id for t in queue.open_manifest_fixes()]
    assert during_outage.context.get("review_follow_up") is None

    # Recovery on next poll captures the addendum as UNRESOLVED_AFTER_CLOSE.
    state["fail_list"] = False
    review.reconcile_chatgpt_reviews(queue, gh=client, now=t1 + 600)

    recovered = queue.get_task(fix.task_id)
    assert recovered.context["findings_manifest"] == consumed_manifest
    assert recovered.context["manifest_close_cursor"]["verified_after_close"] is True
    assert recovered.context["manifest_close_cursor"]["last_read_error"] is None
    fu = recovered.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert a["body"] in fu["unconsumed_findings"]
    assert any(tid == fix.task_id and k.startswith("INCOMPLETE_HANDOFF:") for tid, k, _ in notices)
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert reviews[0].context["unresolved_after_close"] == fu
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []


def test_a3_unverified_cursor_close_records_typed_incomplete_handoff(replay, queue, monkeypatch, notices):
    """A3/point 4: if close interval still cannot be verified when cursor closes, record typed UNRESOLVED_AFTER_CLOSE."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    consumed_manifest = fix.context["findings_manifest"]

    with TestClient(app) as http:
        _complete_with_source_only_gap(http, queue, fix, state, v, a, monkeypatch)
        state["fail_list"] = True
        review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 10)
        assert queue.get_task(fix.task_id).context["manifest_close_cursor"]["status"] == "open"

        # Successor review records a verdict while source read is still failing -> no silent close.
        rev = _claim_successor_review(queue, monkeypatch)
        verdict_resp = _post_review_verdict(http, rev, verdict="approve")
        assert verdict_resp.status_code == 200, verdict_resp.text

    closed = queue.get_task(fix.task_id)
    assert closed.context["findings_manifest"] == consumed_manifest
    cursor = closed.context["manifest_close_cursor"]
    assert cursor["status"] == "closed"
    assert cursor["unverified_at_close"] is True
    assert closed.task_id not in [t.task_id for t in queue.open_manifest_fixes()]
    fu = closed.context["review_follow_up"]
    assert fu["disposition"] == "UNRESOLVED_AFTER_CLOSE"
    assert fu["reason"] == "close_interval_unverified"
    assert fu["incomplete_handoff"] is True
    assert fu["unverified_interval"] is True
    assert fu["unconsumed_manifest"]["status"] == "INCOMPLETE_HANDOFF"
    assert any(tid == fix.task_id and k.startswith("INCOMPLETE_HANDOFF:") for tid, k, _ in notices)
    persisted_rev = queue.get_task(rev.task_id)
    assert persisted_rev.context["unresolved_after_close"] == fu


def test_a4_successor_review_verdict_closes_cursor_and_stops_scanning(replay, queue, monkeypatch, notices):
    """A4: successor review verdict closes the close cursor and stops further scanning."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="clean normal completion")
        assert resp.status_code == 200, resp.text
        assert fix.task_id in [t.task_id for t in queue.open_manifest_fixes()]

        review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 10)
        assert queue.get_task(fix.task_id).context["manifest_close_cursor"]["verified_after_close"] is True
        assert queue.get_task(fix.task_id).context.get("review_follow_up") is None

        rev = _claim_successor_review(queue, monkeypatch)
        verdict_resp = _post_review_verdict(http, rev, verdict="approve")
        assert verdict_resp.status_code == 200, verdict_resp.text

    closed = queue.get_task(fix.task_id)
    cursor = closed.context["manifest_close_cursor"]
    assert cursor["status"] == "closed"
    assert cursor["closed_by_task_id"] == rev.task_id
    assert closed.context.get("review_follow_up") is None
    assert fix.task_id not in [t.task_id for t in queue.open_manifest_fixes()]

    # Subsequent reconcile does not scan the closed completed fix even if remote comments change.
    calls_before = state["list_calls"]
    state["rows"] = [v, a]
    review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 1200)
    assert state["list_calls"] == calls_before
    assert queue.get_task(fix.task_id).context.get("review_follow_up") is None
    assert [n for n in notices if n[0] == fix.task_id] == []


def test_a5_same_version_normal_completion_produces_no_disposition(replay, queue, monkeypatch, notices):
    """A5 (control): same-version normal completion produces no disposition across reconcile and close."""
    app, fix, _v, _a, _m, _state, client = _setup_running_fix(replay, queue, monkeypatch)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="clean same-version fix")
        assert resp.status_code == 200, resp.text

        review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 10)
        mid = queue.get_task(fix.task_id)
        assert mid.status == "completed"
        assert mid.context.get("review_follow_up") is None
        assert mid.context["manifest_close_cursor"]["status"] == "open"
        assert mid.context["manifest_close_cursor"]["verified_after_close"] is True
        reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
        assert len(reviews) == 1
        assert reviews[0].context.get("unresolved_after_close") is None
        assert [n for n in notices if n[0] == fix.task_id] == []

        rev = _claim_successor_review(queue, monkeypatch)
        assert _post_review_verdict(http, rev, verdict="approve").status_code == 200

    final = queue.get_task(fix.task_id)
    assert final.context.get("review_follow_up") is None
    assert final.context["manifest_close_cursor"]["status"] == "closed"
    assert [n for n in notices if n[0] == fix.task_id] == []


def test_b1_monotonic_union_merge_reversed_arrival_preserves_b(replay, queue, monkeypatch, notices):
    """B1: refreshes arriving in reverse order (V+A+B then V+A) never drop or reorder B."""
    app, fix, v, a, m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    b = dict(a, id=a["id"] + 10, updated_at=m["updated_at"],
             body=f"[CHATGPT] task={TASK} sha={HEAD}\nF9 extra finding B after close")
    c = dict(a, id=a["id"] + 20, updated_at=m["updated_at"],
             body=f"[CHATGPT] task={TASK} sha={HEAD}\nF10 extra finding C after close")
    fix_open_snapshot = queue.get_task(fix.task_id)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="completed on [v]")
        assert resp.status_code == 200, resp.text

    # Faster concurrent refresh arrives first with V+A+B.
    state["rows"] = [v, a, b]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 10, force=True) is True
    after_vab = queue.get_task(fix.task_id)
    fu_vab = after_vab.context["review_follow_up"]
    items_vab = list(fu_vab["unconsumed_manifest"]["items"])
    assert any(item["comment_id"] == a["id"] for item in items_vab)
    assert any(item["comment_id"] == b["id"] for item in items_vab)
    assert a["body"] in fu_vab["unconsumed_findings"]
    assert b["body"] in fu_vab["unconsumed_findings"]
    notices_after_vab = len([n for n in notices if n[0] == fix.task_id])
    assert notices_after_vab == 1

    # Slower concurrent refresh arrives second with V+A (missing B) -> monotonic no-op, B retained!
    state["rows"] = [v, a]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 20, force=True) is False
    after_va = queue.get_task(fix.task_id)
    fu_va = after_va.context["review_follow_up"]
    assert fu_va == fu_vab
    assert fu_va["unconsumed_manifest"]["items"] == items_vab
    assert b["body"] in fu_va["unconsumed_findings"]
    assert len([n for n in notices if n[0] == fix.task_id]) == notices_after_vab
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert reviews[0].context["unresolved_after_close"] == fu_vab

    # A third refresh carrying V+A+C (without B) appends C without dropping or reordering V, A, B.
    state["rows"] = [v, a, c]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 30, force=True) is True
    after_vac = queue.get_task(fix.task_id)
    fu_vac = after_vac.context["review_follow_up"]
    items_vac = fu_vac["unconsumed_manifest"]["items"]
    assert items_vac[:len(items_vab)] == items_vab  # Exact monotonic prefix order preserved!
    assert any(item["comment_id"] == c["id"] for item in items_vac[len(items_vab):])
    assert b["body"] in fu_vac["unconsumed_findings"]
    assert c["body"] in fu_vac["unconsumed_findings"]
    assert queue.get_task(reviews[0].task_id).context["unresolved_after_close"] == fu_vac
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
    assert queue.get_result(TASK).verdict == "request_changes"


def test_b2_older_edit_and_divergent_hash_retain_both_and_flag_conflict(replay, queue, monkeypatch, notices):
    """B2: older edit arriving late and same-version divergent hash keep both versions and flag conflict."""
    app, fix, v, a, m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    fix_open_snapshot = queue.get_task(fix.task_id)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="completed on [v]")
        assert resp.status_code == 200, resp.text

    a_v1 = dict(a)
    a_v2 = dict(a, updated_at=m["updated_at"], body=a["body"] + "\nEdited v2 detail")
    a_v2_divergent = dict(a, updated_at=m["updated_at"], body=a["body"] + "\nDivergent same-timestamp detail")

    # First refresh records newer edit V+A_v2.
    state["rows"] = [v, a_v2]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 10, force=True) is True
    fu_v2 = queue.get_task(fix.task_id).context["review_follow_up"]
    items_v2 = list(fu_v2["unconsumed_manifest"]["items"])
    assert fu_v2["conflicts"] == []
    assert fu_v2["has_conflict"] is False

    # Delayed refresh delivers older edit V+A_v1 -> keeps BOTH in monotonic order and flags conflict!
    state["rows"] = [v, a_v1]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 20, force=True) is True
    fu_older = queue.get_task(fix.task_id).context["review_follow_up"]
    items_older = fu_older["unconsumed_manifest"]["items"]
    assert items_older[:len(items_v2)] == items_v2  # Never drops or reorders existing items.
    assert any(
        item["comment_id"] == a["id"] and item["updated_at"] == a_v1["updated_at"]
        for item in items_older[len(items_v2):]
    )
    assert a_v2["body"] in fu_older["unconsumed_findings"]
    assert a_v1["body"] in fu_older["unconsumed_findings"]
    assert fu_older["has_conflict"] is True
    assert fu_older["unconsumed_manifest"]["status"] == "INCOMPLETE_HANDOFF"
    assert a["id"] in fu_older["unconsumed_manifest"]["incomplete"]
    assert any(
        c["comment_id"] == a["id"] and c["kind"] == "older_edit_arrived_late"
        for c in fu_older["conflicts"]
    )
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    assert reviews[0].context["unresolved_after_close"] == fu_older

    # Third refresh delivers same-version divergent hash V+A_v2_divergent -> keeps ALL and flags divergent hash!
    state["rows"] = [v, a_v2_divergent]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 30, force=True) is True
    fu_div = queue.get_task(fix.task_id).context["review_follow_up"]
    assert fu_div["unconsumed_manifest"]["items"][:len(items_older)] == items_older
    assert a_v2["body"] in fu_div["unconsumed_findings"]
    assert a_v1["body"] in fu_div["unconsumed_findings"]
    assert a_v2_divergent["body"] in fu_div["unconsumed_findings"]
    assert any(
        c["comment_id"] == a["id"] and c["kind"] == "divergent_hash_same_version"
        for c in fu_div["conflicts"]
    )
    assert queue.get_task(reviews[0].task_id).context["unresolved_after_close"] == fu_div
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
    assert queue.get_result(TASK).verdict == "request_changes"


def test_b3_identical_duplicate_unresolved_refresh_is_idempotent(replay, queue, monkeypatch, notices):
    """B3: identical duplicate unresolved refresh is a pure no-op with no extra notice or event."""
    app, fix, v, a, _m, state, client = _setup_running_fix(replay, queue, monkeypatch)
    fix_open_snapshot = queue.get_task(fix.task_id)

    with TestClient(app) as http:
        resp = _post_result(http, fix, summary="completed on [v]")
        assert resp.status_code == 200, resp.text

    state["rows"] = [v, a]
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 10, force=True) is True
    first_task = queue.get_task(fix.task_id)
    first_fu = first_task.context["review_follow_up"]
    reviews = [t for t in queue.list_tasks() if t.task_type == "review" and t.task_id != TASK]
    assert len(reviews) == 1
    first_rev_unresolved = reviews[0].context["unresolved_after_close"]
    notice_count_before = len([n for n in notices if n[0] == fix.task_id])
    events_before = _exec_event_count(queue, fix.task_id)

    # Identical duplicate via concurrent refresh snapshot -> pure no-op.
    assert review.refresh_manifest_fix(queue, fix_open_snapshot, client, time.time() + 20, force=True) is False
    # Identical duplicate via post-close reconcile loop -> still idempotent (no new disposition/notice/event).
    review.reconcile_chatgpt_reviews(queue, gh=client, now=time.time() + 700)

    after_task = queue.get_task(fix.task_id)
    assert after_task.context["review_follow_up"] == first_fu
    assert queue.get_task(reviews[0].task_id).context["unresolved_after_close"] == first_rev_unresolved
    assert len([n for n in notices if n[0] == fix.task_id]) == notice_count_before
    assert _exec_event_count(queue, fix.task_id) == events_before
    assert [t for t in queue.list_tasks() if t.task_type == "implement" and t.task_id not in ("impl-1000", fix.task_id)] == []
    assert queue.get_result(TASK).verdict == "request_changes"
