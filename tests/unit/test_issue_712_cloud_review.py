"""#712: cloud review uses the existing review result and cascade contract."""

import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import claude_cloud as cloud
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app

SHA = "a" * 40
OTHER_SHA = "b" * 40
PR = 712
REPO = "owner/repo"
MARKER = "<!-- agent_crew:cloud-review "
FINDING = "HIGH src/agent_crew/queue.py:42 - Preserve the review cascade"


@pytest.fixture
def queue(tmp_db):
    return TaskQueue(tmp_db)


def _review(queue):
    queue.enqueue(TaskRequest(
        task_id="review-712", task_type="review", description="Review the pinned PR",
        branch="agent/reviewed", project="agent_crew",
        context={"pr_number": PR, "reviewed_sha": SHA, "repo": REPO, "risk_tier": 2},
    ))
    task = queue.dequeue(role="reviewer")
    queue.record_dispatch(task.task_id, channel=cloud.DISPATCH_CHANNEL,
                          agent=cloud.CLOUD_PROVIDER_NAME, target="pending")
    return task


def _comment(verdict="approve", sha=SHA, findings=""):
    return MARKER + json.dumps({
        "task_id": "review-712", "reviewed_sha": sha, "verdict": verdict,
        "findings": [line[2:] for line in findings.splitlines() if line.startswith("- ")],
    }) + " -->"


def test_review_prompt_contains_pinned_contract(queue):
    task = _review(queue)
    prompt = cloud.build_cloud_task_prompt(task, repo=REPO)
    for expected in (REPO, str(PR), SHA, task.description, MARKER,
                     '"verdict"', '"reviewed_sha"', "HIGH|MED|LOW", "no push", "no merge"):
        assert expected.lower() in prompt.lower()
    assert "PR_READY" not in prompt


def test_review_prompt_names_observed_comment_channel_and_finding_rules(queue):
    prompt = cloud.build_cloud_task_prompt(_review(queue), repo=REPO)
    assert "gh pr comment" in prompt
    assert "gh pr review" in prompt
    assert "HTML-comment JSON" in prompt
    assert "path:line" in prompt
    assert "No other keys or text" in prompt
    assert "line number" in prompt
    result = cloud.parse_cloud_review_comment(
        _comment() + "\n- Tests run: 35 passed",
        task_id="review-712", reviewed_sha=SHA, pr_number=PR,
    )
    assert result.verdict == "approve"
    assert result.findings == []


@pytest.mark.parametrize("verdict,findings", [
    ("approve", ""), ("request_changes", f"- {FINDING}\n"),
])
def test_review_comment_reconciles_through_result_handler(queue, verdict, findings):
    task = _review(queue)
    submitted = []
    outcome = cloud.reconcile_cloud_dispatch(
        queue, task,
        pr_comments_fn=lambda pr, repo=None: [{"body": _comment(verdict, findings=findings)}],
        submit_review_result_fn=lambda task_id, result, **_kw: submitted.append((task_id, result)) or {"status": "ok"},
    )
    assert outcome.action == "review_completed"
    assert len(submitted) == 1
    task_id, result = submitted[0]
    assert task_id == task.task_id
    assert result.verdict == verdict
    assert result.pr_number == PR
    assert result.findings == ([FINDING] if verdict == "request_changes" else [])


def test_wrong_marker_sha_fails_closed_and_uses_fallback(queue, monkeypatch):
    task = _review(queue)
    calls = []
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task",
                        lambda *args, **kwargs: calls.append(args))
    outcome = cloud.reconcile_cloud_dispatch(
        queue, task,
        pr_comments_fn=lambda pr, repo=None: [{"body": _comment(sha=OTHER_SHA)}],
        submit_review_result_fn=lambda *_, **__: pytest.fail("wrong SHA submitted"),
    )
    assert outcome.action == "failed"
    assert queue.get_task(task.task_id).status == "failed"
    assert len(calls) == 1


@pytest.mark.parametrize("body", [
    _comment().replace(SHA, OTHER_SHA),
    _comment("request_changes"),  # no actionable finding
    _comment("approve", findings=f"- {FINDING}\n"),
])
def test_malformed_review_comment_fails_closed(queue, monkeypatch, body):
    task = _review(queue)
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task",
                        lambda *args, **kwargs: None)
    outcome = cloud.reconcile_cloud_dispatch(
        queue, task, pr_comments_fn=lambda pr, repo=None: [{"body": body}],
        submit_review_result_fn=lambda *_, **__: pytest.fail("malformed review submitted"),
    )
    assert outcome.action == "failed"
    assert queue.get_task(task.task_id).status == "failed"


def test_stale_review_without_comment_ends_without_retry(queue, monkeypatch):
    task = _review(queue)
    monkeypatch.setenv(cloud._ENV_STALE_SECONDS, "1")
    monkeypatch.setattr(queue, "get_dispatched_at", lambda _: time.time() - 5)
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task",
                        lambda *args, **kwargs: None)
    outcome = cloud.reconcile_cloud_dispatch(
        queue, task, pr_comments_fn=lambda pr, repo=None: [],
        submit_review_result_fn=lambda *_, **__: pytest.fail("stale review submitted"),
    )
    assert outcome.action == "failed"
    assert queue.get_task(f"retry-{task.task_id}-a1") is None


@pytest.mark.parametrize("failure", ["raises", "held"])
def test_stale_review_with_unaccepted_result_ends_without_retry(queue, monkeypatch, failure):
    task = _review(queue)
    monkeypatch.setenv(cloud._ENV_STALE_SECONDS, "1")
    monkeypatch.setattr(queue, "get_dispatched_at", lambda _: time.time() - 99999)
    fallback_calls = []
    monkeypatch.setattr("agent_crew.pipeline.auto_fallback_failed_task",
                        lambda *args, **kwargs: fallback_calls.append(args))

    def submit(*_args):
        if failure == "raises":
            raise RuntimeError("result rejected")
        return {"held": "no_artifact"}

    outcome = cloud.reconcile_cloud_dispatch(
        queue, task,
        pr_comments_fn=lambda pr, repo=None: [{"body": _comment()}],
        submit_review_result_fn=submit,
    )
    assert outcome.action == "failed"
    assert queue.get_task(f"retry-{task.task_id}-a1") is None
    assert queue.get_task(task.task_id).status == "failed"
    assert len(fallback_calls) == 1


@pytest.mark.parametrize("failure", ["raises", "held"])
def test_recent_review_with_unaccepted_result_can_retry(queue, monkeypatch, failure):
    task = _review(queue)
    monkeypatch.setenv(cloud._ENV_STALE_SECONDS, "3600")
    monkeypatch.setattr(queue, "get_dispatched_at", lambda _: time.time() - 5)

    def submit(*_args):
        if failure == "raises":
            raise RuntimeError("temporary result error")
        return {"held": "temporary_hold"}

    outcome = cloud.reconcile_cloud_dispatch(
        queue, task,
        pr_comments_fn=lambda pr, repo=None: [{"body": _comment()}],
        submit_review_result_fn=submit,
    )
    assert outcome.action == ("failed" if failure == "raises" else "still_dispatched")
    assert queue.get_task(task.task_id).status == ("failed" if failure == "raises" else "in_progress")


def test_cloud_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv(cloud._ENV_ENABLED, raising=False)
    assert cloud.cloud_dispatch_enabled() is False


def test_cloud_and_local_review_use_same_server_fix_cascade(tmp_path, monkeypatch):
    """Both results go through one formatter and the same fix cascade."""
    import agent_crew.server as server
    fix_calls = []
    published = []
    monkeypatch.setattr(server, "review_publication_decision",
                        lambda *_a, **_kw: SimpleNamespace(publish=True))
    monkeypatch.setattr(server, "_pipeline_auto_enqueue_fix",
                        lambda queue, task_id, **_kw: fix_calls.append(task_id) or None)
    monkeypatch.setattr("agent_crew.github.post_review_comment",
                        lambda **kw: published.append(kw) or True)

    for cloud_path in (False, True):
        queue = TaskQueue(str(tmp_path / ("cloud.db" if cloud_path else "local.db")))
        task = _review(queue)
        app = create_app(db_path=queue._db_path, project="agent_crew",
                         watchdog_disabled=True)
        with TestClient(app) as client:
            def submit(task_id, result, **_kw):
                response = client.post(
                    f"/tasks/{task_id}/result", json=result.__dict__,
                    headers={"X-Agent-Crew-Project": "agent_crew"})
                assert response.status_code == 200, response.text
                return response.json()

            if cloud_path:
                outcome = cloud.reconcile_cloud_dispatch(
                    queue, task,
                    pr_comments_fn=lambda pr, repo=None: [
                        {"body": _comment("request_changes", findings=f"- {FINDING}\n")}],
                    submit_review_result_fn=submit,
                )
                assert outcome.action == "review_completed"
            else:
                result = cloud.parse_cloud_review_comment(
                    _comment("request_changes", findings=f"- {FINDING}\n"),
                    task_id=task.task_id, reviewed_sha=SHA, pr_number=PR)
                submit(task.task_id, result)
        assert queue.get_task(task.task_id).status == "completed"

    assert fix_calls == ["review-712", "review-712"]
    assert len(published) == 2
    assert published[0] == published[1]
