"""One place decides whether an approved review gets a test row (#1329 B, C).

The case numbers are those of the task for this change.
"""
import json
import logging
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, post_review, testing_policy, union_tests
from agent_crew.pipeline import auto_enqueue_test
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import PausedError
from agent_crew.server import coordinator_notice_once, create_app
from agent_crew.union_tests import InvalidConstituentsError
from tests.unit.test_issue_1148_union_supersede import (  # noqa: F401
    add_test,
    union_task,
)
from tests.unit.test_issue_1148_union_supersede import (
    setup as setup,
)

REPO = "example/project"
OTHER = "d" * 40
SQUASH, TIP = "5" * 40, "7" * 40
DAY = 24 * 3600.0


class Crew:
    def __init__(self, queue, shas, base):
        self.queue, self.base = queue, base
        self.first, self.second, self.union, self.divergent = shas
        self.sent = []
        self.state = {}

    def setting(self, text):
        path = self.base / "project" / "test_scope.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text if isinstance(text, str) else json.dumps(text))

    def batch(self):
        self.setting({"post_review_test": "batch"})

    def approve(self, name, pr, sha, **context):
        """An approved review of PR ``pr`` at ``sha``."""
        self.queue.enqueue(TaskRequest(
            task_id=name, task_type="review", description="review", branch=f"pr-{pr}",
            project="project", pr_number=pr,
            context={"reviewed_sha": sha, "pr_number": pr, "repo": REPO, **context}))
        self.queue.submit_result(name, TaskResult(
            task_id=name, status="completed", summary="approved", verdict="approve",
            findings=[], pr_number=pr))
        return name

    def cascade(self, name, state="open"):
        return auto_enqueue_test(self.queue, name, repo=REPO, server_project="project",
                                 pr_state_fn=lambda _: state,
                                 coordinator_notify_fn=self._deliver)

    def review(self, name, pr, sha, **context):
        return self.cascade(self.approve(name, pr, sha, **context))

    def events(self, name, event):
        return [e for e in self.queue.get_exec_state(name)["events"] if e["event"] == event]

    def _deliver(self, message):
        self.sent.append(message)
        return True

    def tick(self, now=None, *, state=None):
        """One watchdog pass; returns the notices it sent."""
        before = len(self.sent)
        post_review.tick(
            self.queue, "project",
            lambda *args: coordinator_notice_once(self.queue, *args, self._deliver),
            now=time.time() if now is None else now,
            state=self.state if state is None else state)
        return self.sent[before:]

    def finish_union(self, status="completed", name="test-union-1006"):
        self.queue.submit_result(name, TaskResult(
            task_id=name, status=status, summary="union", findings=[]))


@pytest.fixture
def crew(setup, tmp_path, monkeypatch):  # noqa: F811
    base = tmp_path / "operator"
    base.mkdir()
    monkeypatch.setenv("AGENT_CREW_BASE", str(base))
    monkeypatch.delenv(testing_policy.ENV_SCOPE, raising=False)
    queue, shas, _ = setup
    return Crew(queue, shas, base)


class Api(dict):
    """Answers by API path, and the paths that were asked for."""

    def __init__(self):
        super().__init__()
        self.asked = []


@pytest.fixture
def gh(monkeypatch):
    """GitHub answers by API path; a path that is not set fails to read."""
    api = Api()
    run = subprocess.run

    def fake(args, **kwargs):
        if args[0] != "gh":
            return run(args, **kwargs)
        assert args[:2] == ["gh", "api"] and kwargs["timeout"] <= 5.0
        api.asked.append(args[2])
        found = args[2] in api
        if not found and kwargs.get("check"):
            raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(
            args, 0 if found else 1, json.dumps(api.get(args[2])), "")

    monkeypatch.setattr(github.subprocess, "run", fake)
    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    return api


def pull(api, number, sha, *, state="open", merged=False, body=""):
    data = {"number": number, "state": state, "merged": merged, "body": body,
            "merged_at": "2026-12-29T02:35:06Z" if merged else None,
            "merge_commit_sha": SQUASH if merged else None,
            "head": {"sha": sha, "ref": f"pr-{number}"},
            "base": {"ref": "main", "repo": {"full_name": REPO}}}
    api[f"repos/{REPO}/pulls/{number}"] = data
    return data


def contains(api, ancestor, head):
    api[f"repos/{REPO}/compare/{ancestor}...{head}?per_page=1"] = {
        "status": "ahead", "base_commit": {"sha": ancestor},
        "merge_base_commit": {"sha": ancestor}}


def trailer(*pairs):
    return "Integration-of: " + " ".join(f"#{pr}@{sha}" for pr, sha in pairs)


def constituents(*pairs):
    return [{"pr": pr, "head_sha": sha} for pr, sha in pairs]


def test_main_case_batch_makes_no_row(crew):
    """Main case: fails on origin/main, where the row is always created."""
    crew.batch()
    assert crew.review("r988", 988, crew.first) is None
    assert crew.queue.get_task("test-r988") is None
    [event] = crew.events("r988", "awaiting_batch")
    assert (event["pr"], event["head"], event["repo"]) == (988, crew.first, REPO)
    assert crew.events("r988", "coordinator_notice") == []


def test_01_row_by_hand_is_admitted_under_batch(crew):
    crew.batch()
    crew.review("r988", 988, crew.first)
    crew.queue.enqueue(TaskRequest(
        task_id="hand", task_type="test", description="P0 that ships alone", branch="pr-988",
        project="project", pr_number=988,
        context={"reviewed_sha": crew.first, "repo": REPO, "prev_task_id": "r988"}))
    assert crew.queue.get_task("hand").status == "pending"


def test_02_overdue_list_is_sent_once_until_a_new_pr_and_head(crew, gh):
    crew.batch()
    for pr, sha in [(988, crew.first), (989, crew.second)]:
        pull(gh, pr, sha)
        crew.review(f"r{pr}", pr, sha)
    now = time.time()
    assert crew.tick(now + DAY - 60) == []
    [notice] = crew.tick(now + DAY + 60)
    assert "kind=awaiting_batch_overdue" in notice and " fix: " in notice
    assert f"#988@{crew.first[:8]}" in notice and f"#989@{crew.second[:8]}" in notice
    # Unchanged, after a restart, shorter, and approved again at the same head: not sent.
    assert crew.tick(now + 2 * DAY) == []
    assert crew.tick(now + 2 * DAY, state={}) == []
    pull(gh, 989, crew.second, state="closed")
    crew.queue.record_post_review_outcome(
        "r988-again", "awaiting_batch", pr=988, head=crew.first, repo=REPO)
    assert crew.tick(now + 3 * DAY, state={}) == []
    # A new PR and head: the whole open list again.
    pull(gh, 990, crew.divergent)
    crew.review("r990", 990, crew.divergent)
    [notice] = crew.tick(now + 4 * DAY)
    assert f"#990@{crew.divergent[:8]}" in notice and f"#988@{crew.first[:8]}" in notice
    assert "#989@" not in notice
    assert all(crew.queue.get_task(f"test-r{pr}") is None for pr in (988, 989, 990))


def test_02_long_list_names_every_pr_in_the_end(crew, gh):
    crew.batch()
    for pr in range(1000, 1060):
        pull(gh, pr, crew.first)
        crew.review(f"r{pr}", pr, crew.first)
    later, sent = time.time() + 2 * DAY, []
    for _ in range(4):
        sent += crew.tick(later)
    assert all(len(message) <= 1000 for message in sent)
    assert all(any(f"#{pr}@{crew.first[:8]}" in m for m in sent) for pr in range(1000, 1060))
    assert crew.tick(later) == []


def test_02_a_failed_read_counts_as_open(crew, gh):
    crew.batch()
    crew.review("r988", 988, crew.first)
    assert len(crew.tick(time.time() + 2 * DAY)) == 1
    assert crew.events("r988", "awaiting_batch_closed") == []


@pytest.mark.parametrize("case, open_after", [
    ("failed_or_taken_out", True), ("closed_unmerged", True), ("short_sha", True),
    ("other_head", True), ("merged", False), ("merged_after_a_closed_batch", False),
])
def test_03_only_a_merged_integration_pr_closes_an_entry(crew, gh, case, open_after):
    crew.batch()
    crew.review("r988", 988, crew.first)
    pull(gh, 988, crew.first)
    named = {"short_sha": crew.first[:8], "other_head": OTHER}.get(case, crew.first)
    merged = case != "closed_unmerged"
    batch = pull(gh, 1006, crew.union, state="closed", merged=merged, body=trailer((988, named)))
    old = pull(gh, 1005, OTHER, state="closed", body=trailer((988, crew.first)))
    gh[f"repos/{REPO}/commits/{crew.first}/pulls"] = {
        "failed_or_taken_out": [], "merged_after_a_closed_batch": [old, batch]}.get(case, [batch])
    gh[f"repos/{REPO}/commits/{SQUASH}/pulls"] = [batch]
    gh[f"repos/{REPO}/branches/main"] = {"name": "main", "commit": {"sha": TIP}}
    contains(gh, crew.first, crew.union)
    contains(gh, SQUASH, TIP)
    assert len(crew.tick(time.time() + 2 * DAY)) == open_after
    closed = crew.events("r988", "awaiting_batch_closed")
    assert [e["reason"] for e in closed] == ([] if open_after else ["landed"])


def test_04_a_new_head_gets_its_own_entry(crew, gh):
    crew.batch()
    crew.review("r988", 988, crew.first)
    pull(gh, 988, crew.second)
    now = time.time()
    # Open at another head: the old entry is not listed for it.
    assert crew.tick(now + 2 * DAY) == []
    crew.review("r988-new", 988, crew.second)
    assert crew.events("r988-new", "awaiting_batch")[0]["head"] == crew.second
    [notice] = crew.tick(now + 4 * DAY)
    assert f"#988@{crew.second[:8]}" in notice and crew.first[:8] not in notice


@pytest.mark.parametrize("text", [
    None, "{broken", "[]", '{"post_review_test": "never"}', '{"post_review_test": ["batch"]}',
    '{"post_review_test": null}'])
def test_05_missing_or_invalid_setting_means_row(crew, text):
    if text is not None:
        crew.setting(text)
    assert crew.review("r988", 988, crew.first) == "test-r988"
    assert crew.queue.get_task("test-r988").status == "pending"


@pytest.mark.parametrize("value", ["batch", "never", 7])
def test_05_setting_does_not_change_test_selection(crew, value, caplog):
    scope = {"targeted": ["python3 -m pytest {paths} -q"]}
    crew.setting(scope)
    plain = testing_policy.load_scope(project="project")
    crew.setting({**scope, "post_review_test": value})
    with caplog.at_level(logging.WARNING):
        assert testing_policy.load_scope(project="project") == plain
    assert caplog.records == []


def test_06_pending_rows_are_listed_once_and_kept(crew):
    assert crew.review("r988", 988, crew.first) == "test-r988"
    add_test(crew.queue, "hand", 989, crew.second)
    assert crew.tick() == []
    crew.batch()
    [notice] = crew.tick()
    assert "kind=batch_switch_pending" in notice and f"#988@{crew.first[:8]}" in notice
    assert "#989@" not in notice  # a row made by hand is not the cascade's
    assert crew.tick() == [] and crew.tick(state={}) == []
    assert {crew.queue.get_task(t).status for t in ("test-r988", "hand")} == {"pending"}


def test_07_repeated_pass_makes_no_row_and_no_second_event(crew):
    crew.batch()
    crew.review("r988", 988, crew.first)
    assert crew.queue.has_successor("r988")
    assert crew.cascade("r988") is None
    assert crew.queue.get_task("test-r988") is None
    assert len(crew.events("r988", "awaiting_batch")) == 1


def test_07_result_route_and_watchdog_under_batch(crew, monkeypatch):
    """Through the server: result, replayed result and a real watchdog pass."""
    monkeypatch.setattr("agent_crew.pipeline.pr_is_actionable", lambda *a, **k: (True, "open"))
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **k: crew.first)
    monkeypatch.setattr(github, "post_review_comment", lambda *a, **k: True)
    crew.batch()
    app = create_app(crew.queue.db_path, project="project", watchdog_disabled=True,
                     anomaly_disabled=True, coordinator_notify_fn=crew._deliver)
    crew.queue.enqueue(TaskRequest(
        task_id="r988", task_type="review", description="review", branch="pr-988",
        project="project", pr_number=988,
        context={"reviewed_sha": crew.first, "pr_number": 988, "repo": REPO}))
    body = {"task_id": "r988", "status": "completed", "verdict": "approve", "findings": [],
            "summary": "Reviewed the whole change at the pinned head; no findings remain.",
            "pr_number": 988}
    with crew.queue._connect() as conn:
        conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id='r988'")
    nonce = crew.queue.record_dispatch("r988", channel="api", agent="claude", target="test")
    body["executor_binding"] = {"nonce": nonce}
    with TestClient(app) as client:
        response = client.post("/tasks/r988/result", json=body)
        assert response.status_code == 200, response.text
        client.post("/tasks/r988/result", json=body)
        app.state.watchdog_tick(time.time())
    assert crew.queue.get_task("test-r988") is None
    assert len(crew.events("r988", "awaiting_batch")) == 1
    assert not any("lineage_end" in message for message in crew.sent)


def test_08_next_row_gets_the_answer_of_a_cancelled_test_row(crew):
    """The next root on the issue, after the approval of the first."""
    from agent_crew.lineage_human_gate import LineageHumanGateError

    def next_row(issue):
        try:
            return crew.queue.enqueue(TaskRequest(
                task_id=f"next-{issue}", task_type="implement", description="next",
                branch=f"next-{issue}", project="project",
                context={"repo": REPO, "issue": issue, "risk_tier": 1})).replace(str(issue), "N")
        except LineageHumanGateError as exc:
            return exc.reason

    def chain(issue, pr):
        crew.queue.enqueue(TaskRequest(
            task_id=f"impl-{issue}", task_type="implement", description="build",
            branch=f"pr-{pr}", project="project", pr_number=pr,
            context={"repo": REPO, "issue": issue, "risk_tier": 1}))
        crew.queue.submit_result(f"impl-{issue}", TaskResult(
            task_id=f"impl-{issue}", status="completed", summary="built", findings=[],
            pr_number=pr))
        return crew.review(f"r{issue}", pr, crew.first, issue=issue, risk_tier=1,
                           prev_task_id=f"impl-{issue}")

    assert chain(10, 988) == "test-r10"
    crew.queue.cancel("test-r10")
    crew.batch()
    assert chain(20, 989) is None
    assert next_row(10) == next_row(20)


def test_09_setting_in_the_repo_file_is_ignored(crew, tmp_path):
    own = tmp_path / "repo" / ".agent_crew" / "test_scope.json"
    own.parent.mkdir()
    own.write_text('{"post_review_test": "batch"}')
    assert crew.review("r988", 988, crew.first) == "test-r988"


@pytest.fixture
def body(monkeypatch):
    """The body of the union PR; ``None`` is a failed read."""
    box = {"text": "", "reads": 0}

    def read(repo, number, **kwargs):
        box["reads"] += 1
        return box["text"]

    monkeypatch.setattr(github, "pull_body", read)
    return box


def bare_union(crew, **context):
    task = union_task(crew.union, [])
    task.context = {"reviewed_sha": crew.union, "repo": REPO, **context}
    return task


def test_10_union_row_is_filled_from_the_pr_body(crew, body):
    crew.review("r988", 988, crew.first)
    body["text"] = "Batch\n\n" + trailer((988, crew.first), (989, crew.second)) + "\n"
    crew.queue.enqueue(bare_union(crew))
    saved = crew.queue.get_task("test-union-1006").context
    assert saved["constituent_prs"] == constituents((988, crew.first), (989, crew.second))
    assert crew.queue.get_task("test-r988").context["cancel_reason"] == (
        "superseded_by_union:test-union-1006")
    # An edited body changes nothing on the row (design case 21).
    body["text"] = trailer((990, crew.first))
    assert crew.queue.get_task("test-union-1006").context == saved


def test_10_a_pr_without_the_line_is_unchanged(crew, body):
    body["text"] = "Refs #988"
    crew.queue.enqueue(bare_union(crew))
    assert "constituent_prs" not in crew.queue.get_task("test-union-1006").context


@pytest.mark.parametrize("text", [
    "Integration-of: #988@388d574a", "Integration-of:",
    trailer((988, "a" * 40)) + "\n" + trailer((989, "b" * 40)),
    trailer((988, "a" * 40), (988, "b" * 40))])
def test_11_malformed_or_doubled_line_is_refused(crew, body, text):
    body["text"] = text
    with pytest.raises(InvalidConstituentsError, match="constituent_prs"):
        crew.queue.enqueue(bare_union(crew))
    assert crew.queue.get_task("test-union-1006") is None


def test_12_failed_read_admits_the_row_and_says_so(crew, body):
    crew.review("r988", 988, crew.first)
    body["text"] = None
    crew.queue.enqueue(bare_union(crew))
    assert "constituent_prs" not in crew.queue.get_task("test-union-1006").context
    assert crew.events("test-union-1006", "constituents_unread")[0]["pr"] == 1006
    assert crew.queue.get_task("test-r988").status == "pending"


@pytest.mark.real_pull_body
def test_12_pull_body_tells_unread_from_empty(gh):
    assert github.pull_body(REPO, 5) is None
    pull(gh, 5, OTHER)["body"] = None
    assert github.pull_body(REPO, 5) == ""


@pytest.mark.parametrize("state", ["pending", "in_progress", "completed"])
def test_13_live_or_passed_union_covers_a_later_approval(crew, state):
    crew.queue.enqueue(union_task(crew.union, constituents((988, crew.first))))
    if state == "completed":
        crew.finish_union()
    elif state == "in_progress":
        with crew.queue._connect() as conn:
            conn.execute("UPDATE tasks SET status='in_progress' WHERE task_id='test-union-1006'")
    assert crew.review("r988", 988, crew.first) is None
    assert crew.cascade("r988") is None
    [event] = crew.events("r988", "covered_by_union")
    assert (event["pr"], event["head"], event["union_task_id"]) == (
        988, crew.first, "test-union-1006")
    assert crew.queue.get_task("test-r988") is None and crew.queue.has_successor("r988")
    assert crew.tick() == []


@pytest.mark.parametrize("end", ["failed", "cancelled"])
def test_14_a_lost_union_covers_nothing(crew, end):
    crew.queue.enqueue(union_task(crew.union, constituents((988, crew.first), (989, crew.second))))
    assert crew.review("r988", 988, crew.first) is None
    if end == "failed":
        crew.finish_union("failed")
    else:
        crew.queue.cancel("test-union-1006")
    # Approved after the loss: a row at once.
    assert crew.review("r989", 989, crew.second) == "test-r989"
    # Covered before the loss: named once, then the cascade can create the row.
    [notice] = crew.tick()
    assert "kind=union_coverage_lost" in notice and f"#988@{crew.first[:8]}" in notice
    assert "#989@" not in notice
    assert crew.tick() == [] and crew.tick(state={}) == []
    assert not crew.queue.has_successor("r988")
    assert crew.cascade("r988") == "test-r988"


@pytest.mark.parametrize("case", ["other_head", "not_ancestor", "other_project", "auto_batch"])
def test_15_union_that_does_not_prove_this_head_makes_a_row(crew, case):
    listed = {"other_head": crew.second, "not_ancestor": crew.divergent}.get(case, crew.first)
    sha = crew.divergent if case == "not_ancestor" else crew.first
    crew.queue.enqueue(union_task(crew.union, constituents((988, listed))))
    if case == "auto_batch":
        crew.queue.patch_context("test-union-1006", {"auto_batch_sources": ["x"]})
    if case == "other_project":
        with crew.queue._connect() as conn:
            conn.execute("UPDATE tasks SET project='other' WHERE task_id='test-union-1006'")
    assert crew.review("r988", 988, sha) == "test-r988"


def test_16_terminal_pr_and_stop_are_unchanged(crew, monkeypatch):
    def outcome(prefix, sha):
        seen = []
        crew.approve(prefix + "merged", 989, sha)
        seen.append(crew.cascade(prefix + "merged", state="merged"))
        seen.append(crew.queue.get_task(prefix + "merged").context.get("lineage_terminal_reason"))
        crew.approve(prefix + "stop", 990, sha)
        with monkeypatch.context() as patch:
            patch.setattr(crew.queue, "_stop_active_in_txn", lambda *a, **k: True)
            with pytest.raises(PausedError):
                crew.cascade(prefix + "stop")
        for name in ("merged", "stop"):
            assert crew.events(prefix + name, "awaiting_batch") == []
        return seen

    row = outcome("a-", crew.first)
    crew.batch()
    assert outcome("b-", crew.second) == row
    assert row[0] is None and "merged" in row[1]
    # The replay after STOP records the entry.
    assert crew.cascade("b-stop") is None
    assert len(crew.events("b-stop", "awaiting_batch")) == 1


def test_16_tier3_review_waits_at_its_gate(crew, monkeypatch):
    from agent_crew import pipeline
    contract = pipeline._review_cascade_contract

    def enforced(*args):
        from dataclasses import replace
        return replace(contract(*args), enforced=True, human_gate_required=True)

    monkeypatch.setattr(pipeline, "_review_cascade_contract", enforced)
    crew.batch()
    assert crew.review("r988", 988, crew.first, risk_tier=3) is None
    assert [g.id for g in crew.queue.list_gates()] == ["risk-tier3-test-r988"]
    assert crew.events("r988", "awaiting_batch") == []


def test_17_integration_pr_in_a_batch_project_gets_no_row(crew, body):
    body["text"] = trailer((988, crew.first))
    crew.queue.enqueue(union_task(crew.union, constituents((988, crew.first))))
    crew.batch()
    assert crew.review("r1007", 1007, crew.union) is None
    # A covered PR waits for the batch too: covered_by_union is for "row" projects.
    assert crew.review("r988", 988, crew.first) is None
    for name in ("r1007", "r988"):
        assert len(crew.events(name, "awaiting_batch")) == 1
        assert crew.events(name, "covered_by_union") == []


def test_listing_uses_the_index_on_the_event_name(crew):
    with crew.queue._connect() as conn:
        plan = [row[3] for row in conn.execute(
            "EXPLAIN QUERY PLAN SELECT e.task_id, e.at, e.fields FROM task_exec_events e "
            "WHERE e.event=? AND NOT EXISTS (SELECT 1 FROM task_exec_events c "
            "WHERE c.task_id=e.task_id AND c.event=?) ORDER BY e.event_id", ("a", "b"))]
    print("\n".join(plan))
    assert any("idx_task_exec_events_event" in step for step in plan)
    assert not any(step.startswith("SCAN") for step in plan)


def test_a_covering_check_reads_git_outside_the_write_lock(crew, monkeypatch):
    crew.queue.enqueue(union_task(crew.union, constituents((988, crew.first))))
    crew.approve("r988", 988, crew.first)
    proven = union_tests._is_ancestor

    def probe(*args):
        with crew.queue._connect() as conn:
            conn.execute("PRAGMA busy_timeout=0")
            conn.execute("BEGIN IMMEDIATE")
            conn.rollback()
        return proven(*args)

    monkeypatch.setattr(union_tests, "_is_ancestor", probe)
    assert crew.cascade("r988") is None
    assert crew.events("r988", "covered_by_union")


def squash_landed(api, pr, sha):
    """A squashed batch carried ``pr`` at ``sha``; the leaf PR itself stays open."""
    pull(api, pr, sha)
    batch = pull(api, 1006, OTHER, state="closed", merged=True, body=trailer((pr, sha)))
    api[f"repos/{REPO}/commits/{sha}/pulls"] = [batch]
    api[f"repos/{REPO}/commits/{SQUASH}/pulls"] = [batch]
    api[f"repos/{REPO}/branches/main"] = {"name": "main", "commit": {"sha": TIP}}
    contains(api, sha, OTHER)
    contains(api, SQUASH, TIP)


def entry(crew, name, pr, sha, number, repo=REPO):
    """An open entry on a review row; two reviews of one PR head are not admitted."""
    crew.approve(name, number, crew.divergent)
    crew.queue.record_post_review_outcome(name, "awaiting_batch", pr=pr, head=sha, repo=repo)


def closed(crew, name):
    return [e["reason"] for e in crew.events(name, "awaiting_batch_closed")]


def stale_rebased_pr_landed(crew, gh, now):
    crew.batch()
    crew.review("r1", 988, crew.first)
    crew.review("r2", 988, crew.second)
    entry(crew, "r2-again", 988, crew.second, 2000)
    squash_landed(gh, 988, crew.second)
    crew.tick(now + 2 * DAY)
    assert closed(crew, "r1") == ["superseded"]
    assert closed(crew, "r2") == closed(crew, "r2-again") == ["landed"]
    # Nothing is left to read, also when GitHub is down.
    gh.clear()
    gh.asked.clear()
    crew.tick(now + 3 * DAY)
    crew.tick(now + 4 * DAY, state={})


def stale_next_approval_got_a_row(crew, gh, now):
    crew.batch()
    crew.review("r1", 988, crew.first)
    crew.setting({"post_review_test": "row"})
    assert crew.review("r2", 988, crew.second) == "test-r2"
    gh.asked.clear()  # admission of test-r2 read its own PR
    crew.tick(now + 2 * DAY)
    assert closed(crew, "r1") == ["superseded"]


def stale_moved_then_unread(crew, gh, now):
    crew.batch()
    crew.review("r1", 988, crew.first)
    pull(gh, 988, crew.second)
    crew.tick(now + 2 * DAY)
    assert closed(crew, "r1") == []
    gh.clear()
    gh.asked.clear()
    crew.tick(now + 3 * DAY)
    assert gh.asked == [f"repos/{REPO}/pulls/988"]
    gh.asked.clear()


def stale_coverage(crew, gh, now):
    crew.queue.enqueue(union_task(crew.union, constituents((988, crew.first))))
    assert crew.review("r1", 988, crew.first) is None
    assert crew.review("r2", 988, crew.second) == "test-r2"
    gh.asked.clear()
    crew.finish_union("failed")
    crew.tick(now)


def stale_review_replayed(crew, gh, now):
    crew.batch()
    crew.review("r1", 988, crew.first)
    crew.review("r2", 988, crew.second)
    crew.tick(now)
    assert closed(crew, "r1") == ["superseded"]
    assert crew.queue.has_successor("r1") and crew.cascade("r1") is None
    crew.tick(now)
    assert crew.queue.get_task("test-r1") is None
    assert len(crew.events("r1", "awaiting_batch")) == 1


def foreign_union_repo(crew, gh, now):
    crew.queue.enqueue(bare_union(crew, repo="foreign/repo"))
    assert "constituent_prs" not in crew.queue.get_task("test-union-1006").context
    assert crew.events("test-union-1006", "constituents_unread")


def foreign_union_project(crew, gh, now):
    task = bare_union(crew)
    task.project = "other"
    crew.queue.enqueue(task)  # refused only while admission is enforced; never read
    assert "constituent_prs" not in crew.queue.get_task("test-union-1006").context


def foreign_union_unknown_repos(crew, gh, now):
    crew.queue._project_repos = []
    crew.queue.enqueue(bare_union(crew))
    assert crew.events("test-union-1006", "constituents_unread")


def foreign_overdue_entry(crew, gh, now):
    entry(crew, "r1", 988, crew.first, 2000, repo="foreign/repo")
    assert len(crew.tick(now + 2 * DAY)) == 1  # not provable, so it stays open and is named
    crew.sent.clear()


@pytest.mark.real_pull_body
@pytest.mark.parametrize("place", [
    stale_rebased_pr_landed, stale_next_approval_got_a_row, stale_moved_then_unread,
    stale_coverage, stale_review_replayed, foreign_union_repo, foreign_union_project,
    foreign_union_unknown_repos, foreign_overdue_entry], ids=lambda place: place.__name__)
def test_no_read_or_notice_for_a_stale_or_foreign_pr_head(crew, gh, place):
    """One row per place that reads GitHub or sends a notice about a PR head."""
    place(crew, gh, time.time())
    assert gh.asked == []
    assert crew.sent == []


def test_a_second_approval_of_a_head_keeps_the_first_clock(crew, gh):
    crew.batch()
    pull(gh, 988, crew.second)
    for number, sha in [(1, crew.first), (2, crew.second), (3, crew.second)]:
        entry(crew, f"r{number}", 988, sha, 2000 + number)
    now = time.time()
    with crew.queue._connect() as conn:
        for name, age in [("r1", 3 * DAY), ("r2", DAY + 60), ("r3", 0)]:
            conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? AND event=?",
                         (now - age, name, "awaiting_batch"))
    [notice] = crew.tick(now)
    assert f"#988@{crew.second[:8]}" in notice and crew.first[:8] not in notice
