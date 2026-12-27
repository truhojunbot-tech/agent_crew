"""#1439: approvals survive a clean rebase/update-branch via git patch-id."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, pause, script_tester as st
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.github import (
    independent_review_succeeded as real_consumer,
    publish_independent_review_status as real_publish,
)
from agent_crew.patch_id import (
    PATCH_ID_CARRIED_EVENT,
    PATCH_ID_CARRY_ENV,
    compute_patch_id,
    patch_id_carry_enabled,
)
from agent_crew.pipeline import auto_enqueue_review, review_publication_decision
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import DuplicateReviewError, TaskQueue
from agent_crew.server import create_app
from tests.dispatch_provenance import record_dispatch_provenance


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "GIT_AUTHOR_NAME": "Test Bot",
        "GIT_AUTHOR_EMAIL": "bot@example.com",
        "GIT_COMMITTER_NAME": "Test Bot",
        "GIT_COMMITTER_EMAIL": "bot@example.com",
    }
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, env=env, timeout=30,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc


def _rev(cwd: Path, ref: str = "HEAD") -> str:
    return _git(cwd, "rev-parse", ref).stdout.strip()


def _commit_file(cwd: Path, rel: str, content: str, msg: str) -> str:
    target = cwd / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    _git(cwd, "add", rel)
    _git(cwd, "commit", "-m", msg)
    return _rev(cwd)


@pytest.fixture(scope="module")
def git_scenarios(tmp_path_factory):
    """Build a real git repo covering clean update-branch, clean rebase,
    conflict-resolved merge, extra commit, empty diff, and orphan history."""
    repo = tmp_path_factory.mktemp("repo_1439") / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "bot@example.com")
    m0 = _commit_file(repo, "shared.py", "BASE = 1\n", "m0: initial")
    _commit_file(repo, "feature.py", "def f():\n    return 1\n", "m0b: feature base")
    m0 = _rev(repo)

    # Feature branch from m0: modifies feature.py
    _git(repo, "checkout", "-b", "feat/clean")
    pr_head_old = _commit_file(repo, "feature.py", "def f():\n    return 2\n", "pr: change f")

    # Advance main with a disjoint change
    _git(repo, "checkout", "main")
    m1 = _commit_file(repo, "other.py", "OTHER = 1\n", "m1: disjoint main change")

    # 1. Clean update-branch merge of main into PR branch
    _git(repo, "checkout", "-b", "feat/merged", pr_head_old)
    _git(repo, "merge", "--no-edit", "main")
    pr_head_merged = _rev(repo)

    # 2. Clean rebase of PR branch onto m1
    _git(repo, "checkout", "-b", "feat/rebased", pr_head_old)
    _git(repo, "rebase", "main")
    pr_head_rebased = _rev(repo)

    # 3. Extra commit on PR branch after clean merge
    _git(repo, "checkout", "-b", "feat/extra", pr_head_merged)
    pr_head_extra = _commit_file(repo, "extra.py", "EXTRA = True\n", "pr: extra commit")

    # 4. Conflict-resolved merge: advance main editing feature.py, then resolve
    _git(repo, "checkout", "-b", "main-conflict", m1)
    m_conflict = _commit_file(repo, "feature.py", "def f():\n    return 10\n", "main: edit feature.py")
    _git(repo, "checkout", "-b", "feat/conflict", pr_head_old)
    merge_proc = _git(repo, "merge", "--no-edit", "main-conflict", check=False)
    assert merge_proc.returncode != 0
    (repo / "feature.py").write_text("def f():\n    return 12\n")
    _git(repo, "add", "feature.py")
    _git(repo, "commit", "-m", "resolve conflict")
    pr_head_conflict = _rev(repo)

    # 5. Empty diff branch (identical tree to main)
    _git(repo, "checkout", "-b", "feat/empty", m1)
    _git(repo, "commit", "--allow-empty", "-m", "empty commit")
    pr_head_empty = _rev(repo)

    # 6. Orphan branch (missing merge-base with main)
    _git(repo, "checkout", "--orphan", "feat/orphan")
    _git(repo, "rm", "-rf", ".")
    pr_head_orphan = _commit_file(repo, "orphan.py", "ORPHAN = 1\n", "orphan commit")

    _git(repo, "checkout", "main")
    return {
        "repo": repo,
        "m0": m0,
        "m1": m1,
        "m_conflict": m_conflict,
        "pr_head_old": pr_head_old,
        "pr_head_merged": pr_head_merged,
        "pr_head_rebased": pr_head_rebased,
        "pr_head_extra": pr_head_extra,
        "pr_head_conflict": pr_head_conflict,
        "pr_head_empty": pr_head_empty,
        "pr_head_orphan": pr_head_orphan,
    }


def _events(queue: TaskQueue, event: str, task_id: str | None = None) -> list[dict]:
    with sqlite3.connect(queue._db_path) as db:
        db.row_factory = sqlite3.Row
        if task_id is None:
            rows = db.execute(
                "SELECT task_id, event, fields FROM task_exec_events WHERE event=? ORDER BY event_id",
                (event,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT task_id, event, fields FROM task_exec_events WHERE task_id=? AND event=? ORDER BY event_id",
                (task_id, event),
            ).fetchall()
    return [{"task_id": r["task_id"], "event": r["event"], **json.loads(r["fields"])} for r in rows]


def _make_queue(tmp_path: Path, repo: Path | None = None) -> TaskQueue:
    q = TaskQueue(str(tmp_path / "tasks.db"))
    if repo is not None:
        q.repo_path_resolver = lambda: str(repo)
    return q


def _approve_review(q: TaskQueue, *, impl_id="impl-1", review_id="rev-1", pr=1439,
                    head: str, patch_id: str | None, repo_slug="owner/repo",
                    author_agent="gemini", reviewer_agent="chatgpt"):
    q.enqueue(TaskRequest(task_id=impl_id, task_type="implement", description="impl",
                          branch="feat/clean", project="demo",
                          context={"risk_tier": 1, "pr_number": pr, "repo": repo_slug}))
    q.record_attribution(impl_id, project="demo", agent=author_agent,
                         role="implementer", task_type="implement")
    q.submit_result(impl_id, TaskResult(
        task_id=impl_id, status="completed", summary="implemented",
        branch="feat/clean", commit=head, pr_number=pr,
    ))
    rev_ctx = {"risk_tier": 1, "prev_task_id": impl_id, "pr_number": pr,
               "repo": repo_slug, "reviewed_sha": head, "base_branch": "main"}
    if patch_id is not None:
        rev_ctx["patch_id"] = patch_id
    q.enqueue(TaskRequest(task_id=review_id, task_type="review", description="review",
                          branch="feat/clean", project="demo", context=rev_ctx))
    q.record_attribution(review_id, project="demo", agent=reviewer_agent,
                         role="reviewer", task_type="review")
    q.submit_result(review_id, TaskResult(
        task_id=review_id, status="completed", summary="LGTM",
        verdict="approve", findings=[], pr_number=pr,
    ))
    if patch_id is None:
        # Simulate a legacy review stored before #1439 (no patch_id or provenance).
        with sqlite3.connect(q._db_path) as db:
            raw = db.execute("SELECT context FROM tasks WHERE task_id=?", (review_id,)).fetchone()[0]
            ctx_obj = json.loads(raw)
            ctx_obj.pop("patch_id", None)
            ctx_obj.pop("patch_id_provenance", None)
            db.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(ctx_obj), review_id))
            db.commit()


# ── 1. compute_patch_id + flag tests ─────────────────────────────────────────

def test_compute_patch_id_identities_and_fail_closed(git_scenarios, tmp_path):
    s = git_scenarios
    repo = str(s["repo"])
    pid_old = compute_patch_id(repo, s["pr_head_old"], base_ref="main")
    pid_merged = compute_patch_id(repo, s["pr_head_merged"], base_ref="main")
    pid_rebased = compute_patch_id(repo, s["pr_head_rebased"], base_ref="main")
    pid_extra = compute_patch_id(repo, s["pr_head_extra"], base_ref="main")
    pid_conflict = compute_patch_id(repo, s["pr_head_conflict"], base_ref=s["m_conflict"])

    assert pid_old is not None and len(pid_old) == 40
    assert pid_merged == pid_old
    assert pid_rebased == pid_old
    assert pid_extra is not None and pid_extra != pid_old
    assert pid_conflict is not None and pid_conflict != pid_old

    # Failure cases: empty diff / missing merge-base / git error -> None (fail closed)
    assert compute_patch_id(repo, s["pr_head_empty"], base_ref="main") is None
    assert compute_patch_id(repo, s["pr_head_orphan"], base_ref="main") is None
    assert compute_patch_id(str(tmp_path / "not-a-repo"), s["pr_head_old"], base_ref="main") is None
    assert compute_patch_id(repo, "0" * 40, base_ref="main") is None
    assert compute_patch_id(repo, "not-a-sha", base_ref="main") is None


def test_patch_id_carry_flag_default_and_rollback(monkeypatch):
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    assert patch_id_carry_enabled() is True
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "1")
    assert patch_id_carry_enabled() is True
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    assert patch_id_carry_enabled() is False
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "invalid")
    assert patch_id_carry_enabled() is False


# ── 2. DUPLICATE_REVIEW carry & refusal cases (queue.py:1548) ───────────────

def test_duplicate_review_carries_clean_update_branch_and_records_event(
    git_scenarios, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    q = _make_queue(tmp_path, s["repo"])
    pid = compute_patch_id(str(s["repo"]), s["pr_head_old"], base_ref="main")
    _approve_review(q, head=s["pr_head_old"], patch_id=pid)

    with pytest.raises(DuplicateReviewError) as exc:
        q.enqueue(TaskRequest(
            task_id="rev-after-merge", task_type="review", description="re-review",
            branch="feat/merged", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["pr_head_merged"], "base_branch": "main"},
        ))
    assert exc.value.existing_task_id == "rev-1"
    assert exc.value.carried is not None
    assert exc.value.carried["old_head"] == s["pr_head_old"]
    assert exc.value.carried["new_head"] == s["pr_head_merged"]
    assert exc.value.carried["patch_id"] == pid
    # No new review row created
    assert q.get_task("rev-after-merge") is None
    # Typed event recorded with old head, new head and patch_id
    carried_events = _events(q, PATCH_ID_CARRIED_EVENT, "rev-1")
    assert len(carried_events) == 1
    assert carried_events[0]["old_head"] == s["pr_head_old"]
    assert carried_events[0]["new_head"] == s["pr_head_merged"]
    assert carried_events[0]["patch_id"] == pid


@pytest.mark.parametrize("case", ["extra_commit", "conflict_merge", "empty_diff", "orphan", "flag_0", "legacy"])
def test_duplicate_review_refuses_carry_on_failure_cases(
    git_scenarios, tmp_path, monkeypatch, case
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    q = _make_queue(tmp_path, s["repo"])
    pid = compute_patch_id(str(s["repo"]), s["pr_head_old"], base_ref="main")
    _approve_review(q, head=s["pr_head_old"], patch_id=None if case == "legacy" else pid)

    base_branch = "main"
    if case == "extra_commit":
        new_head = s["pr_head_extra"]
    elif case == "conflict_merge":
        new_head = s["pr_head_conflict"]
        base_branch = "main-conflict"
    elif case == "empty_diff":
        new_head = s["pr_head_empty"]
    elif case == "orphan":
        new_head = s["pr_head_orphan"]
    elif case == "flag_0":
        monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
        new_head = s["pr_head_merged"]
    else:  # legacy
        new_head = s["pr_head_merged"]

    # Carry MUST be refused -> new review row is admitted
    q.enqueue(TaskRequest(
        task_id="rev-new", task_type="review", description="review new head",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": new_head, "base_branch": base_branch},
    ))
    assert q.get_task("rev-new") is not None
    assert _events(q, PATCH_ID_CARRIED_EVENT) == []


def test_duplicate_review_does_not_block_test_task_on_new_head(
    git_scenarios, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    s = git_scenarios
    q = _make_queue(tmp_path, s["repo"])
    pid = compute_patch_id(str(s["repo"]), s["pr_head_old"], base_ref="main")
    _approve_review(q, head=s["pr_head_old"], patch_id=pid)
    q.enqueue(TaskRequest(
        task_id="test-old", task_type="test", description="test old",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    q.submit_result("test-old", TaskResult(task_id="test-old", status="completed",
                                           summary="PASS", pr_number=1439))
    # One test on the new head MUST be allowed even though patch_id matches
    q.enqueue(TaskRequest(
        task_id="test-new", task_type="test", description="test new",
        branch="feat/merged", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["pr_head_merged"], "patch_id": pid},
    ))
    assert q.get_task("test-new") is not None


# ── 3. Test receipt + test_pass_for_head (conformance_gate.py:97) ───────────

def _run_fake_green_script_test(repo: Path, base_sha: str, head_sha: str,
                                tmp_path: Path, monkeypatch) -> dict:
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "slot"))
    monkeypatch.setattr(st, "cap_xdist_workers", lambda cmd, env, cap, **kw: (cmd, env, {}))
    return st.run_script_test(
        str(repo), base_sha=base_sha, head_sha=head_sha,
        state={"test_command": "pytest tests"},
        cache_dir=str(tmp_path / "cache"),
        runner=lambda *a, **kw: st.RunOutcome(0, counts={"passed": 5}),
    )


def test_receipt_stores_patch_id_and_test_pass_carries_same_merge_tree(
    git_scenarios, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref=s["m1"])

    # Run script test on (m1, pr_head_old) -> tree is merge(m1, pr_head_old)
    record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_old"], tmp_path, monkeypatch)
    assert record["patch_id"] == pid
    assert record["receipt"]["patch_id"] == pid

    # Expected receipt for clean update-branch head pr_head_merged on m1 has SAME tree_hash and SAME patch_id!
    expected_new = st.expected_receipt(str(repo), s["m1"], s["pr_head_merged"],
                                       {"test_command": "pytest tests"})
    assert expected_new["patch_id"] == pid
    assert expected_new["tree_hash"] == record["receipt"]["tree_hash"]
    assert st.validate_receipt(record, expected_new) == ""

    q = _make_queue(tmp_path, repo)
    _approve_review(q, head=s["pr_head_old"], patch_id=pid)
    q.enqueue(TaskRequest(
        task_id="test-old", task_type="test", description="test",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    q.submit_result("test-old", TaskResult(
        task_id="test-old", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": record},
    ))

    refusal = {}
    assert has_pass(q, "rev-1", 1439, s["pr_head_merged"],
                    expected=expected_new, refusal=refusal) is True
    carried = _events(q, PATCH_ID_CARRIED_EVENT, "rev-1")
    assert any(e["old_head"] == s["pr_head_old"] and e["new_head"] == s["pr_head_merged"]
               and e["patch_id"] == pid for e in carried)

    # Flag 0 restores exact-head binding
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    refusal_off = {}
    assert has_pass(q, "rev-1", 1439, s["pr_head_merged"],
                    expected=expected_new, refusal=refusal_off) is False


def test_test_pass_refuses_stale_merge_tree_and_accepts_retest_without_new_review(
    git_scenarios, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref="main")

    # Old test ran on (m0, pr_head_old) BEFORE main moved to m1
    old_record = _run_fake_green_script_test(repo, s["m0"], s["pr_head_old"], tmp_path, monkeypatch)
    expected_new = st.expected_receipt(str(repo), s["m1"], s["pr_head_merged"],
                                       {"test_command": "pytest tests"})
    assert old_record["receipt"]["tree_hash"] != expected_new["tree_hash"]

    q = _make_queue(tmp_path, repo)
    _approve_review(q, head=s["pr_head_old"], patch_id=pid)
    q.enqueue(TaskRequest(
        task_id="test-m0", task_type="test", description="test m0",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    q.submit_result("test-m0", TaskResult(
        task_id="test-m0", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": old_record},
    ))

    # Stale merge tree MUST NOT count
    refusal = {}
    assert has_pass(q, "rev-1", 1439, s["pr_head_merged"],
                    expected=expected_new, refusal=refusal) is False
    assert refusal["reason"] in ("base_changed", "tree_hash_mismatch")

    # Now ONE test runs on (m1, pr_head_merged), still linked to rev-1 (NO new review!)
    new_record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_merged"], tmp_path, monkeypatch)
    q.enqueue(TaskRequest(
        task_id="test-m1", task_type="test", description="test m1",
        branch="feat/merged", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["pr_head_merged"], "patch_id": pid},
    ))
    q.submit_result("test-m1", TaskResult(
        task_id="test-m1", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": new_record},
    ))

    assert has_pass(q, "rev-1", 1439, s["pr_head_merged"],
                    expected=expected_new, refusal=refusal) is True


def test_legacy_receipt_without_patch_id_never_carries(git_scenarios, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    repo = s["repo"]
    record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_old"], tmp_path, monkeypatch)
    # Strip patch_id to simulate a legacy receipt
    record.pop("patch_id", None)
    record["receipt"].pop("patch_id", None)
    record["receipt"]["digest"] = st._receipt_digest(
        {k: v for k, v in record["receipt"].items() if k != "digest"})
    expected_new = st.expected_receipt(str(repo), s["m1"], s["pr_head_merged"],
                                       {"test_command": "pytest tests"})
    assert st.validate_receipt(record, expected_new) == "head_changed"


# ── 4. independent_review_for_head + _auto_merge_pr_once + boundary ─────────

def _build_merge_app(tmp_path: Path, repo: Path, monkeypatch, *,
                     live_head: dict, live_base: dict, state_data: dict | None = None):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    monkeypatch.setenv("AGENT_CREW_AUTO_MERGE", "0")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "global-pause.json"))
    project_dir = tmp_path / "project"
    project_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(project_dir / "tasks.db")
    state_path = str(project_dir / "state.json")
    Path(state_path).write_text(json.dumps(state_data or {"test_command": "pytest tests"}))
    queue = TaskQueue(db_path)
    queue.repo_path_resolver = lambda: str(repo)

    strict = {"strict": True, "contexts": ["crew/independent-review"],
              "checks": [{"context": "crew/independent-review", "app_id": None}]}
    success_status = {"statuses": [{"context": "crew/independent-review", "state": "success"}]}
    published_statuses: list[tuple[str, list[str]]] = []
    real_subprocess_run = subprocess.run

    def fake_gh(args, *a, **kw):
        if not args or args[0] != "gh":
            return real_subprocess_run(args, *a, **kw)
        url = next((arg for arg in args if isinstance(arg, str) and arg.startswith("repos/")), "")
        if url.endswith("/protection/required_status_checks"):
            return SimpleNamespace(returncode=0, stdout=json.dumps(strict), stderr="")
        if "/statuses/" in url and "-X" in args and "POST" in args:
            sha = url.rsplit("/statuses/", 1)[1]
            published_statuses.append((sha, list(args)))
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        if url.endswith("/status"):
            return SimpleNamespace(returncode=0, stdout=json.dumps(success_status), stderr="")
        if url.endswith("/pulls/1439"):
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "head": {"sha": live_head["sha"]},
                "base": {"sha": live_base["sha"], "ref": "main"},
            }), stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unhandled")

    monkeypatch.setattr(github, "check_gh_installed", lambda: True)
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: "open")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: live_head["sha"])
    monkeypatch.setattr(github, "publish_independent_review_status", real_publish)
    monkeypatch.setattr(github, "independent_review_succeeded", real_consumer)
    monkeypatch.setattr(github.subprocess, "run", fake_gh)
    monkeypatch.setattr(st, "pr_base_branch", lambda *a, **kw: "main")
    monkeypatch.setattr(st, "resolve_refs", lambda *a, **kw: (live_base["sha"], live_head["sha"]))
    monkeypatch.setattr(st, "cap_xdist_workers", lambda cmd, env, cap, **kw: (cmd, env, {}))
    monkeypatch.setattr("agent_crew.conformance_gate._conformance_gate_allows_merge",
                        lambda *a, **kw: True)
    app = create_app(
        db_path, project="demo", pane_map={},
        worktree_map={"implementer": str(repo), "reviewer": str(repo), "tester": str(repo)},
        state_path=state_path, watchdog_disabled=True, anomaly_disabled=True,
    )
    return queue, app, published_statuses


def test_auto_merge_publishes_status_at_clean_update_branch_head_without_new_review(
    git_scenarios, tmp_path, monkeypatch
):
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref=s["m1"])
    live_head = {"sha": s["pr_head_merged"]}
    live_base = {"sha": s["m1"]}
    queue, app, published = _build_merge_app(tmp_path, repo, monkeypatch,
                                             live_head=live_head, live_base=live_base)
    _approve_review(queue, impl_id="impl-1439", review_id="rev-1439", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)
    # Test ran on (m1, pr_head_old); then PR cleanly merged main -> pr_head_merged
    record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_old"], tmp_path, monkeypatch)
    queue.enqueue(TaskRequest(
        task_id="test-1439", task_type="test", description="test",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    record_dispatch_provenance(queue, "test-1439")

    with TestClient(app) as client:
        resp = client.post("/tasks/test-1439/result", json={
            "task_id": "test-1439", "status": "completed", "summary": "PASS",
            "pr_number": 1439, "error_info": {"script_test": record},
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200, resp.text
    # crew/independent-review published at the NEW head!
    success_shas = [sha for sha, args in published if "state=success" in args]
    assert success_shas == [s["pr_head_merged"]]
    # No new review row was created
    review_ids = [t.task_id for t in queue.list_tasks() if t.task_type == "review"]
    assert review_ids == ["rev-1439"]
    # patch_id_carried event recorded
    carried = _events(queue, PATCH_ID_CARRIED_EVENT, "rev-1439")
    assert any(e["old_head"] == s["pr_head_old"] and e["new_head"] == s["pr_head_merged"]
               and e["patch_id"] == pid for e in carried)


def test_same_base_publication_boundary_carries_clean_head_move(
    git_scenarios, tmp_path, monkeypatch
):
    """PR head moves cleanly onto the same base between test_pass_for_head and receipt_boundary."""
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref=s["m1"])
    live_head = {"sha": s["pr_head_old"]}
    live_base = {"sha": s["m1"]}
    queue, app, published = _build_merge_app(tmp_path, repo, monkeypatch,
                                             live_head=live_head, live_base=live_base)
    _approve_review(queue, impl_id="impl-1439", review_id="rev-1439", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)
    record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_old"], tmp_path, monkeypatch)
    queue.enqueue(TaskRequest(
        task_id="test-1439", task_type="test", description="test",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    # Simulate clean update-branch landing right after test_pass_for_head validates
    orig_pass = has_pass

    def move_head_after_pass(*args, **kwargs):
        ok = orig_pass(*args, **kwargs)
        assert ok is True
        live_head["sha"] = s["pr_head_merged"]
        return True

    monkeypatch.setattr("agent_crew.conformance_gate.test_pass_for_head", move_head_after_pass)
    record_dispatch_provenance(queue, "test-1439")

    with TestClient(app) as client:
        resp = client.post("/tasks/test-1439/result", json={
            "task_id": "test-1439", "status": "completed", "summary": "PASS",
            "pr_number": 1439, "error_info": {"script_test": record},
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200, resp.text
    success_shas = [sha for sha, args in published if "state=success" in args]
    assert success_shas == [s["pr_head_merged"]]
    carried = _events(queue, PATCH_ID_CARRIED_EVENT, "rev-1439")
    assert any(e["old_head"] == s["pr_head_old"] and e["new_head"] == s["pr_head_merged"]
               and e["patch_id"] == pid for e in carried)


def test_auto_merge_refuses_extra_commit_and_flag_0(git_scenarios, tmp_path, monkeypatch):
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref=s["m1"])

    # 1. Extra commit on branch -> patch_id differs -> refused
    live_head = {"sha": s["pr_head_extra"]}
    live_base = {"sha": s["m1"]}
    queue, app, published = _build_merge_app(tmp_path / "extra", repo, monkeypatch,
                                             live_head=live_head, live_base=live_base)
    _approve_review(queue, impl_id="impl-1439", review_id="rev-1439", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)
    record = _run_fake_green_script_test(repo, s["m1"], s["pr_head_old"], tmp_path / "extra", monkeypatch)
    queue.enqueue(TaskRequest(
        task_id="test-1439", task_type="test", description="test",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    record_dispatch_provenance(queue, "test-1439")
    with TestClient(app) as client:
        resp = client.post("/tasks/test-1439/result", json={
            "task_id": "test-1439", "status": "completed", "summary": "PASS",
            "pr_number": 1439, "error_info": {"script_test": record},
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200
    assert [sha for sha, args in published if "state=success" in args] == []

    # 2. Flag 0 on clean update-branch -> exact-head behaviour unchanged (refused)
    live_head2 = {"sha": s["pr_head_merged"]}
    queue2, app2, published2 = _build_merge_app(tmp_path / "flag0", repo, monkeypatch,
                                                live_head=live_head2, live_base=live_base)
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    _approve_review(queue2, impl_id="impl-1439", review_id="rev-1439", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)
    queue2.enqueue(TaskRequest(
        task_id="test-1439", task_type="test", description="test",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    record_dispatch_provenance(queue2, "test-1439")
    with TestClient(app2) as client:
        resp = client.post("/tasks/test-1439/result", json={
            "task_id": "test-1439", "status": "completed", "summary": "PASS",
            "pr_number": 1439, "error_info": {"script_test": record},
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200
    assert [sha for sha, args in published2 if "state=success" in args] == []


# ── 5. Pipeline cascade: auto_enqueue_review + review_publication_decision ──

def test_auto_enqueue_review_carries_and_enqueues_one_test_never_review(
    git_scenarios, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref="main")
    q = _make_queue(tmp_path, repo)
    _approve_review(q, impl_id="impl-1", review_id="rev-1", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)

    # A clean rebase/update-branch implement task finishes at pr_head_merged
    q.enqueue(TaskRequest(
        task_id="impl-rebase", task_type="implement", description="rebase",
        branch="feat/merged", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "base_branch": "main"},
    ))
    result = TaskResult(
        task_id="impl-rebase", status="completed", summary="clean rebase",
        branch="feat/merged", commit=s["pr_head_merged"], pr_number=1439,
    )
    out = auto_enqueue_review(
        q, "impl-rebase", pr_number=1439, result=result,
        repo_cwd=str(repo), pr_state_fn=lambda *a, **kw: "open",
    )
    assert out == "rev-1"
    # Zero new review rows!
    reviews = [t.task_id for t in q.list_tasks() if t.task_type == "review"]
    assert reviews == ["rev-1"]
    # One test enqueued for the new head, linked to rev-1!
    tests = [t for t in q.list_tasks() if t.task_type == "test"]
    assert len(tests) == 1
    assert tests[0].context["prev_task_id"] == "rev-1"
    assert tests[0].context["reviewed_sha"] == s["pr_head_merged"]
    assert tests[0].context["patch_id"] == pid


def test_review_publication_decision_carries_clean_update_branch(git_scenarios, monkeypatch):
    from agent_crew.patch_id import compute_carry_provenance

    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    repo = str(s["repo"])
    prov = compute_carry_provenance(
        repo, s["pr_head_old"], base_ref="main",
        repo="owner/repo", pr_number=1439, base_branch="main",
    )
    assert prov is not None
    pid = prov["patch_id"]
    ctx = {"reviewed_sha": s["pr_head_old"], "patch_id": pid,
           "patch_id_provenance": prov, "base_branch": "main",
           "repo": "owner/repo"}

    pub_clean = review_publication_decision(
        ctx, 1439, head_sha_fn=lambda pr: s["pr_head_merged"],
        repo="owner/repo", repo_cwd=repo, verdict="approve",
    )
    assert pub_clean.publish is True
    assert pub_clean.status == "carried"
    assert pub_clean.requeue_head == ""
    assert pub_clean.reviewed_head_sha == s["pr_head_merged"]
    assert pub_clean.carried_from_sha == s["pr_head_old"]
    assert pub_clean.patch_id == pid

    # Legacy ctx with bare patch_id (no server provenance) MUST fail closed
    legacy_ctx = {"reviewed_sha": s["pr_head_old"], "patch_id": pid,
                  "base_branch": "main", "repo": "owner/repo"}
    pub_legacy = review_publication_decision(
        legacy_ctx, 1439, head_sha_fn=lambda pr: s["pr_head_merged"],
        repo="owner/repo", repo_cwd=repo, verdict="approve",
    )
    assert pub_legacy.publish is False
    assert pub_legacy.status == "stale"

    # Extra commit -> stale, requeue needed
    pub_extra = review_publication_decision(
        ctx, 1439, head_sha_fn=lambda pr: s["pr_head_extra"],
        repo="owner/repo", repo_cwd=repo, verdict="approve",
    )
    assert pub_extra.publish is False
    assert pub_extra.status == "stale"
    assert pub_extra.requeue_head == s["pr_head_extra"]

    # Flag 0 -> stale, requeue needed
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    pub_flag0 = review_publication_decision(
        ctx, 1439, head_sha_fn=lambda pr: s["pr_head_merged"],
        repo="owner/repo", repo_cwd=repo, verdict="approve",
    )
    assert pub_flag0.publish is False
    assert pub_flag0.status == "stale"


def test_auto_merge_enqueues_one_retest_never_review_when_base_moved(
    git_scenarios, tmp_path, monkeypatch
):
    """Old test ran on (m0, pr_head_old); main moved to m1 and PR updated cleanly to pr_head_merged.
    Status must NOT publish yet; ONE test on pr_head_merged is enqueued and NO review row is created."""
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref=s["m1"])
    live_head = {"sha": s["pr_head_merged"]}
    live_base = {"sha": s["m1"]}
    queue, app, published = _build_merge_app(tmp_path, repo, monkeypatch,
                                             live_head=live_head, live_base=live_base)
    _approve_review(queue, impl_id="impl-1439", review_id="rev-1439", pr=1439,
                    head=s["pr_head_old"], patch_id=pid)
    # Old test only tested (m0, pr_head_old) — stale merge tree!
    old_record = _run_fake_green_script_test(repo, s["m0"], s["pr_head_old"], tmp_path, monkeypatch)
    queue.enqueue(TaskRequest(
        task_id="test-1439-m0", task_type="test", description="test m0",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"], "patch_id": pid},
    ))
    record_dispatch_provenance(queue, "test-1439-m0")

    with TestClient(app) as client:
        resp = client.post("/tasks/test-1439-m0/result", json={
            "task_id": "test-1439-m0", "status": "completed", "summary": "PASS",
            "pr_number": 1439, "error_info": {"script_test": old_record},
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200, resp.text
    # Must NOT publish on untested merge tree
    assert [sha for sha, args in published if "state=success" in args] == []
    # Never creates a new review row
    reviews = [t.task_id for t in queue.list_tasks() if t.task_type == "review"]
    assert reviews == ["rev-1439"]
    # Enqueues ONE test on the new head
    new_tests = [t for t in queue.list_tasks()
                 if t.task_type == "test" and t.context.get("reviewed_sha") == s["pr_head_merged"]]
    assert len(new_tests) == 1
    assert new_tests[0].context["prev_task_id"] == "rev-1439"
    assert new_tests[0].context["patch_id"] == pid


def test_record_prepared_review_base_carries_patch_id(git_scenarios, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = git_scenarios
    q = _make_queue(tmp_path, s["repo"])
    pid = compute_patch_id(str(s["repo"]), s["pr_head_old"], base_ref="main")
    _approve_review(q, head=s["pr_head_old"], patch_id=pid)
    # Enqueue unpinned review, claim it, then prepare it at clean update-branch head
    q.enqueue(TaskRequest(
        task_id="rev-unpinned", task_type="review", description="unpinned review",
        branch="feat/merged", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo", "base_branch": "main"},
    ))
    with sqlite3.connect(q._db_path) as db:
        db.execute("UPDATE tasks SET status='in_progress' WHERE task_id='rev-unpinned'")
        db.commit()
    ok = q.record_prepared_review_base("rev-unpinned", {
        "reviewed_sha": s["pr_head_merged"], "patch_id": pid,
    })
    assert ok is False
    row = q.get_task("rev-unpinned")
    assert row is not None and row.status == "blocked"
    assert row.context.get("duplicate_review_survivor") == "rev-1"
    carried = _events(q, PATCH_ID_CARRIED_EVENT, "rev-1")
    assert any(e["old_head"] == s["pr_head_old"] and e["new_head"] == s["pr_head_merged"]
               and e["patch_id"] == pid for e in carried)


def test_review_submit_result_persists_patch_id(
    git_scenarios, tmp_path, monkeypatch, github_writes
):
    s = git_scenarios
    repo = s["repo"]
    pid = compute_patch_id(str(repo), s["pr_head_old"], base_ref="main")
    live_head = {"sha": s["pr_head_old"]}
    live_base = {"sha": s["m1"]}
    queue, app, _ = _build_merge_app(tmp_path, repo, monkeypatch,
                                     live_head=live_head, live_base=live_base)
    queue.enqueue(TaskRequest(
        task_id="impl-1439", task_type="implement", description="impl",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo"},
    ))
    queue.enqueue(TaskRequest(
        task_id="rev-no-pid", task_type="review", description="review",
        branch="feat/clean", project="demo",
        context={"risk_tier": 1, "prev_task_id": "impl-1439", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["pr_head_old"],
                 "base_branch": "main", "no_tester": True},
    ))
    # Strip auto-computed patch_id before result submission
    with sqlite3.connect(queue._db_path) as db:
        raw = db.execute("SELECT context FROM tasks WHERE task_id='rev-no-pid'").fetchone()[0]
        obj = json.loads(raw)
        obj.pop("patch_id", None)
        db.execute("UPDATE tasks SET context=? WHERE task_id='rev-no-pid'", (json.dumps(obj),))
        db.commit()
    record_dispatch_provenance(queue, "rev-no-pid")
    with TestClient(app) as client:
        resp = client.post("/tasks/rev-no-pid/result", json={
            "task_id": "rev-no-pid", "status": "completed",
            "summary": "Approved after thorough 3-layer review of feature.py changes.",
            "verdict": "approve", "findings": [], "pr_number": 1439,
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200, resp.text
    assert queue.get_task_context("rev-no-pid")["patch_id"] == pid
