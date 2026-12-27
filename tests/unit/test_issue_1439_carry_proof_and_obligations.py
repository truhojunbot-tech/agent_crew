"""Regression tests for PR #1445 review findings (Refs #1439):

1. P0 — Whitespace-sensitive, provenance-verified clean-replay equivalence proof:
   indentation, literal whitespace, repeated/moved identical hunks, binary/mode/
   symlink changes, conflict resolution (including whitespace conflict), extra
   and empty commits, clean disjoint-base & same-file disjoint-hunk updates,
   empty/unknown/error and flag=0.
2. P0 — Server-owned carry proof across HTTP/MCP/queue admission, prepare
   (same-pin git failure, missing worktree), result submission, retry/requeue,
   restart, mismatched repo/PR/base/head, legacy/unverified records, and
   role/claim independence.
3. P1 — Single durable idempotent carry-to-test transition across queued
   dispatch race, direct POST /tasks admission, old PASS with changed tree,
   matching merge tree, no_tester, retry/restart/STOP recovery, changed head
   before enqueue, merge protection/cap, and flag=0.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_crew import github, mcp_server, pause, script_tester as st
from agent_crew.conformance_gate import test_pass_for_head as has_pass
from agent_crew.patch_id import (
    PATCH_ID_CARRIED_EVENT,
    PATCH_ID_CARRY_ENV,
    compute_carry_provenance,
    compute_patch_id,
    patch_ids_match,
    verify_clean_rebase_carry,
)
from agent_crew.pipeline import (
    fulfill_carried_test_obligation,
    review_publication_decision,
    successor_context,
)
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


def _commit_file(cwd: Path, rel: str, content: str | bytes, msg: str) -> str:
    target = cwd / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        target.write_bytes(content)
    else:
        target.write_text(content)
    _git(cwd, "add", rel)
    _git(cwd, "commit", "-m", msg)
    return _rev(cwd)


@pytest.fixture(scope="module")
def semantic_repo(tmp_path_factory):
    """Build a Git repository covering every semantic/adversarial carry case."""
    repo = tmp_path_factory.mktemp("repo_1439_proof") / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "bot@example.com")

    (repo / "guard.py").write_text("def check(owner, action):\n    return None\n")
    (repo / "msg.py").write_text('MSG = "initial"\n')
    (repo / "blocks.py").write_text(
        "def a():\n    x = 1\n    return x\n\n\ndef b():\n    y = 2\n    return y\n"
    )
    (repo / "shared.py").write_text("\n".join(f"L{i}" for i in range(1, 15)) + "\n")
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02\x03")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "m0: base")
    m0 = _rev(repo)

    # Approved PR branch on m0: guard.py has action() INSIDE if owner:, plus msg.py, blocks.py, shared.py bottom
    _git(repo, "checkout", "-b", "pr/base")
    (repo / "guard.py").write_text(
        "def check(owner, action):\n    if owner:\n        pass\n        action()\n"
    )
    (repo / "msg.py").write_text('MSG = "hello world"\n')
    (repo / "blocks.py").write_text(
        "def a():\n    x = 1\n    audit()\n    return x\n\n\ndef b():\n    y = 2\n    return y\n"
    )
    (repo / "shared.py").write_text(
        "\n".join([*(f"L{i}" for i in range(1, 14)), "L14_PR"]) + "\n"
    )
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02\x04")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "pr: approved change")
    h_approved = _rev(repo)

    # Advance main cleanly (disjoint file + top of shared.py)
    _git(repo, "checkout", "main")
    (repo / "disjoint.py").write_text("DISJOINT = 1\n")
    (repo / "shared.py").write_text(
        "\n".join(["L1_MAIN", *(f"L{i}" for i in range(2, 15))]) + "\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "m1: disjoint + top of shared.py")
    m1 = _rev(repo)

    # 1. Clean update-branch merge of m1
    _git(repo, "checkout", "-b", "pr/clean-merge", h_approved)
    _git(repo, "merge", "--no-edit", "main")
    h_clean_merge = _rev(repo)

    # 2. Clean rebase onto m1
    _git(repo, "checkout", "-b", "pr/clean-rebase", h_approved)
    _git(repo, "rebase", "main")
    h_clean_rebase = _rev(repo)

    # 3. Indentation sneak on SAME base (m0): dedent action() out of `if owner:`
    _git(repo, "checkout", "-b", "pr/dedent-same-base", h_approved)
    (repo / "guard.py").write_text(
        "def check(owner, action):\n    if owner:\n        pass\n    action()\n"
    )
    _git(repo, "add", "guard.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_dedent_same = _rev(repo)

    # 4. Indentation sneak COMBINED with rebase onto m1!
    _git(repo, "checkout", "-b", "pr/dedent-rebased", h_clean_rebase)
    (repo / "guard.py").write_text(
        "def check(owner, action):\n    if owner:\n        pass\n    action()\n"
    )
    _git(repo, "add", "guard.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_dedent_rebased = _rev(repo)

    # 5. Literal whitespace change inside string literal on m1
    _git(repo, "checkout", "-b", "pr/literal-ws", h_clean_rebase)
    (repo / "msg.py").write_text('MSG = "hello  world"\n')
    _git(repo, "add", "msg.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_literal_ws = _rev(repo)

    # 6. Moved identical hunk (audit() moved from a() to b()) on m1
    _git(repo, "checkout", "-b", "pr/moved-hunk", h_clean_rebase)
    (repo / "blocks.py").write_text(
        "def a():\n    x = 1\n    return x\n\n\ndef b():\n    y = 2\n    audit()\n    return y\n"
    )
    _git(repo, "add", "blocks.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_moved_hunk = _rev(repo)

    # 7. Repeated identical hunk (audit() in BOTH a() and b()) on m1
    _git(repo, "checkout", "-b", "pr/repeated-hunk", h_clean_rebase)
    (repo / "blocks.py").write_text(
        "def a():\n    x = 1\n    audit()\n    return x\n\n\ndef b():\n    y = 2\n    audit()\n    return y\n"
    )
    _git(repo, "add", "blocks.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_repeated_hunk = _rev(repo)

    # 8. Binary blob edit on m1 (text diff/patch-id identical!)
    _git(repo, "checkout", "-b", "pr/binary-edit", h_clean_rebase)
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02\xff")
    _git(repo, "add", "blob.bin")
    _git(repo, "commit", "--amend", "--no-edit")
    h_binary_edit = _rev(repo)

    # 9. File mode change (chmod +x) on m1 (patch-id identical!)
    _git(repo, "checkout", "-b", "pr/mode-change", h_clean_rebase)
    os.chmod(repo / "guard.py", 0o755)
    _git(repo, "add", "guard.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_mode_change = _rev(repo)

    # 10. File type change (regular file -> symlink) on m1
    _git(repo, "checkout", "-b", "pr/symlink-change", h_clean_rebase)
    (repo / "msg.py").unlink()
    os.symlink("guard.py", repo / "msg.py")
    _git(repo, "add", "msg.py")
    _git(repo, "commit", "--amend", "--no-edit")
    h_symlink_change = _rev(repo)

    # 11. Extra empty commit on top of clean rebase
    _git(repo, "checkout", "-b", "pr/extra-empty", h_clean_rebase)
    _git(repo, "commit", "--allow-empty", "-m", "extra empty commit")
    h_extra_empty = _rev(repo)

    # 12. Extra code commit on top of clean merge
    _git(repo, "checkout", "-b", "pr/extra-code", h_clean_merge)
    h_extra_code = _commit_file(repo, "extra.py", "EXTRA = 1\n", "extra code")

    # 13. Whitespace-conflict resolution on main-ws-conflict (patch-id STILL matches!)
    _git(repo, "checkout", "-b", "main-ws-conflict", m1)
    (repo / "msg.py").write_text('MSG = "initial"   \n')  # trailing space on line PR edited
    _git(repo, "add", "msg.py")
    _git(repo, "commit", "-m", "main: trailing space conflict on msg.py")
    m_ws_conflict = _rev(repo)
    _git(repo, "checkout", "-b", "pr/ws-conflict-resolved", h_approved)
    merge_p = _git(repo, "merge", "--no-edit", "main-ws-conflict", check=False)
    assert merge_p.returncode != 0
    (repo / "msg.py").write_text('MSG = "hello world"\n')
    _git(repo, "add", "msg.py")
    _git(repo, "commit", "-m", "resolve whitespace conflict")
    h_ws_conflict_resolved = _rev(repo)

    # 14. Alternate base branch (release) at m1 for base-branch mismatch tests
    _git(repo, "checkout", "-b", "release", m1)
    _git(repo, "checkout", "main")

    return {
        "repo": repo,
        "m0": m0,
        "m1": m1,
        "m_ws_conflict": m_ws_conflict,
        "h_approved": h_approved,
        "h_clean_merge": h_clean_merge,
        "h_clean_rebase": h_clean_rebase,
        "h_dedent_same": h_dedent_same,
        "h_dedent_rebased": h_dedent_rebased,
        "h_literal_ws": h_literal_ws,
        "h_moved_hunk": h_moved_hunk,
        "h_repeated_hunk": h_repeated_hunk,
        "h_binary_edit": h_binary_edit,
        "h_mode_change": h_mode_change,
        "h_symlink_change": h_symlink_change,
        "h_extra_empty": h_extra_empty,
        "h_extra_code": h_extra_code,
        "h_ws_conflict_resolved": h_ws_conflict_resolved,
    }


def _approve_server_review(
    q: TaskQueue,
    *,
    impl_id: str = "impl-1",
    review_id: str = "rev-1",
    pr: int = 1439,
    head: str,
    repo_slug: str = "owner/repo",
    base_branch: str = "main",
    author_agent: str = "gemini",
    reviewer_agent: str = "chatgpt",
    no_tester: bool = False,
) -> dict:
    q.enqueue(TaskRequest(
        task_id=impl_id, task_type="implement", description="impl",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": pr, "repo": repo_slug,
                 "base_branch": base_branch},
    ))
    q.record_attribution(impl_id, project="demo", agent=author_agent,
                         role="implementer", task_type="implement")
    q.submit_result(impl_id, TaskResult(
        task_id=impl_id, status="completed", summary="implemented",
        branch="pr/base", commit=head, pr_number=pr,
    ))
    rev_ctx = {
        "risk_tier": 1, "prev_task_id": impl_id, "pr_number": pr,
        "repo": repo_slug, "reviewed_sha": head, "base_branch": base_branch,
    }
    if no_tester:
        rev_ctx["no_tester"] = True
    q.enqueue(TaskRequest(
        task_id=review_id, task_type="review", description="review",
        branch="pr/base", project="demo", context=rev_ctx,
    ))
    q.record_attribution(review_id, project="demo", agent=reviewer_agent,
                         role="reviewer", task_type="review")
    q.submit_result(review_id, TaskResult(
        task_id=review_id, status="completed", summary="LGTM",
        verdict="approve", findings=[], pr_number=pr,
    ))
    return q.get_task_context(review_id)


def _run_green_test(repo: Path, base_sha: str, head_sha: str, tmp_path: Path, monkeypatch) -> dict:
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "slot"))
    monkeypatch.setattr(st, "cap_xdist_workers", lambda cmd, env, cap, **kw: (cmd, env, {}))
    return st.run_script_test(
        str(repo), base_sha=base_sha, head_sha=head_sha,
        state={"test_command": "pytest tests"},
        cache_dir=str(tmp_path / "cache"),
        runner=lambda *a, **kw: st.RunOutcome(0, counts={"passed": 3}),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Finding 1 (P0): Whitespace-sensitive clean-replay proof regressions
# ═════════════════════════════════════════════════════════════════════════════

def test_f1_indentation_and_semantic_edits_refused_despite_matching_patch_id(
    semantic_repo, monkeypatch
):
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = semantic_repo
    repo = str(s["repo"])
    prov = compute_carry_provenance(
        repo, s["h_approved"], base_ref="main",
        repo="owner/repo", pr_number=1439, base_branch="main",
    )
    assert prov is not None

    # Confirm the exact Finding 1 counterexample: git patch-id --stable collides on dedent!
    assert patch_ids_match(
        prov["patch_id"],
        compute_patch_id(repo, s["h_dedent_rebased"], base_ref="main"),
    ) is True
    assert patch_ids_match(
        prov["patch_id"],
        compute_patch_id(repo, s["h_literal_ws"], base_ref="main"),
    ) is True
    assert patch_ids_match(
        prov["patch_id"],
        compute_patch_id(repo, s["h_binary_edit"], base_ref="main"),
    ) is True
    assert patch_ids_match(
        prov["patch_id"],
        compute_patch_id(repo, s["h_ws_conflict_resolved"], base_ref="main-ws-conflict"),
    ) is True

    # Clean disjoint-base merge AND clean rebase (including same-file disjoint-hunk!) MUST carry
    for clean_head in (s["h_clean_merge"], s["h_clean_rebase"]):
        proof = verify_clean_rebase_carry(
            repo,
            approved_provenance=prov,
            approved_head=s["h_approved"],
            current_head=clean_head,
            base_ref="main",
            repo="owner/repo",
            pr_number=1439,
            base_branch="main",
        )
        assert proof is not None
        assert proof.old_head == s["h_approved"]
        assert proof.new_head == clean_head
        assert proof.patch_id == prov["patch_id"]

    # EVERY semantic / whitespace / location / binary / mode / conflict / extra-commit edit MUST FAIL CLOSED!
    for label, bad_head, base_ref in (
        ("dedent_same_base", s["h_dedent_same"], "main"),
        ("dedent_rebased", s["h_dedent_rebased"], "main"),
        ("literal_ws", s["h_literal_ws"], "main"),
        ("moved_hunk", s["h_moved_hunk"], "main"),
        ("repeated_hunk", s["h_repeated_hunk"], "main"),
        ("binary_edit", s["h_binary_edit"], "main"),
        ("mode_change", s["h_mode_change"], "main"),
        ("symlink_change", s["h_symlink_change"], "main"),
        ("extra_empty", s["h_extra_empty"], "main"),
        ("extra_code", s["h_extra_code"], "main"),
        ("ws_conflict_resolved", s["h_ws_conflict_resolved"], "main-ws-conflict"),
    ):
        assert verify_clean_rebase_carry(
            repo,
            approved_provenance=prov,
            approved_head=s["h_approved"],
            current_head=bad_head,
            base_ref=base_ref,
            repo="owner/repo",
            pr_number=1439,
            base_branch="main" if base_ref == "main" else "",
        ) is None, f"{label} MUST NOT carry!"

    # Flag=0 disables carry even for clean rebase
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    assert verify_clean_rebase_carry(
        repo,
        approved_provenance=prov,
        approved_head=s["h_approved"],
        current_head=s["h_clean_merge"],
        base_ref="main",
        repo="owner/repo",
        pr_number=1439,
        base_branch="main",
    ) is None


def test_f1_queue_pipeline_github_gate_all_refuse_dedent_edit(
    semantic_repo, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = semantic_repo
    repo = s["repo"]
    q = TaskQueue(str(tmp_path / "tasks.db"))
    q.repo_path_resolver = lambda: str(repo)
    ctx = _approve_server_review(q, head=s["h_approved"])
    assert ctx.get("patch_id_provenance") is not None

    # 1. Queue admission MUST admit a fresh review for dedented head (NOT raise DuplicateReviewError)
    q.enqueue(TaskRequest(
        task_id="rev-dedent", task_type="review", description="review dedent",
        branch="pr/dedent-rebased", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": s["h_dedent_rebased"], "base_branch": "main"},
    ))
    assert q.get_task("rev-dedent") is not None

    # 2. review_publication_decision MUST refuse carry on dedented head
    pub = review_publication_decision(
        ctx, 1439, head_sha_fn=lambda pr: s["h_dedent_rebased"],
        repo="owner/repo", repo_cwd=str(repo), verdict="approve",
    )
    assert pub.publish is False and pub.status == "stale"

    # 3. independent_review_for_head MUST refuse carry on dedented head
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: s["h_dedent_rebased"])
    sha, _, _, _ = github.independent_review_for_head(
        q, 1439, "owner/repo", "rev-1", repo_cwd=str(repo), base_branch="main",
    )
    assert sha == ""

    # 4. test_pass_for_head MUST refuse carry on dedented head
    record = _run_green_test(repo, s["m1"], s["h_dedent_rebased"], tmp_path, monkeypatch)
    expected = st.expected_receipt(str(repo), s["m1"], s["h_dedent_rebased"],
                                   {"test_command": "pytest tests"})
    q.enqueue(TaskRequest(
        task_id="test-dedent", task_type="test", description="test",
        branch="pr/dedent-rebased", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["h_dedent_rebased"]},
    ))
    q.submit_result("test-dedent", TaskResult(
        task_id="test-dedent", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": record},
    ))
    assert has_pass(
        q, "rev-1", 1439, s["h_dedent_rebased"],
        expected=expected, repo_cwd=str(repo), repo="owner/repo",
    ) is False


# ═════════════════════════════════════════════════════════════════════════════
# Finding 2 (P0): Server-owned carry proof across HTTP/MCP/queue/prepare/result/retry
# ═════════════════════════════════════════════════════════════════════════════

def test_f2_http_ingress_rejects_caller_supplied_carry_keys(semantic_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "gp.json"))
    db_path = str(tmp_path / "tasks.db")
    app = create_app(
        db_path, project="demo", pane_map={},
        worktree_map={"implementer": str(semantic_repo["repo"]),
                      "reviewer": str(semantic_repo["repo"]),
                      "tester": str(semantic_repo["repo"])},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    with TestClient(app) as client:
        for bad_key, bad_val in (
            ("patch_id", "c" * 40),
            ("patch_id_provenance", {"version": 1, "authority": "server_git"}),
            ("duplicate_review_carried", {"obligation_id": "forged"}),
        ):
            r = client.post("/tasks", json={
                "task_id": f"rev-forged-{bad_key}",
                "task_type": "review",
                "description": "review",
                "branch": "pr/base",
                "project": "demo",
                "context": {"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                            bad_key: bad_val},
            }, headers={"X-Agent-Crew-Project": "demo"})
            assert r.status_code == 422, r.text
            assert f"reserved_context_key:{bad_key}" in r.text


def test_f2_queue_strips_forged_patch_id_and_provenance(semantic_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = semantic_repo
    q = TaskQueue(str(tmp_path / "tasks.db"))
    resolver_calls = [0]

    def _resolver():
        resolver_calls[0] += 1
        return str(s["repo"])

    q.repo_path_resolver = _resolver
    # Old review with forged patch_id on fake head A -> stripped and invalidated (fake head not in git)
    q.enqueue(TaskRequest(
        task_id="rev-old", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 10, "repo": "owner/repo",
                 "reviewed_sha": "a" * 40, "patch_id": "c" * 40},
    ))
    old_ctx = q.get_task_context("rev-old")
    assert old_ctx.get("patch_id") is None
    assert old_ctx.get("patch_id_provenance") is None
    q.submit_result("rev-old", TaskResult(
        task_id="rev-old", status="completed", summary="ok",
        verdict="approve", findings=[], pr_number=10,
    ))
    # New review with forged matching patch_id on head B MUST NOT be suppressed!
    q.enqueue(TaskRequest(
        task_id="rev-new", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 10, "repo": "owner/repo",
                 "reviewed_sha": "b" * 40, "patch_id": "c" * 40},
    ))
    assert q.get_task("rev-new") is not None
    assert resolver_calls[0] >= 2


def test_f2_prepare_invalidates_on_same_pin_git_failure_and_missing_worktree(
    semantic_repo, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    s = semantic_repo
    q = TaskQueue(str(tmp_path / "tasks.db"))
    q.repo_path_resolver = lambda: str(s["repo"])
    q.enqueue(TaskRequest(
        task_id="rev-prep", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": s["h_approved"], "base_branch": "main"},
    ))
    assert q.get_task_context("rev-prep").get("patch_id_provenance") is not None

    with sqlite3.connect(q._db_path) as db:
        db.execute("UPDATE tasks SET status='in_progress' WHERE task_id='rev-prep'")
        db.commit()

    # 1. Same-pin git failure -> MUST clear patch_id & patch_id_provenance
    assert q.record_prepared_review_base(
        "rev-prep",
        {"reviewed_sha": s["h_approved"], "patch_id": "f" * 40},
        repo_cwd=str(tmp_path / "not-a-git-repo"),
    ) is True
    ctx_after_fail = q.get_task_context("rev-prep")
    assert ctx_after_fail.get("patch_id") is None
    assert ctx_after_fail.get("patch_id_provenance") is None

    # 2. Re-populate via valid prepare, then missing worktree -> MUST clear
    assert q.record_prepared_review_base(
        "rev-prep", {"reviewed_sha": s["h_approved"]}, repo_cwd=str(s["repo"]),
    ) is True
    assert q.get_task_context("rev-prep").get("patch_id_provenance") is not None

    q.repo_path_resolver = None
    assert q.record_prepared_review_base(
        "rev-prep", {"reviewed_sha": s["h_approved"]}, repo_cwd="",
    ) is True
    ctx_after_missing = q.get_task_context("rev-prep")
    assert ctx_after_missing.get("patch_id") is None
    assert ctx_after_missing.get("patch_id_provenance") is None


def test_f2_result_submission_and_mcp_invalidate_stale_and_retry_clears_provenance(
    semantic_repo, tmp_path, monkeypatch, github_writes
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "gp.json"))
    s = semantic_repo
    db_path = str(tmp_path / "tasks.db")
    # App with NO worktree -> HTTP result submission MUST invalidate stale patch_id!
    app = create_app(
        db_path, project="demo", pane_map={}, worktree_map={},
        watchdog_disabled=True, anomaly_disabled=True,
    )
    q = TaskQueue(db_path)
    q.enqueue(TaskRequest(
        task_id="rev-stale-http", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": s["h_approved"], "base_branch": "main", "no_tester": True},
    ))
    # Force-inject a stale patch_id directly in SQLite to simulate corruption/pre-existing state
    with sqlite3.connect(db_path) as db:
        raw = json.loads(db.execute("SELECT context FROM tasks WHERE task_id='rev-stale-http'").fetchone()[0])
        raw["patch_id"] = "d" * 40
        raw["patch_id_provenance"] = {"version": 1, "authority": "server_git"}
        db.execute("UPDATE tasks SET context=? WHERE task_id='rev-stale-http'", (json.dumps(raw),))
        db.commit()
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: s["h_approved"])
    record_dispatch_provenance(q, "rev-stale-http")
    with TestClient(app) as client:
        resp = client.post("/tasks/rev-stale-http/result", json={
            "task_id": "rev-stale-http", "status": "completed",
            "summary": "Approved after thorough review of guard.py.",
            "verdict": "approve", "findings": [], "pr_number": 1439,
        }, headers={"X-Agent-Crew-Project": "demo"})
    assert resp.status_code == 200, resp.text
    after = q.get_task_context("rev-stale-http")
    assert after.get("patch_id") is None
    assert after.get("patch_id_provenance") is None

    # MCP submit_result recomputes fresh provenance from repo and carries on clean rebase
    mcp_db = str(tmp_path / "mcp.db")
    mq = TaskQueue(mcp_db)
    mq.enqueue(TaskRequest(
        task_id="rev-mcp", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": s["h_approved"], "base_branch": "main",
                 "artifact_repo_path": str(s["repo"])},
    ))
    claimed_mcp = mq.dequeue(role="reviewer", agent="chatgpt")
    assert claimed_mcp is not None and claimed_mcp.task_id == "rev-mcp"
    record_dispatch_provenance(mq, "rev-mcp")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: s["h_clean_merge"])
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: "open")
    mcp = mcp_server.build_mcp_server(mcp_db)
    tool_fn = mcp._tool_manager._tools["submit_result"].fn
    ack = tool_fn(
        task_id="rev-mcp", status="completed",
        summary="Approved after thorough 3-layer review of guard.py and msg.py changes.",
        verdict="approve", findings=[], pr_number=1439,
    )
    assert ack["acknowledged"] is True, ack
    mcp_ctx = mq.get_task_context("rev-mcp")
    assert mcp_ctx.get("patch_id_provenance") is not None
    assert mcp_ctx["patch_id_provenance"]["head_sha"] == s["h_approved"]
    # Durable carried-test obligation fulfilled into ONE test on h_clean_merge!
    tests = [t for t in mq.list_tasks() if t.task_type == "test"]
    assert len(tests) == 1
    assert tests[0].context["reviewed_sha"] == s["h_clean_merge"]

    # Retry / requeue & successor_context strip carry keys
    stripped = successor_context({"patch_id": "a" * 40, "patch_id_provenance": {"v": 1},
                                  "duplicate_review_carried": {"obligation_id": "x"}, "repo": "o/r"})
    assert "patch_id" not in stripped
    assert "patch_id_provenance" not in stripped
    assert "duplicate_review_carried" not in stripped
    assert stripped["repo"] == "o/r"

    rq = TaskQueue(str(tmp_path / "requeue.db"))
    rq.repo_path_resolver = lambda: str(s["repo"])
    rq.enqueue(TaskRequest(
        task_id="rev-rq", task_type="review", description="r",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "reviewed_sha": s["h_approved"], "base_branch": "main"},
    ))
    assert rq.get_task_context("rev-rq").get("patch_id_provenance") is not None
    claimed = rq.dequeue(role="reviewer", agent="chatgpt")
    assert claimed is not None and claimed.task_id == "rev-rq"
    rq.requeue("rev-rq", reason="retry_test")
    rq_ctx = rq.get_task_context("rev-rq")
    assert rq_ctx.get("patch_id") is None
    assert rq_ctx.get("patch_id_provenance") is None


def test_f2_mismatched_repo_pr_base_head_and_independence_and_restart(
    semantic_repo, tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    s = semantic_repo
    repo = str(s["repo"])
    prov = compute_carry_provenance(
        repo, s["h_approved"], base_ref="main",
        repo="owner/repo", pr_number=1439, base_branch="main",
    )
    assert prov is not None

    # Mismatched repo, PR, base_branch, approved_head all FAIL CLOSED
    assert verify_clean_rebase_carry(
        repo, approved_provenance=prov, approved_head=s["h_approved"],
        current_head=s["h_clean_merge"], base_ref="main",
        repo="other/repo", pr_number=1439, base_branch="main",
    ) is None
    assert verify_clean_rebase_carry(
        repo, approved_provenance=prov, approved_head=s["h_approved"],
        current_head=s["h_clean_merge"], base_ref="main",
        repo="owner/repo", pr_number=9999, base_branch="main",
    ) is None
    assert verify_clean_rebase_carry(
        repo, approved_provenance=prov, approved_head=s["h_approved"],
        current_head=s["h_clean_merge"], base_ref="release",
        repo="owner/repo", pr_number=1439, base_branch="release",
    ) is None
    assert verify_clean_rebase_carry(
        repo, approved_provenance=prov, approved_head="1" * 40,
        current_head=s["h_clean_merge"], base_ref="main",
        repo="owner/repo", pr_number=1439, base_branch="main",
    ) is None

    # Role/claim independence preserved on carry (same-family reviewer == author refused!)
    db_path = str(tmp_path / "indep.db")
    q = TaskQueue(db_path)
    q.repo_path_resolver = lambda: repo
    _approve_server_review(q, head=s["h_approved"], author_agent="gemini", reviewer_agent="gemini")
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: s["h_clean_merge"])
    sha, _, _, reason = github.independent_review_for_head(
        q, 1439, "owner/repo", "rev-1", repo_cwd=repo, base_branch="main",
    )
    assert sha == ""
    assert "equals implementer" in reason

    # Restart: fresh TaskQueue instance reads persisted provenance and carries cleanly
    db2 = str(tmp_path / "restart.db")
    q1 = TaskQueue(db2)
    q1.repo_path_resolver = lambda: repo
    _approve_server_review(q1, head=s["h_approved"], author_agent="gemini", reviewer_agent="chatgpt")
    q2 = TaskQueue(db2)
    q2.repo_path_resolver = lambda: repo
    with pytest.raises(DuplicateReviewError) as exc:
        q2.enqueue(TaskRequest(
            task_id="rev-after-restart", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    assert exc.value.existing_task_id == "rev-1"
    assert exc.value.carried is not None
    assert exc.value.carried["obligation_id"]


# ═════════════════════════════════════════════════════════════════════════════
# Finding 3 (P1): Single durable idempotent carry-to-test transition
# ═════════════════════════════════════════════════════════════════════════════

def _make_carry_app(tmp_path: Path, repo: Path, monkeypatch, *,
                    live_head: dict, pr_open: dict | None = None):
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.delenv(PATCH_ID_CARRY_ENV, raising=False)
    monkeypatch.delenv(st.RECEIPT_ROLLBACK_ENV, raising=False)
    monkeypatch.setattr(pause, "GLOBAL_PAUSE_FILE", str(tmp_path / "gp.json"))
    pr_dir = tmp_path / "proj"
    pr_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(pr_dir / "tasks.db")
    state_path = str(pr_dir / "state.json")
    Path(state_path).write_text(json.dumps({"test_command": "pytest tests"}))
    monkeypatch.setattr(github, "pr_state", lambda *a, **kw: (pr_open or {"state": "open"})["state"])
    monkeypatch.setattr(github, "pr_head_sha", lambda *a, **kw: live_head["sha"])
    monkeypatch.setattr(st, "cap_xdist_workers", lambda cmd, env, cap, **kw: (cmd, env, {}))
    app = create_app(
        db_path, project="demo", pane_map={},
        worktree_map={"implementer": str(repo), "reviewer": str(repo), "tester": str(repo)},
        state_path=state_path, watchdog_disabled=True, anomaly_disabled=True,
    )
    return db_path, state_path, app


def test_f3_queued_dispatch_race_enqueues_exact_one_current_tree_test(
    semantic_repo, tmp_path, monkeypatch
):
    """Queued review reaches preparation after earlier approval on equivalent head;
    old test PASS is on m0 (stale merge tree). Must block duplicate review AND
    enqueue ONE current-tree test without creating a new review."""
    s = semantic_repo
    repo = s["repo"]
    live_head = {"sha": s["h_clean_merge"]}
    db_path, _, app = _make_carry_app(tmp_path, repo, monkeypatch, live_head=live_head)
    q = TaskQueue(db_path)
    q.repo_path_resolver = lambda: str(repo)
    # Enqueue queued unpinned review BEFORE rev-1 completes (the exact queued race):
    # first start rev-1 as in_progress, enqueue rev-queued, then complete rev-1
    # with an old PASS on m0 (stale merge tree vs m1).
    q.enqueue(TaskRequest(
        task_id="impl-1", task_type="implement", description="impl",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                 "base_branch": "main"},
    ))
    q.record_attribution("impl-1", project="demo", agent="gemini",
                         role="implementer", task_type="implement")
    q.submit_result("impl-1", TaskResult(
        task_id="impl-1", status="completed", summary="implemented",
        branch="pr/base", commit=s["h_approved"], pr_number=1439,
    ))
    q.enqueue(TaskRequest(
        task_id="rev-1", task_type="review", description="review",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "prev_task_id": "impl-1", "pr_number": 1439,
                 "repo": "owner/repo", "reviewed_sha": s["h_approved"], "base_branch": "main"},
    ))
    q.record_attribution("rev-1", project="demo", agent="chatgpt",
                         role="reviewer", task_type="review")
    # rev-queued arrives for the moved head while rev-1 is still in flight (not approved yet)
    q.enqueue(TaskRequest(
        task_id="rev-queued", task_type="review", description="queued review",
        branch="pr/clean-merge", project="demo",
        context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo", "base_branch": "main"},
    ))
    # Now rev-1 completes with approval and an old PASS on (m0, h_approved) — stale vs m1!
    q.submit_result("rev-1", TaskResult(
        task_id="rev-1", status="completed", summary="LGTM",
        verdict="approve", findings=[], pr_number=1439,
    ))
    old_rec = _run_green_test(repo, s["m0"], s["h_approved"], tmp_path, monkeypatch)
    q.enqueue(TaskRequest(
        task_id="test-m0", task_type="test", description="test m0",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["h_approved"]},
    ))
    q.submit_result("test-m0", TaskResult(
        task_id="test-m0", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": old_rec},
    ))
    claimed = q.dequeue(role="reviewer")
    assert claimed is not None and claimed.task_id == "rev-queued"

    with TestClient(app):
        ok = app.state.record_prepared_base(
            claimed, "reviewer", s["h_clean_merge"], "test", worktree_path=str(repo),
        )
    assert ok is False
    assert q.get_task_status("rev-queued") == "blocked"
    new_tests = [t for t in q.list_tasks()
                 if t.task_type == "test" and t.context.get("reviewed_sha") == s["h_clean_merge"]]
    assert len(new_tests) == 1
    assert new_tests[0].context["prev_task_id"] == "rev-1"
    ob_id = TaskQueue.carried_test_obligation_id("rev-1", s["h_clean_merge"])
    ob = q.get_carried_test_obligation(ob_id)
    assert ob is not None and ob["state"] == "satisfied"
    assert ob["test_task_id"] == new_tests[0].task_id


def test_f3_direct_post_tasks_admission_creates_one_idempotent_test_and_skips_matching_tree(
    semantic_repo, tmp_path, monkeypatch
):
    s = semantic_repo
    repo = s["repo"]
    live_head = {"sha": s["h_clean_merge"]}
    db_path, _, app = _make_carry_app(tmp_path / "changed", repo, monkeypatch, live_head=live_head)
    q = TaskQueue(db_path)
    q.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q, head=s["h_approved"])

    with TestClient(app) as client:
        r1 = client.post("/tasks", json={
            "task_id": "rev-direct-1", "task_type": "review", "description": "r",
            "branch": "pr/clean-merge", "project": "demo",
            "context": {"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                        "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        }, headers={"X-Agent-Crew-Project": "demo"})
        assert r1.status_code == 409
        carried = r1.json()["detail"]["patch_id_carried"]
        assert carried["carried_test_task_id"]
        # Second direct admission is idempotent — zero duplicate tests!
        r2 = client.post("/tasks", json={
            "task_id": "rev-direct-2", "task_type": "review", "description": "r",
            "branch": "pr/clean-merge", "project": "demo",
            "context": {"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                        "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        }, headers={"X-Agent-Crew-Project": "demo"})
        assert r2.status_code == 409
        assert r2.json()["detail"]["patch_id_carried"]["carried_test_task_id"] == carried["carried_test_task_id"]
    tests = [t for t in q.list_tasks() if t.task_type == "test"]
    assert len(tests) == 1
    assert tests[0].context["reviewed_sha"] == s["h_clean_merge"]

    # Matching tree case: prior PASS on (m1, h_approved) ALREADY matches merge(m1, h_clean_merge)
    db2, _, app2 = _make_carry_app(tmp_path / "matching", repo, monkeypatch, live_head=live_head)
    q2 = TaskQueue(db2)
    q2.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q2, head=s["h_approved"])
    m1_rec = _run_green_test(repo, s["m1"], s["h_approved"], tmp_path / "matching", monkeypatch)
    q2.enqueue(TaskRequest(
        task_id="test-m1-old", task_type="test", description="test m1",
        branch="pr/base", project="demo",
        context={"risk_tier": 1, "prev_task_id": "rev-1", "pr_number": 1439,
                 "reviewed_sha": s["h_approved"]},
    ))
    q2.submit_result("test-m1-old", TaskResult(
        task_id="test-m1-old", status="completed", summary="PASS",
        pr_number=1439, error_info={"script_test": m1_rec},
    ))
    with TestClient(app2) as client2:
        r3 = client2.post("/tasks", json={
            "task_id": "rev-direct-match", "task_type": "review", "description": "r",
            "branch": "pr/clean-merge", "project": "demo",
            "context": {"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                        "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        }, headers={"X-Agent-Crew-Project": "demo"})
        assert r3.status_code == 409
        assert "carried_test_task_id" not in r3.json()["detail"]["patch_id_carried"]
    # Zero new test rows created because existing PASS already tested the exact merge tree!
    assert [t.task_id for t in q2.list_tasks() if t.task_type == "test"] == ["test-m1-old"]
    ob = q2.get_carried_test_obligation(
        TaskQueue.carried_test_obligation_id("rev-1", s["h_clean_merge"])
    )
    assert ob is not None and ob["state"] == "satisfied"
    assert ob["reason"] == "matching_merge_tree_pass"


def test_f3_restart_crash_recovery_no_tester_changed_head_merge_cap_and_flag0(
    semantic_repo, tmp_path, monkeypatch
):
    s = semantic_repo
    repo = s["repo"]
    live_head = {"sha": s["h_clean_merge"]}

    # 1. Crash/restart recovery: obligation persisted during enqueue refusal, process restarts,
    #    replay_suppressed recovers EXACTLY ONE test and is idempotent on repeat.
    db_rec, _, app_rec = _make_carry_app(tmp_path / "rec", repo, monkeypatch, live_head=live_head)
    q_rec = TaskQueue(db_rec)
    q_rec.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q_rec, head=s["h_approved"])
    with pytest.raises(DuplicateReviewError) as exc:
        q_rec.enqueue(TaskRequest(
            task_id="rev-crashed", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    ob_id = exc.value.carried["obligation_id"]
    assert q_rec.get_carried_test_obligation(ob_id)["state"] == "pending"
    assert [t for t in q_rec.list_tasks() if t.task_type == "test"] == []
    # Restart server -> startup/admin replay drains obligation cleanly once
    with TestClient(app_rec) as client:
        r_rep = client.post("/admin/replay-suppressed")
        assert r_rep.status_code == 200
        r_rep2 = client.post("/admin/replay-suppressed")
        assert r_rep2.status_code == 200
    tests = [t for t in q_rec.list_tasks() if t.task_type == "test"]
    assert len(tests) == 1
    assert tests[0].context["reviewed_sha"] == s["h_clean_merge"]
    assert q_rec.get_carried_test_obligation(ob_id)["state"] == "satisfied"

    # 2. no_tester=True -> refuses test creation cleanly
    q_nt = TaskQueue(str(tmp_path / "nt.db"))
    q_nt.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q_nt, head=s["h_approved"], no_tester=True)
    with pytest.raises(DuplicateReviewError) as exc_nt:
        q_nt.enqueue(TaskRequest(
            task_id="rev-nt", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    ob_nt = exc_nt.value.carried["obligation_id"]
    assert fulfill_carried_test_obligation(
        q_nt, ob_nt, pr_state_fn=lambda *a, **kw: "open",
        head_sha_fn=lambda pr: s["h_clean_merge"], repo_cwd=str(repo),
    ) is None
    assert [t for t in q_nt.list_tasks() if t.task_type == "test"] == []
    assert q_nt.get_carried_test_obligation(ob_nt)["reason"] == "no_tester"

    # 3. Changed head before enqueue -> superseded, zero stale tests
    q_ch = TaskQueue(str(tmp_path / "ch.db"))
    q_ch.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q_ch, head=s["h_approved"])
    with pytest.raises(DuplicateReviewError) as exc_ch:
        q_ch.enqueue(TaskRequest(
            task_id="rev-ch", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    ob_ch = exc_ch.value.carried["obligation_id"]
    assert fulfill_carried_test_obligation(
        q_ch, ob_ch, pr_state_fn=lambda *a, **kw: "open",
        head_sha_fn=lambda pr: s["h_extra_code"], repo_cwd=str(repo),
    ) is None
    assert [t for t in q_ch.list_tasks() if t.task_type == "test"] == []
    assert q_ch.get_carried_test_obligation(ob_ch)["reason"] == "head_changed_before_enqueue"

    # 4. Merge protection / attempt cap honored
    q_cap = TaskQueue(str(tmp_path / "cap.db"))
    q_cap.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q_cap, head=s["h_approved"])
    with pytest.raises(DuplicateReviewError) as exc_cap:
        q_cap.enqueue(TaskRequest(
            task_id="rev-cap", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    ob_cap = exc_cap.value.carried["obligation_id"]
    q_cap.external_op_reserve("merge:pr:1439", 1439)
    q_cap.external_op_mark("merge:pr:1439", "failed",
                           last_error=f"head={s['h_clean_merge']} CI red: lint")
    assert fulfill_carried_test_obligation(
        q_cap, ob_cap, pr_state_fn=lambda *a, **kw: "open",
        head_sha_fn=lambda pr: s["h_clean_merge"], repo_cwd=str(repo),
    ) is None
    assert [t for t in q_cap.list_tasks() if t.task_type == "test"] == []
    assert q_cap.get_carried_test_obligation(ob_cap)["reason"] == "merge_stop:ci_red"

    # 5. Flag=0 refuses pending carried obligation without creating a test
    q_f0 = TaskQueue(str(tmp_path / "f0.db"))
    q_f0.repo_path_resolver = lambda: str(repo)
    _approve_server_review(q_f0, head=s["h_approved"])
    with pytest.raises(DuplicateReviewError) as exc_f0:
        q_f0.enqueue(TaskRequest(
            task_id="rev-f0", task_type="review", description="r",
            branch="pr/clean-merge", project="demo",
            context={"risk_tier": 1, "pr_number": 1439, "repo": "owner/repo",
                     "reviewed_sha": s["h_clean_merge"], "base_branch": "main"},
        ))
    ob_f0 = exc_f0.value.carried["obligation_id"]
    monkeypatch.setenv(PATCH_ID_CARRY_ENV, "0")
    assert fulfill_carried_test_obligation(
        q_f0, ob_f0, pr_state_fn=lambda *a, **kw: "open",
        head_sha_fn=lambda pr: s["h_clean_merge"], repo_cwd=str(repo),
    ) is None
    assert [t for t in q_f0.list_tasks() if t.task_type == "test"] == []
    assert q_f0.get_carried_test_obligation(ob_f0)["reason"] == "patch_id_carry_disabled"
