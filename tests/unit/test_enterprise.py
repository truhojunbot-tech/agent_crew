"""Enterprise local contracts; no external network or company repositories."""
import json
from pathlib import Path
import subprocess

import pytest

from agent_crew.enterprise import (
    Hold, endpoint_ok, git, head, register, prepare_job,
    read_json, source_identity, verify_commit, commit_work,
    project_path,
)


def make_repo(path):
    path.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True)
    (path / "hello.py").write_text("value = 1\n")
    git(path, "add", "hello.py")
    git(path, "-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-m", "initial")
    return path


def test_internal_endpoint_and_path_validation(tmp_path):
    assert endpoint_ok("https://llm.internal/v1/") == "https://llm.internal/v1"
    assert endpoint_ok("http://127.0.0.1:8080") == "http://127.0.0.1:8080"
    for endpoint in ("", "https://api.anthropic.com", "https://api.openai.com",
                     "https://user:secret@llm.internal", "file:///tmp"):
        with pytest.raises(Hold):
            endpoint_ok(endpoint)
    with pytest.raises(Hold):
        project_path(tmp_path, "../other")


def test_code_job_isolated_and_commit_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://llm.internal")
    source = make_repo(tmp_path / "source")
    git(source, "remote", "add", "origin", "https://gitlab.internal/team/code.git")
    base = head(source)
    project = register(tmp_path / "state", "alpha", str(source), "HEAD",
                       ["python3", "-m", "unittest", "discover"], None)
    config = read_json(project / "enterprise.json")
    job = project / "jobs" / prepare_job(project, config, "change value", "value equals 2", 3)
    spec = read_json(job / "spec.json")
    work = job / "work"
    assert spec["base_commit"] == base
    assert not git(work, "remote").stdout.strip()
    assert head(work) == base
    (work / "hello.py").write_text("value = 2\n")
    commit = commit_work(work, base, spec["branch"], "test-task")
    verify_commit(work, base, commit)
    assert head(source) == base
    assert (source / "hello.py").read_text() == "value = 1\n"
    assert git(source, "remote").stdout.strip() == "origin"
    with pytest.raises(Hold):
        verify_commit(work, base, base)


def test_repository_origin_drift_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://llm.internal")
    source = make_repo(tmp_path / "source")
    project = register(tmp_path / "state", "alpha", str(source), "HEAD", ["true"], None)
    config = read_json(project / "enterprise.json")
    git(source, "remote", "add", "origin", "https://bitbucket.internal/other.git")
    with pytest.raises(Hold, match="identity"):
        prepare_job(project, config, "change", "test", 3)


def test_report_has_no_git_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://llm.internal")
    project = register(tmp_path, "reports", None, "HEAD", [], None)
    config = read_json(project / "enterprise.json")
    job = project / "jobs" / prepare_job(project, config, "analyze", "report exists", 3)
    assert read_json(job / "spec.json")["kind"] == "report"
    assert not (job / "work" / ".git").exists()


def test_base_only_in_remote_tracking_ref(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://llm.internal")
    source = make_repo(tmp_path / "source")
    pinned = head(source)
    git(source, "update-ref", "refs/remotes/origin/develop", pinned)
    git(source, "checkout", "--orphan", "unrelated")
    git(source, "-c", "user.name=Test", "-c", "user.email=test@localhost",
        "commit", "-m", "unrelated")
    git(source, "branch", "-D", "main")
    project = register(tmp_path / "state", "alpha", str(source),
                       "refs/remotes/origin/develop", ["true"], None)
    config = read_json(project / "enterprise.json")
    job = project / "jobs" / prepare_job(project, config, "change", "pass", 3)
    assert head(job / "work") == pinned
    assert not git(job / "work", "remote").stdout.strip()


def test_launch_leaves_recovery_marker(tmp_path):
    from agent_crew.enterprise import launch_child
    import sys
    code = launch_child(tmp_path, "task-1", [sys.executable, "-c", "print('ok')"],
                        tmp_path, None, 5)
    assert code == 0
    assert read_json(tmp_path / "launch.json") == {
        "task_id": "task-1", "pid": None, "known_stopped": True}
    assert "ok" in (tmp_path / "task-1.log").read_text()
