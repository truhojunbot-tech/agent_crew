"""Local single-user enterprise coordinator. No GitHub/Telegram/Quota integration.

The existing TaskQueue and MCP transport remain the task authority.  This
adapter replaces the remote-PR artifact contract only for explicitly bound
enterprise workers; it never changes CEA mode or legacy role policy.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit
import uuid

from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue, claim_lease_seconds

DEFAULT_ROOT = Path.home() / ".agent_crew_enterprise"
ROLES = {"implement": "implementer", "review": "reviewer", "test": "tester"}
MODEL_ENV = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
             "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
             "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL")
PUBLIC_HOSTS = ("anthropic.com", "claude.ai", "openai.com", "github.com",
                "githubusercontent.com", "googleapis.com", "openrouter.ai")
MAX_DIFF_BYTES = 100_000
MAX_FIX_ROUNDS = 3


class Hold(RuntimeError):
    """A recoverable or operator-actionable stop; never a successful job."""


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise Hold("invalid project/job identifier")
    return name


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def project_lock(project):
    with (project / "operator.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Hold("another operator is running this project") from exc
        yield


def git(path, *args, check=True):
    # No network protocols, inherited Git overrides, hooks or credentials.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
               GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    result = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "protocol.allow=never",
         "-c", "protocol.file.allow=always", "-C", str(path), *args],
        env=env, capture_output=True, text=True, timeout=120)
    if check and result.returncode:
        # Do not print a possibly credential-bearing remote URL.
        raise Hold(f"local git {args[0]} failed (exit {result.returncode})")
    return result


def head(path):
    return git(path, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()


def source_identity(path):
    root = Path(git(path, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    if root != Path(path).resolve():
        raise Hold("register a repository root, not a nested directory")
    origin = git(path, "config", "--get", "remote.origin.url", check=False)
    if origin.returncode not in (0, 1):
        raise Hold("cannot verify repository origin")
    return hashlib.sha256(origin.stdout.strip().encode()).hexdigest()


def endpoint_ok(value):
    parsed = urlsplit(value or "")
    host = (parsed.hostname or "").lower().rstrip(".")
    if (parsed.scheme not in ("http", "https") or not host or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise Hold("an explicit approved internal Claude-compatible endpoint is required")
    if any(host == h or host.endswith("." + h) for h in PUBLIC_HOSTS):
        raise Hold("public provider endpoints are forbidden in enterprise mode")
    return value.rstrip("/")


def configured_model_env():
    # Read only relevant model settings, never copy global hooks/plugins/MCP.
    config_dir = Path(os.getenv("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude")))
    path = config_dir / "settings.json"
    settings = read_json(path).get("env", {}) if path.is_file() else {}
    return {key: str(os.environ.get(key) or settings.get(key) or "")
            for key in MODEL_ENV if os.environ.get(key) or settings.get(key)}


def approved_model_env(endpoint):
    config = configured_model_env()
    actual = endpoint_ok(config.get("ANTHROPIC_BASE_URL", ""))
    if actual != endpoint_ok(endpoint):
        raise Hold("Claude endpoint changed; operator must verify the approved endpoint")
    # Do not inherit personal GitHub/Telegram/provider tokens or settings.
    keep = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TZ",
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy",
            "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
            "REQUESTS_CA_BUNDLE", "SYSTEMROOT")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(config, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
               DISABLE_TELEMETRY="1", DISABLE_ERROR_REPORTING="1",
               DISABLE_AUTOUPDATER="1", GIT_TERMINAL_PROMPT="0")
    return env


def project_path(root, name):
    return Path(root).expanduser().resolve() / safe_name(name)


def register(root, name, repo, base, test_argv, endpoint, share_test_output=False):
    path = project_path(root, name)
    if path.exists():
        raise Hold("project already registered; do not silently replace its identity")
    source = Path(repo).expanduser().resolve() if repo else None
    if source is not None:
        identity = source_identity(source)
        if not test_argv or not all(isinstance(x, str) and x for x in test_argv):
            raise Hold("code projects require an operator-specified test argv")
        git(source, "rev-parse", "--verify", base + "^{commit}")
    else:
        identity = None
    configured = configured_model_env()
    approved = endpoint_ok(endpoint or configured.get("ANTHROPIC_BASE_URL", ""))
    if configured.get("ANTHROPIC_BASE_URL") and endpoint_ok(configured["ANTHROPIC_BASE_URL"]) != approved:
        raise Hold("approved endpoint does not match configured Claude endpoint")
    path.mkdir(parents=True, mode=0o700)
    (path / "jobs").mkdir(mode=0o700)
    write_json(path / "enterprise.json", {"name": name, "source": str(source) if source else None,
               "source_identity": identity, "base": base, "test_argv": test_argv,
               "endpoint": approved, "share_test_output": bool(share_test_output), "schema": 1})
    write_json(path / "state.json", {"project": name, "max_open_implement": 1,
               "role_agents": {"implementer": "claude", "reviewer": "claude", "tester": "script"}})
    return path


def load_project(root, name):
    path = project_path(root, name)
    config = read_json(path / "enterprise.json")
    if config.get("name") != name or config.get("schema") != 1:
        raise Hold("invalid project registry")
    if read_json(path / "state.json").get("project") != name:
        raise Hold("queue project identity mismatch")
    return path, config


def prepare_job(project, config, instruction, criteria, priority):
    if not instruction.strip() or not criteria.strip():
        raise Hold("instruction and acceptance criteria are required")
    job_id = uuid.uuid4().hex[:16]
    job = project / "jobs" / job_id
    job.mkdir(mode=0o700)
    spec = {"id": job_id, "project": config["name"], "instruction": instruction,
            "criteria": criteria, "priority": priority, "kind": "report",
            "base_commit": "", "branch": "", "created_at": time.time()}
    try:
        if config["source"]:
            source = Path(config["source"]).resolve()
            if source_identity(source) != config["source_identity"]:
                raise Hold("registered repository identity has changed")
            pinned = git(source, "rev-parse", "--verify", config["base"] + "^{commit}").stdout.strip()
            # Submodules are not silently dropped: their local object sources
            # must be registered and pinned in a later explicit multi-repo adapter.
            entries = git(source, "ls-tree", "-r", pinned).stdout
            if any(line.startswith("160000 ") for line in entries.splitlines()):
                raise Hold("submodule checkout requires explicit multi-repo registration; not supported in v1")
            clone = job / "work"
            clone.mkdir()
            # Fetch the exact object from the approved LOCAL path, even when the
            # selected base exists only in refs/remotes rather than refs/heads.
            # No configured remote, shared object store or source checkout mutation.
            git(clone, "init")
            git(clone, "fetch", "--no-tags", "--no-recurse-submodules", "--", str(source), pinned)
            branch = "crew/" + job_id
            git(clone, "checkout", "-b", branch, pinned)
            if git(clone, "remote").stdout.strip() or head(clone) != pinned:
                raise Hold("isolated local checkout verification failed")
            spec.update(kind="code", base_commit=pinned, branch=branch)
        else:
            (job / "work").mkdir()
        write_json(job / "spec.json", spec)
    except Exception:
        # Leave partial directory for diagnosis, never a valid registered job.
        raise
    return job_id


def task_id(spec, stage, round_no):
    return "ent-" + spec["id"] + "-" + stage + "-" + str(round_no)


def require_no_remote(path):
    if git(path, "remote").stdout.strip():
        raise Hold("unexpected remote in isolated worktree")


def verify_commit(path, base, commit):
    require_no_remote(path)
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit or "") or commit == base:
        raise Hold("missing new implementation commit")
    if git(path, "rev-parse", "--verify", commit + "^{commit}").stdout.strip() != commit:
        raise Hold("commit is not a local immutable object")
    if git(path, "merge-base", "--is-ancestor", base, commit, check=False).returncode:
        raise Hold("commit does not descend from pinned base")


def commit_work(path, base, branch, tid):
    require_no_remote(path)
    if head(path) != base or git(path, "branch", "--show-current").stdout.strip() != branch:
        raise Hold("implementation worktree no longer at its assigned base/branch")
    git(path, "add", "-A")
    git(path, "diff", "--cached", "--check")
    if not git(path, "diff", "--cached", "--quiet", check=False).returncode:
        raise Hold("implementation has no actual change")
    git(path, "-c", "user.name=Enterprise Crew", "-c", "user.email=crew@localhost",
        "commit", "-m", "Enterprise " + tid)
    commit = head(path)
    verify_commit(path, base, commit)
    return commit


def stage_dir(job, stage, round_no, commit):
    path = job / (stage + "-" + str(round_no))
    if not path.exists():
        git(job / "work", "worktree", "add", "--detach", str(path), commit)
    require_no_remote(path)
    if head(path) != commit:
        raise Hold("review/test worktree commit drift")
    return path


def ensure_task(queue, job, spec, stage, round_no, base, work, extra=""):
    tid = task_id(spec, stage, round_no)
    existing = queue.get_task(tid)
    if existing is None:
        # Local review is a distinct session, not an independent model-family
        # approval. Do not claim that it satisfies the Rich PR review policy.
        description = (f"Enterprise job {spec['id']} stage {stage} round {round_no}\n"
                       f"Request: {spec['instruction']}\n"
                       f"Acceptance criteria: {spec['criteria']}\n"
                       f"Assigned directory: {work}\nPinned commit: {base or 'none'}\n"
                       + extra)
        context = {"enterprise": {"job": spec["id"], "stage": stage, "round": round_no,
                                   "cwd": str(work), "base": base,
                                   "review_independence": "session_only",
                                   "kind": spec["kind"]}}
        if base:
            context["worktree_base_sha"] = base
        queue.enqueue(TaskRequest(task_id=tid, task_type=stage, description=description,
                                  branch=spec["branch"], priority=spec["priority"],
                                  project=spec["project"], context=context),
                      ingress="cli.enqueue")
        existing = queue.get_task(tid)
    if (existing is None or existing.project != spec["project"]
            or existing.context.get("enterprise", {}).get("job") != spec["id"]
            or existing.context.get("enterprise", {}).get("cwd") != str(work)
            or existing.context.get("enterprise", {}).get("base") != base):
        raise Hold("task binding mismatch or admission refused")
    return existing


def evidence_path(job, tid):
    return job / (tid + ".evidence.json")


class EnterpriseWorker:
    """A per-process MCP capability bound to a single persisted task and role."""
    def __init__(self, project, job, tid):
        self.project, self.job, self.task_id = Path(project).resolve(), Path(job).resolve(), tid
        self.spec = read_json(self.job / "spec.json")
        if (self.job.parent != self.project / "jobs" or self.job.name != self.spec["id"]
                or read_json(self.project / "state.json").get("project") != self.spec["project"]):
            raise Hold("worker project/job mismatch")
        self.nonce = None
        self.claimed = False

    def owns(self, tid):
        return tid == self.task_id and self.claimed

    def bound(self, queue):
        task = queue.get_task(self.task_id)
        if task is None or task.project != self.spec["project"]:
            raise Hold("task project mismatch")
        ctx = task.context.get("enterprise", {})
        if (ctx.get("job") != self.spec["id"] or ctx.get("stage") != task.task_type
                or task.task_type not in ("implement", "review")):
            raise Hold("task not bound to this worker")
        cwd = Path(ctx["cwd"]).resolve()
        if cwd != Path.cwd().resolve() or not cwd.is_relative_to(self.job.resolve()):
            raise Hold("worker cwd mismatch")
        return task, ctx

    def claim(self, queue, agent="", role=""):
        task, ctx = self.bound(queue)
        expected = ROLES[task.task_type]
        if self.claimed:
            return None
        if agent not in ("", "claude") or role not in ("", expected):
            return {"dispatch_refused": "role outside worker binding"}
        claimed = queue.dequeue(agent="claude", role=expected, claimed_via="mcp",
                                only_task_id=self.task_id)
        if claimed is None:
            return None
        if claimed.task_id != self.task_id:
            raise Hold("queue returned an unrelated task")
        self.nonce = queue.record_dispatch(claimed.task_id, channel="api",
                     agent="claude", target="mcp:claude",
                     lease_owner="mcp:claude", lease_seconds=claim_lease_seconds())
        self.claimed = True
        payload = asdict(claimed)
        if ctx["kind"] == "code":
            names = git(Path(ctx["cwd"]), "ls-files", "-z").stdout.split("\0")
            names = [name for name in names if name]
            payload["workspace_files"] = names[:2000]
            payload["workspace_files_truncated"] = len(names) > 2000
        payload["dispatch_nonce"] = self.nonce
        return payload

    def get_task(self, queue, tid):
        if tid != self.task_id:
            return None
        task, _ = self.bound(queue)
        return asdict(task)

    def submit(self, queue, result):
        try:
            task, ctx = self.bound(queue)
            if not self.owns(result.task_id) or task.status != "in_progress":
                raise Hold("result outside an active worker claim")
            if result.pr_number is not None:
                raise Hold("PR results are forbidden in enterprise mode")
            if result.status == "completed":
                cwd = Path(ctx["cwd"])
                proof = {"task": task.task_id, "stage": task.task_type,
                         "review_independence": "session_only"}
                if ctx["kind"] == "report":
                    report = cwd / "report.md"
                    if report.is_symlink() or not report.is_file() or not report.stat().st_size:
                        raise Hold("report.md must exist and be nonempty")
                    proof["sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
                elif task.task_type == "implement":
                    result.commit = commit_work(cwd, ctx["base"], self.spec["branch"], task.task_id)
                    result.branch = self.spec["branch"]
                    proof["commit"] = result.commit
                elif task.task_type == "review":
                    require_no_remote(cwd)
                    if head(cwd) != ctx["base"] or git(cwd, "status", "--porcelain").stdout.strip():
                        raise Hold("review checkout changed")
                    if result.verdict not in ("approve", "request_changes"):
                        raise Hold("explicit review verdict required")
                    result.commit = ctx["base"]
                    result.branch = self.spec["branch"]
                    proof.update(commit=result.commit, verdict=result.verdict)
                write_json(evidence_path(self.job, task.task_id), proof)
            # The trusted transport binds its own claim; never trust a
            # model-supplied nonce, presenter, commit or external PR.
            result.executor_binding = None
            if result.status != "completed":
                result.branch = result.commit = ""
            queue.submit_result(task.task_id, result, nonce=self.nonce,
                                presenter="mcp:claude", validate_review=True,
                                worker_entry=True, expected_status="in_progress")
            queue.merge_task_context(task.task_id, {
                "result_commit": result.commit, "result_branch": result.branch})
            self.claimed = False
            return {"acknowledged": True, "task_id": task.task_id}
        except Exception as exc:
            # Refuse rather than fall through to the GitHub cascade.
            return {"acknowledged": False, "error": str(exc)[:500]}


def worker_command(project, job, task, config):
    stage = task.context["enterprise"]["stage"]
    # New isolated user config directory per invocation. Model credentials are
    # passed in the environment, not persisted in project/task metadata.
    runtime = job / ("runtime-" + task.task_id + "-" + uuid.uuid4().hex[:8])
    runtime.mkdir(mode=0o700)
    env = approved_model_env(config["endpoint"])
    env["CLAUDE_CONFIG_DIR"] = str(runtime)
    mcp_config = runtime / "mcp.json"
    write_json(mcp_config, {"mcpServers": {"agent_crew": {
        "command": sys.executable,
        "args": ["-m", "agent_crew.enterprise", "worker", str(project), str(job), task.task_id]}}})
    tools = ["Read"]
    allowed = ["Read(./**)"]
    if stage == "implement":
        tools += ["Edit", "Write"]
        allowed += ["Edit(./**)", "Write(./**)"]
    allowed += ["mcp__agent_crew__get_next_task", "mcp__agent_crew__submit_result",
                "mcp__agent_crew__get_task", "mcp__agent_crew__bump_activity"]
    instruction = ("You are the assigned " + ROLES[stage] + ". Call get_next_task first. "
                   "Work ONLY in the assigned directory. Follow its acceptance criteria. "
                   "Do not use GitHub, remote git, other tools, credentials, or other projects. "
                   "Do not commit; the coordinator verifies and commits changes. "
                   "For reports write report.md. For review do not edit files; give explicit "
                   "approve or request_changes with concrete findings and detailed summary. "
                   "Call submit_result with the assigned task_id; no PR or commit number. "
                   "Do not claim success if you could not do the work.")
    return (["claude", "-p", instruction, "--permission-mode", "dontAsk",
             "--strict-mcp-config", "--mcp-config", str(mcp_config),
             "--setting-sources", "user", "--tools", ",".join(tools),
             "--allowedTools", *allowed, "--output-format", "json"], env)


def launch_child(job, tid, command, cwd, env, timeout, *, append=True):
    """Durably record a launch until the caller has reconciled its queue result."""
    marker = job / "launch.json"
    if marker.exists():
        previous = read_json(marker)
        if previous.get("task_id") != tid or previous.get("pid") is not None:
            raise Hold("unreconciled worker launch")
    write_json(marker, {"task_id": tid, "pid": None})
    proc = None
    log_path = job / (tid + ".log")
    try:
        with log_path.open("ab" if append else "wb") as log:
            try:
                proc = subprocess.Popen(command, cwd=cwd, env=env,
                                        stdout=log, stderr=log, start_new_session=True)
                write_json(marker, {"task_id": tid, "pid": proc.pid})
                try:
                    return proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    log.write(b"\nENTERPRISE TIMEOUT\n")
                    return -1
            except OSError:
                log.write(b"\nENTERPRISE EXECUTABLE OR PROCESS ERROR\n")
                if proc is None:
                    return -1
                raise
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            for _ in range(30):
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                raise Hold("worker process group not confirmed stopped")
        # Do not delete before a durable result or explicit recovery. A crash
        # between process exit and queue submission remains reconcilable.
        write_json(marker, {"task_id": tid, "pid": None, "known_stopped": True})


def run_worker(queue, project, job, task, config, timeout):
    if task.status == "completed":
        return queue.get_result(task.task_id)
    if task.status != "pending":
        raise Hold(f"task {task.task_id}: {task.status}; recover or inspect, never duplicate")
    marker = job / "launch.json"
    if marker.exists():
        raise Hold("unreconciled worker launch; use recover after verifying worker stopped")
    command, env = worker_command(project, job, task, config)
    code = launch_child(job, task.task_id, command, task.context["enterprise"]["cwd"],
                        env, timeout)
    current = queue.get_task(task.task_id)
    if current.status == "in_progress":
        raise Hold("worker stopped without a result; recover after checking local log")
    marker.unlink(missing_ok=True)
    if current.status != "completed":
        raise Hold(f"worker did not complete: {current.status}, CLI exit={code}; inspect local log")
    return queue.get_result(task.task_id)


def run_test(queue, job, task, spec, config, timeout):
    if task.status in ("completed", "failed"):
        return queue.get_result(task.task_id)
    if task.status != "pending":
        raise Hold("test task needs recovery")
    cwd = Path(task.context["enterprise"]["cwd"])
    commit = task.context["enterprise"]["base"]
    require_no_remote(cwd)
    if head(cwd) != commit or git(cwd, "diff", "HEAD", "--").stdout:
        raise Hold("test checkout drift")
    marker = job / "launch.json"
    if marker.exists():
        raise Hold("unreconciled test launch")
    # Persist before claiming: even an interruption between claim and spawn
    # can be explicitly recovered, without a duplicate test process.
    write_json(marker, {"task_id": task.task_id, "pid": None, "known_stopped": True})
    claim = queue.dequeue(agent="script", role="tester", claimed_via="api",
                          only_task_id=task.task_id)
    if claim is None or claim.task_id != task.task_id:
        raise Hold("test claim refused")
    nonce = queue.record_dispatch(task.task_id, channel="api", agent="script",
                                  target="enterprise:script", lease_owner="enterprise:script",
                                  lease_seconds=timeout + 30)
    log_path = job / (task.task_id + ".log")
    # Test commands are operator-approved code. They are not an OS sandbox.
    env = {k: v for k, v in os.environ.items()
           if k in ("PATH", "HOME", "LANG", "LC_ALL", "USER", "TZ", "TERM")}
    code = launch_child(job, task.task_id, config["test_argv"], cwd, env, timeout, append=False)
    require_no_remote(cwd)
    unchanged = head(cwd) == commit and not git(cwd, "diff", "HEAD", "--").stdout
    passed = code == 0 and unchanged
    proof = {"task": task.task_id, "stage": "test", "commit": commit,
             "exit_code": code, "tracked_tree_unchanged": unchanged,
             "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest()}
    write_json(evidence_path(job, task.task_id), proof)
    result = TaskResult(task.task_id, "completed" if passed else "failed",
                        f"Operator test exit={code}; tracked tree unchanged={unchanged}",
                        branch=spec["branch"], commit=commit)
    queue.submit_result(task.task_id, result, nonce=nonce, presenter="enterprise:script",
                        worker_entry=True, expected_status="in_progress")
    queue.merge_task_context(task.task_id, {"result_commit": commit, "result_branch": spec["branch"]})
    marker.unlink()
    return result


def run_job(project, config, job_id, timeout):
    job = project / "jobs" / safe_name(job_id)
    spec = read_json(job / "spec.json")
    if spec["project"] != config["name"] or spec["id"] != job_id:
        raise Hold("job identity mismatch")
    if (job / "launch.json").exists():
        raise Hold("unreconciled launch; recover first")
    queue = TaskQueue(str(project / "tasks.db"))
    work = job / "work"
    base = spec["base_commit"]
    feedback = ""
    for round_no in range(MAX_FIX_ROUNDS + 1):
        impl = ensure_task(queue, job, spec, "implement", round_no, base, work, feedback)
        if impl.status == "pending" and base and head(work) != base:
            raise Hold("implementation checkout is not at assigned base")
        run_worker(queue, project, job, impl, config, timeout)
        proof = read_json(evidence_path(job, impl.task_id))
        if proof.get("task") != impl.task_id:
            raise Hold("implementation evidence mismatch")
        if spec["kind"] == "report":
            report = work / "report.md"
            if report.is_symlink() or hashlib.sha256(report.read_bytes()).hexdigest() != proof.get("sha256"):
                raise Hold("report evidence drift")
            return {"state": "PRODUCED_REVIEW_REQUIRED", "report": str(report)}
        commit = proof["commit"]
        verify_commit(work, base, commit)
        review_dir = stage_dir(job, "review", round_no, commit)
        diff = git(work, "diff", spec["base_commit"], commit, "--").stdout
        if len(diff.encode()) > MAX_DIFF_BYTES:
            raise Hold("review diff exceeds bounded context; split the job")
        review = ensure_task(queue, job, spec, "review", round_no, commit, review_dir,
                             "Review this full diff against the acceptance criteria:\n" + diff)
        result = run_worker(queue, project, job, review, config, timeout)
        review_proof = read_json(evidence_path(job, review.task_id))
        if review_proof.get("task") != review.task_id or review_proof.get("commit") != commit:
            raise Hold("review proof not bound to implementation commit")
        if result is None or result.verdict != review_proof.get("verdict"):
            raise Hold("review result missing or inconsistent")
        if result.verdict == "approve":
            test_dir = stage_dir(job, "test", round_no, commit)
            test = ensure_task(queue, job, spec, "test", round_no, commit, test_dir)
            result = run_test(queue, job, test, spec, config, timeout)
            test_proof = read_json(evidence_path(job, test.task_id))
            log_path = job / (test.task_id + ".log")
            if (test_proof.get("task") != test.task_id or test_proof.get("commit") != commit
                    or not log_path.is_file()
                    or hashlib.sha256(log_path.read_bytes()).hexdigest() != test_proof.get("log_sha256")):
                raise Hold("test proof not bound to reviewed commit and actual log")
            if (result and result.status == "completed" and test_proof["exit_code"] == 0
                    and test_proof["tracked_tree_unchanged"]):
                # Never push or merge. Export a local reviewable patch.
                patch = job / "changes.patch"
                patch.write_text(git(work, "diff", "--binary", spec["base_commit"], commit, "--").stdout,
                                 encoding="utf-8")
                return {"state": "LOCAL_VERIFIED_HUMAN_APPROVAL_REQUIRED",
                        "commit": commit, "patch": str(patch),
                        "review_independence": "session_only"}
            # Only explicitly approved test diagnostics are sent to the model.
            # Otherwise preserve evidence locally and stop rather than guessing.
            if not config.get("share_test_output", False):
                raise Hold("test failed; inspect local test log (test-output sharing not enabled)")
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 8000))
                diagnostics = log.read().decode("utf-8", errors="replace")
            feedback = "Fix the test failure. Local test result: " + (
                result.summary if result else "missing result") + "\nBounded test output:\n" + diagnostics
        else:
            feedback = "Address review findings:\n" + "\n".join(result.findings)
        base = commit
    raise Hold("bounded fix rounds exhausted; human decision required")


def recover(project, job_id, confirm_stopped):
    job = project / "jobs" / safe_name(job_id)
    marker = job / "launch.json"
    if not marker.exists():
        raise Hold("no unreconciled model launch; inspect task status")
    data = read_json(marker)
    if data.get("pid"):
        try:
            os.killpg(int(data["pid"]), 0)
        except ProcessLookupError:
            pass
        else:
            raise Hold("previous worker group is still alive")
    if not data.get("known_stopped") and not confirm_stopped:
        raise Hold("verify worker stopped and pass --confirm-stopped")
    queue = TaskQueue(str(project / "tasks.db"))
    task = queue.get_task(data["task_id"])
    if task and task.status == "in_progress":
        queue.requeue(task.task_id, reason="enterprise operator verified worker stopped")
        if queue.get_task(task.task_id).status != "pending":
            raise Hold("queue re-admission refused")
    marker.unlink()
    return "Recovered. Inspect partial edits; run the same job explicitly."


def main():
    parser = argparse.ArgumentParser(prog="crew-enterprise")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("register")
    p.add_argument("name")
    p.add_argument("--repo")
    p.add_argument("--base", default="HEAD")
    p.add_argument("--test-json", default="[]")
    p.add_argument("--endpoint")
    p.add_argument("--share-test-output", action="store_true",
                   help="Allow bounded test diagnostics to be sent to the approved internal model")
    p = sub.add_parser("submit")
    p.add_argument("name")
    p.add_argument("instruction")
    p.add_argument("--criteria", required=True)
    p.add_argument("--priority", type=int, choices=range(1, 6), default=3)
    for command in ("run", "recover", "status"):
        p = sub.add_parser(command)
        p.add_argument("name")
        if command != "status":
            p.add_argument("job")
        if command == "run":
            p.add_argument("--timeout", type=int, default=600)
        if command == "recover":
            p.add_argument("--confirm-stopped", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("project")
    p.add_argument("job")
    p.add_argument("task")
    args = parser.parse_args()
    try:
        if args.command == "worker":
            from agent_crew.mcp_server import build_mcp_server
            binding = EnterpriseWorker(args.project, args.job, args.task)
            build_mcp_server(str(Path(args.project) / "tasks.db"),
                             enterprise_worker=binding).run()
            return
        if args.command == "register":
            argv = json.loads(args.test_json)
            if not isinstance(argv, list):
                raise Hold("test-json must be a JSON argv array")
            print(register(args.root, args.name, args.repo, args.base, argv, args.endpoint, args.share_test_output))
            return
        project, config = load_project(args.root, args.name)
        if args.command == "status":
            queue = TaskQueue(str(project / "tasks.db"))
            tasks = queue.list_tasks()
            for spec_file in sorted((project / "jobs").glob("*/spec.json")):
                spec = read_json(spec_file)
                related = [task for task in tasks if task.context.get("enterprise", {}).get("job") == spec["id"]]
                if not related:
                    print(spec["id"], "SUBMITTED", spec["instruction"])
                else:
                    for task in related:
                        print(task.task_id, task.status, task.summary)
            return
        with project_lock(project):
            if args.command == "submit":
                print(prepare_job(project, config, args.instruction, args.criteria, args.priority))
            elif args.command == "recover":
                print(recover(project, args.job, args.confirm_stopped))
            elif args.command == "run":
                if not 1 <= args.timeout <= 3600:
                    raise Hold("timeout must be between 1 and 3600 seconds")
                print(json.dumps(run_job(project, config, args.job, args.timeout), ensure_ascii=False))
    except (Hold, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print("HOLD:", str(exc), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
