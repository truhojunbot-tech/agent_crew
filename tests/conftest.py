import json
import os
import re
import shutil
import subprocess
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from agent_crew.queue import TaskQueue, _CEA_LINEAGE_PARENT_KEYS
from agent_crew.protocol import TaskRequest, normalize_pr_number
from agent_crew.server import create_app


def pinned_review_test_task(task, *, pr_number=935, reviewed_sha=None):
    """Build a review/test fixture with one canonical PR on either transport."""
    if isinstance(task, TaskRequest):
        if task.task_type not in {"review", "test"}:
            return task
        context = dict(task.context or {})
        pr = (normalize_pr_number(task.pr_number)
              or normalize_pr_number(context.get("pr_number")) or pr_number)
        context["pr_number"] = pr
        if reviewed_sha:
            context.setdefault("reviewed_sha", reviewed_sha)
        return replace(task, pr_number=pr, context=context)
    payload = deepcopy(task)
    if payload.get("task_type") not in {"review", "test"}:
        return payload
    context = dict(payload.get("context") or {})
    if "pr_number" in payload and payload["pr_number"] is None:
        return payload  # Deliberately unpinned refusal fixture.
    pr = (normalize_pr_number(payload.get("pr_number"))
          or normalize_pr_number(context.get("pr_number")) or pr_number)
    payload["pr_number"] = pr
    context["pr_number"] = pr
    if reviewed_sha:
        context.setdefault("reviewed_sha", reviewed_sha)
    payload["context"] = context
    return payload


@pytest.fixture
def project_task_transport(monkeypatch):
    """Give legacy HTTP fixtures their test server's project identity."""
    original_request = TestClient.request
    identities = {}

    def request(client, method, url, *args, **kwargs):
        if url.startswith("/tasks"):
            headers = dict(kwargs.get("headers") or {})
            if not any(key.lower() == "x-agent-crew-project" for key in headers):
                key = id(client)
                if key not in identities:
                    identities[key] = original_request(client, "GET", "/health").json().get("project")
                if identities[key]:
                    headers["X-Agent-Crew-Project"] = identities[key]
                    kwargs["headers"] = headers
        return original_request(client, method, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "request", request)


@pytest.fixture
def pinned_task_transport(monkeypatch, project_task_transport):
    """Migrate legacy task HTTP fixtures to the pinned PR contract."""
    original_post = TestClient.post

    def post(client, url, *args, **kwargs):
        if url == "/tasks" and isinstance(kwargs.get("json"), dict):
            kwargs["json"] = pinned_review_test_task(kwargs["json"], reviewed_sha="a" * 40)
        return original_post(client, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", post)


@pytest.fixture
def legacy_gemini_tester_policy(monkeypatch):
    """Exercise historic provider-tester mechanics without changing #924 policy.

    These tests cover dispatch, attribution and error handling that also serve
    other provider roles. Production role assignment remains script-only for
    general test tasks; #924 tests assert that policy without this fixture.
    """
    from agent_crew import role_mapping
    monkeypatch.setitem(role_mapping.ROLE_PROVIDER_POLICY, "tester", ("gemini", "script"))


@pytest.fixture(autouse=True)
def _agent_crew_process_state():
    """Keep a test's git, provider and policy doubles inside that test (#1522).

    Use a private patch stack so a test calling monkeypatch.undo() cannot
    restore a previous test's caches. Keep aliases to policy tables intact.
    """
    from agent_crew import (
        claude_cloud, context_pack, memory_capture, memory_hybrid, memory_runtime,
        memory_vectors, pane_submit, provenance, queue, role_mapping, server,
        tokenomics_shadow, worktree_default_branch,
    )
    from agent_crew.cea import engine, schema

    tables = (role_mapping.DEFAULT_ROLE_TO_AGENT, role_mapping.LEGACY_AGENT_TO_ROLE,
              role_mapping.TASK_TYPE_TO_ROLE, role_mapping.ROLE_PROVIDER_POLICY)
    originals = [(table, table.copy()) for table in tables]
    with pytest.MonkeyPatch.context() as isolate:
        isolate.setattr(provenance, "_BUILD", None)
        isolate.setattr(provenance, "_REJECTED_COMMIT", None)
        isolate.setattr(engine, "_ENGINE", None)
        # P6 fixtures resume runtimes as a precondition of the behavior under
        # test. Keep their granting verifier local to each test, too.
        isolate.setattr(queue, "_DEFAULT_RUNTIME_AUTHORITY", granting_authority())
        for module, names in (
            (server, ("_AGENT_SLOTS_PARSED", "_AGENT_SLOTS_FILE_CACHE",
                      "_AGENT_SLOTS_FILE_WARNED", "_AGENT_SLOTS_EFFECTIVE",
                      "_PANE_BUSY_LAST", "_unclaimed_lock_notices", "_notice_inflight")),
            (claude_cloud, ("_DISPATCH_PROBE_CACHE", "_DISPATCH_PROBE_WARNING_AT")),
            (worktree_default_branch, ("_DEFAULT_BRANCHES",)),
            (tokenomics_shadow, ("_policies",)),
            (pane_submit, ("_thread_locks",)),
            (context_pack, ("_FORGE_LOGGED_URLS",)),
            (memory_capture, ("_WARNED_UNKNOWN_PROJECTS",)),
            (memory_runtime, ("_UNSERVABLE_LOGGED",)),
            (memory_hybrid, ("_LOCAL_EMBEDDERS",)),
            (memory_vectors, ("_REGISTRIES",)),
        ):
            for name in names:
                isolate.setattr(module, name, type(getattr(module, name))())
        isolate.setattr(memory_hybrid, "_RANKED_GAUGES", memory_hybrid._RANKED_GAUGES.copy())
        isolate.setattr(engine, "_HARNESS_SESSIONS", engine._HARNESS_SESSIONS.copy())
        reset = (schema.load_schema.cache_clear, tokenomics_shadow._resolved_path.cache_clear,
                 memory_capture.project_refusals.reset)
        for clear in reset:
            clear()
        try:
            yield
        finally:
            for clear in reset:
                clear()
            for table, saved in originals:
                table.clear()
                table.update(saved)


@pytest.fixture(autouse=True)
def _gemini_allowed_everywhere_unless_policy_test(monkeypatch, request):
    """#924c: let generic dispatch tests run gemini on tmp non-athena projects.

    Production keeps non-implement Gemini roles Athena-only through
    ``role_mapping.gemini_allowed_for_project``. Tests that exercise dispatch
    mechanics with a gemini agent are not about that policy, so this widens it
    for them only. Tests marked ``gemini_policy`` keep the real allowlist.
    """
    if request.node.get_closest_marker("gemini_policy"):
        return
    from agent_crew import role_mapping
    real = role_mapping.gemini_allowed_for_project
    monkeypatch.setattr(role_mapping, "gemini_allowed_for_project",
                        lambda project, *, task_type=None: True)
    # #1102: the widening is for dispatch mechanics, not role policy. Keep the
    # real rule for the implementation role, which requires a named crew.
    monkeypatch.setattr(role_mapping, "_gemini_may_implement",
                        lambda project: real(project, task_type="implement"))


def pytest_configure(config):
    """Prove to the CEA engine that this interpreter is a test harness.

    ``agent_crew.cea.engine.test_harness_active`` is what lets ``test`` mode be
    anything other than ``off``. It is true only for a pytest session the runner
    registered here, with its own ``Config`` — not because ``pytest`` happens to
    be imported and not because an environment variable says so (review of
    PR #818, HIGH). This hook runs before collection, so suites that build
    ``EngineConfig(mode="test")`` at import time see the harness as active.
    """
    from agent_crew.cea import engine as cea_engine
    cea_engine.register_test_harness(config)


def pytest_unconfigure(config):
    from agent_crew.cea import engine as cea_engine
    cea_engine.unregister_test_harness(config)


@pytest.fixture(autouse=True)
def _tier_legacy_task_posts(monkeypatch, request):
    """Give pre-risk-contract HTTP fixtures an explicit tier at the client boundary.

    The risk-contract tests intentionally submit missing or invalid metadata and
    must exercise the real 422 path. Production request handling is untouched.
    """
    if ("risk_tier" in request.node.path.name
            or "risk_declaration" in request.node.path.name
            or "mandatory_risk" in request.node.path.name
            or "issue_928_declared_inputs" in request.node.path.name):
        return
    if request.node.path.name not in {"test_issue_362_project_identity.py",
                                      "test_runtime_swap.py"}:
        request.getfixturevalue("project_task_transport")
    # Legacy CLI/watch fixtures use the documented default in place of a
    # per-call --risk-tier or issue label. Contract tests above keep it absent.
    monkeypatch.setenv("AGENT_CREW_DEFAULT_RISK_TIER", "1")
    original_post = TestClient.post

    def post(client, url, *args, **kwargs):
        payload = kwargs.get("json")
        if (url == "/tasks" and isinstance(payload, dict)
                and isinstance(payload.get("task_type"), str)):
            context = payload.get("context")
            if (context is None or isinstance(context, dict)):
                context = context or {}
                if "risk_tier" not in context and "risk_declaration" not in context:
                    kwargs["json"] = {**payload, "context": {**context, "risk_tier": 1}}
        return original_post(client, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", post)

    # Older queue-level fixtures also bypass the CLI/HTTP producer adapter.
    # Supply their declaration at that boundary; the #928 contract tests above
    # exercise the unmodified enqueue path, including deliberate refusals.
    original_enqueue = TaskQueue.enqueue

    def enqueue(queue, task, *args, **kwargs):
        if isinstance(task, TaskRequest) and isinstance(task.context, dict):
            lineage_keys = ("prev_task_id", "lineage_root_task_id",
                            *_CEA_LINEAGE_PARENT_KEYS)
            test_authored_root = ("_successor_provenance" not in kwargs
                                  and not any(key in task.context for key in lineage_keys))
            if (test_authored_root and "risk_tier" not in task.context
                    and "risk_declaration" not in task.context):
                task = replace(task, context={**task.context, "risk_tier": 1})
        return original_enqueue(queue, task, *args, **kwargs)

    monkeypatch.setattr(TaskQueue, "enqueue", enqueue)


@pytest.fixture(autouse=True)
def _isolate_shadow_memory_environment(monkeypatch, tmp_path):
    """Keep inherited server memory flags and HOME paths out of every test.

    Capture tests can opt in within their own body with an explicit tmp DB.
    Forge/context-pack flags too: an inherited one hit the live forge (#1020).
    The scrub uses its own MonkeyPatch so a test's ``monkeypatch.undo()``
    cannot bring an inherited key back mid-test.
    """
    scrub = pytest.MonkeyPatch()
    scrub.delenv("AGENT_CREW_MEMORY_INGEST_CONFIG", raising=False)
    for key in tuple(os.environ):
        if key.startswith(("AGENT_CREW_SHADOW_MEMORY_", "AGENT_CREW_ADR001_",
                           "AGENT_CREW_CHECKPOINT_RETENTION",
                           "AGENT_CREW_FORGE_", "AGENT_CREW_CONTEXT_PACK")):
            scrub.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    yield
    scrub.undo()


def gemini_pace_signal(fraction=1, *, age=0, state="OK", family="gemini"):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    fetched = (now - timedelta(seconds=age)).isoformat()
    observation = {"state": "AVAILABLE", "remaining_fraction": fraction,
                   "reset_at": (now + timedelta(hours=2)).isoformat(),
                   "reason": "agy_api_quota"}
    name = "Gemini 4 Neon (High)"
    bucket = {**observation, "family": family, "fetched_at": fetched,
              "model_ids": ["gemini-4-neon-high"], "display_name": name,
              "display_names": [name]}
    return {"generated_at": now.isoformat(), "pools": {
        "gemini": {**observation, "source": "gemini_monitor/quota_cache.json:agy_api_quota"},
        "agy_buckets": {"state": state, "fetched_at": fetched, "buckets": [bucket]}}}


@pytest.fixture(autouse=True)
def _isolate_pool_signal(monkeypatch, tmp_path):
    """Never read the live Quota pool signal (#1033): point it at a tmp file
    reading a fresh ``open``. A missing file is UNKNOWN and parks every
    Claude implement/fix round, so tests that want that remove it."""
    import json as _json
    from agent_crew import pool_signal
    monkeypatch.setenv("AGENT_CREW_GEMINI_MODEL", "Gemini 4 Neon (High)")
    path = tmp_path / "pool-signal" / "pace_signal.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps({
        **gemini_pace_signal(),
        "balance": {"action": "none", "reason": "",
                    "numbers": {"admissions_rule": "open",
                                "admissions_rule_reason": "test default"}}}))
    monkeypatch.setenv(pool_signal.POOL_SIGNAL_ENV, str(path))
    # #1047: never read the live Quota grants file; absent means no grants.
    monkeypatch.setenv(pool_signal.POOL_GRANTS_ENV,
                       str(tmp_path / "pool-signal" / "pool_grants.json"))
    yield


@pytest.fixture(autouse=True)
def _idle_host_load(monkeypatch, tmp_path):
    """Never hold a script test on the real host load (#1082): the gate would
    really sleep. Tests of the gate inject their own reader, sleep and clock."""
    from agent_crew import script_tester
    monkeypatch.setenv("AGENT_CREW_HOST_SUITE_LOCK", str(tmp_path / "host_full_suite.lock"))
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_SLOTS", raising=False)
    monkeypatch.delenv("AGENT_CREW_HOST_SUITE_MIN_MEM_GB", raising=False)
    monkeypatch.setattr(script_tester, "read_load_5m", lambda: 0.0)
    monkeypatch.delenv(script_tester.MAX_LOAD_ENV, raising=False)
    monkeypatch.delenv(script_tester.WORKERS_ENV, raising=False)
    yield


@pytest.fixture(autouse=True)
def _no_pr_labels(monkeypatch):
    """Read every PR as unlabelled (#1082): the merge-time hold check would
    otherwise ask real `gh` about fake repos, fail, and block every merge.
    Hold tests patch ``pr_label_names`` themselves."""
    from agent_crew import github
    monkeypatch.setattr(github, "pr_label_names", lambda *a, **k: set())
    yield


@pytest.fixture(autouse=True)
def _no_merged_pr_times(request, monkeypatch):
    """Report no PR as merged (#1414): admission of a new root would otherwise
    ask real `gh` about fake repos. Tests of the lookup patch ``subprocess.run``
    and mark themselves ``real_merged_pr_times``."""
    if "real_merged_pr_times" not in request.keywords:
        from agent_crew import github
        monkeypatch.setattr(github, "merged_pr_times", lambda *a, **k: {})
    yield


@pytest.fixture(autouse=True)
def _no_pull_bodies(request, monkeypatch):
    """Read every PR body as empty (#1329): a test row would otherwise ask real
    `gh` about fake repos at admission. Tests of the union line patch it."""
    if "real_pull_body" not in request.keywords:
        from agent_crew import github
        monkeypatch.setattr(github, "pull_body", lambda *a, **k: "")
    yield


@pytest.fixture
def admit_crew_run(monkeypatch):
    """Opt-in: admit `crew run` without the #44 trigger (#1006).

    Not autouse — tests that do not request it exercise the real fail-closed
    admission check, so a reintroduced bypass is caught by default.
    """
    from agent_crew import cli
    monkeypatch.setattr(cli, "_require_run_admission", lambda repo, issue: {})


@pytest.fixture(autouse=True)
def _no_live_coordinator_notice_sink(monkeypatch):
    """Keep the server's real notice delivery routes out of every test (#874).

    Crew workers run pytest with the serving environment, so an inherited
    AGENT_CREW_COORDINATOR_NOTICE_CMD posted fixture tasks to the live
    blackboard. Tests that exercise a sink set their own fake one.
    """
    monkeypatch.delenv("AGENT_CREW_COORDINATOR_NOTICE_CMD", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    # Notice wake policy: never ask real `gh` about fixture PRs.
    monkeypatch.setenv("AGENT_CREW_NOTICE_PR_LOOKUP", "0")


#: Every function in `agent_crew.github` that MUTATES something on GitHub.
#: Reads (`get_repo`, `pr_state`, `pr_head_sha`, `branch_has_pr`, …) are left
#: alone: they are safe, and blocking them would push tests toward mocking the
#: whole module and losing coverage of the real call shapes.
GITHUB_WRITE_FUNCTIONS = (
    "post_pr_comment",
    "post_review_comment",
    "post_discussion_comment",
    "create_pr",
    "create_issue",
    "merge_pr",
    "publish_independent_review_status",
)


class GitHubWriteFromTest(AssertionError):
    """Raised when the suite tries to mutate a real GitHub object."""


#: Environment gate for tests that genuinely need the live write path. Default
#: off: absence is refusal, not permission.
LIVE_GITHUB_ENV = "AGENT_CREW_ALLOW_LIVE_GITHUB"
#: The repository such a test is allowed to write to. Must be named explicitly;
#: "whatever repo the checkout points at" is exactly the wrong default.
LIVE_GITHUB_REPO_ENV = "AGENT_CREW_LIVE_GITHUB_REPO"
#: A disposable target has to look disposable. This is a mechanical check, not
#: a guarantee — but it stops the most likely accident, which is pointing the
#: opt-in at the production repo because that is what is already configured.
DISPOSABLE_REPO_PATTERN = re.compile(
    r"(sandbox|scratch|disposable|throwaway|fixture|-test$|_test$)", re.IGNORECASE)


#: `gh` invocations that only READ. Everything else is treated as a write.
#:
#: ⛔An allowlist, not a blocklist. A `gh` verb nobody thought about should fail
#:   closed at a write boundary; the cost of getting that wrong is a test that
#:   says so, and the cost of the reverse is a production mutation.
GH_READ_ONLY_COMMANDS = frozenset({
    ("pr", "view"), ("pr", "list"), ("pr", "diff"), ("pr", "status"),
    ("pr", "checks"), ("issue", "view"), ("issue", "list"),
    ("repo", "view"), ("auth", "status"),
})


#: gh global flags that take a VALUE. Skipping the flag without its value would
#: read that value as the command — `gh --repo o/r pr comment` would look like
#: the command `o/r pr`.
GH_VALUE_FLAGS = frozenset({"--repo", "-R", "--hostname"})


def _gh_command(parts) -> tuple:
    """The (group, verb) of a gh argv, ignoring global flags.

    ⛔Global flags come BEFORE the command: `gh --repo o/r pr comment 1` is a
      valid mutation, and treating any leading flag as "not a command" let it
      through both the block and the approved-target pin (review of PR #264).
      `gh --repo <owner/repo> pr comment --help` exits 0, so this is a form gh
      really accepts, not a theoretical one.
    """
    words = []
    i = 1
    while i < len(parts) and len(words) < 2:
        token = parts[i]
        if token.startswith("-"):
            # Always advances: a value flag consumes its value, anything else
            # consumes itself. Written as one expression because a branchy
            # version can fail to advance and spin — mine did, under a mutation
            # that removed the value-flag case.
            i += 2 if token in GH_VALUE_FLAGS else 1
            continue
        words.append(token)
        i += 1
    return tuple(words)


def _gh_write_argv(argv) -> bool:
    """Is this subprocess argv a GitHub MUTATION?"""
    try:
        parts = [str(a) for a in argv]
    except Exception:  # noqa: BLE001
        return False
    if not parts or os.path.basename(parts[0]) != "gh":
        return False
    command = _gh_command(parts)
    if not command:
        return False                      # `gh --version`, `gh --help`
    if (len(parts) == 5 and parts[1] == "api" and
            re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+", parts[2]) and
            parts[3:] == ["--jq", ".head.sha"]):
        return False                     # Exact PR-head REST read (#606).
    if (len(parts) == 3 and parts[1] == "api" and
            re.fullmatch(r"repos/[^/]+/[^/]+/commits/[0-9a-fA-F]{40}/status", parts[2])):
        return False                     # Exact combined-status REST read.
    if (len(parts) == 3 and parts[1] == "api" and (
            re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+", parts[2]) or
            re.fullmatch(r"repos/[^/]+/[^/]+/branches/[^/]+/protection/"
                         r"required_status_checks", parts[2]))):
        return False                     # Exact PR / required-checks REST reads (#1100).
    if (len(parts) == 6 and parts[1:3] == ["api", "--paginate"] and
            re.fullmatch(r"repos/[^/]+/[^/]+/issues/\d+/events", parts[3]) and
            parts[4:] == ["--jq", '.[] | select(.event=="closed") | .actor.login']):
        return False                     # Exact PR-closure actor REST read.
    return command not in GH_READ_ONLY_COMMANDS


def _gh_argv_repo(argv):
    """The repository named anywhere in a gh argv, or None.

    Handles the global form (`gh --repo o/r pr comment`), the per-command form
    (`gh pr comment --repo o/r`), the short flag and the `=` spelling — a pin
    that only understood one of them would be a pin with a hole in it.
    """
    parts = [str(a) for a in argv]
    for i, token in enumerate(parts):
        if token in ("--repo", "-R") and i + 1 < len(parts):
            return parts[i + 1]
        if token.startswith("--repo="):
            return token.split("=", 1)[1]
        if token.startswith("-R=") :
            return token.split("=", 1)[1]
    return None


def _gh():
    import agent_crew.github as gh

    return gh


def live_github_approval(env=None, production_repo=None) -> tuple:
    """``(approved, reason)`` for running a `live_github` test.

    Three conditions, all required:

      * `AGENT_CREW_ALLOW_LIVE_GITHUB` is truthy — an operator said yes, on
        this run, out loud;
      * `AGENT_CREW_LIVE_GITHUB_REPO` names the target — never inferred;
      * that target is not the repository this checkout points at, and its name
        marks it as disposable.

    The second and third exist because the first is easy to leave switched on.
    """
    env = os.environ if env is None else env
    if str(env.get(LIVE_GITHUB_ENV, "")).strip().lower() not in ("1", "true", "yes", "on"):
        return (False, f"{LIVE_GITHUB_ENV} is not set")
    target = str(env.get(LIVE_GITHUB_REPO_ENV, "")).strip()
    if not target:
        return (False, f"{LIVE_GITHUB_REPO_ENV} is not set — a live test must "
                       f"name its disposable target")
    if production_repo is None:
        try:
            production_repo = _gh().get_repo(
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        except Exception:  # noqa: BLE001
            production_repo = None
    if production_repo and target == production_repo:
        return (False, f"{LIVE_GITHUB_REPO_ENV}={target!r} is this checkout's own "
                       f"repository, not a disposable target")
    if not DISPOSABLE_REPO_PATTERN.search(target):
        return (False, f"{LIVE_GITHUB_REPO_ENV}={target!r} does not look disposable "
                       f"(expected one of sandbox/scratch/disposable/throwaway/"
                       f"fixture/-test)")
    return (True, f"approved for {target}")


def _install_gh_transport_guard(monkeypatch, gh, sink, observing, target=None):
    """Guard `gh` mutations at the subprocess boundary.

    Below every import alias, because that is the level a test cannot capture
    early. Reads pass through untouched — the suite depends on `pr_state` and
    `pr_head_sha`, and blocking those would push tests toward mocking the whole
    module and lose coverage of the real call shapes.

    `target` is set only for an approved live test: then a mutation is allowed
    if and only if it names that repository on the command line.
    """
    real_run = gh.subprocess.run

    def guarded_run(argv, *args, **kwargs):
        if not _gh_write_argv(argv):
            return real_run(argv, *args, **kwargs)
        parts = [str(a) for a in argv]
        if target is not None:
            repo = _gh_argv_repo(parts)
            if repo == target:
                return real_run(argv, *args, **kwargs)
            msg = (f"a gh mutation reached the transport layer targeting "
                   f"{repo!r}, but the approved disposable target is "
                   f"{target!r}: {' '.join(parts[:4])}")
            # ⛔Recorded as well as raised, on the SAME sink the default path
            #   uses. The helpers swallow exceptions, so a refusal that is only
            #   raised is invisible to the test that caused it.
            sink.append({"fn": "gh", "args": tuple(parts[:4]), "kwargs": {},
                         "refused": msg})
            raise GitHubWriteFromTest(msg)
        sink.append({"fn": "gh", "args": tuple(parts[:4]), "kwargs": {}})
        if observing:
            class _R:
                returncode = 0
                stdout = ""
                stderr = ""
            return _R()
        msg = (f"a gh MUTATION was issued from a test: {' '.join(parts[:4])}. "
               f"This was caught below the import alias, which means something "
               f"called a writer the fixture could not patch by name.")
        raise GitHubWriteFromTest(msg)

    monkeypatch.setattr(gh.subprocess, "run", guarded_run)


def _pinned_to_repo(name, fn, target):
    """Allow `fn` only when it is explicitly told to write to `target`.

    The repo is read out of the CALL, via the function's own signature, so this
    holds for every write helper and for any added later. Three refusals:

      * the function has no `repo` parameter — we cannot prove where it writes;
      * `repo` was not passed, or passed as None — it would fall back to the
        checkout's origin, i.e. production;
      * `repo` names something other than the approved disposable target.
    """
    import functools
    import inspect

    @functools.wraps(fn)
    def _guarded(*args, **kwargs):
        try:
            bound = inspect.signature(fn).bind(*args, **kwargs)
        except TypeError:
            raise GitHubWriteFromTest(
                f"agent_crew.github.{name}() called with arguments that do not "
                f"match its signature; refusing to guess the target"
            )
        if "repo" not in bound.signature.parameters:
            raise GitHubWriteFromTest(
                f"agent_crew.github.{name}() has no `repo` parameter, so an "
                f"approved live test cannot prove where it writes"
            )
        bound.apply_defaults()
        repo = bound.arguments.get("repo")
        if not repo:
            raise GitHubWriteFromTest(
                f"agent_crew.github.{name}() was called without an explicit "
                f"`repo`; it would fall back to this checkout's origin — pass "
                f"repo={target!r}"
            )
        if repo != target:
            raise GitHubWriteFromTest(
                f"agent_crew.github.{name}() targets {repo!r}, but the approved "
                f"disposable target is {target!r}"
            )
        return fn(*args, **kwargs)

    return _guarded


def _blocked_live(name, why):
    def _raise(*args, **kwargs):
        raise GitHubWriteFromTest(
            f"agent_crew.github.{name}() was called from an UNAPPROVED "
            f"live_github test: {why}"
        )
    return _raise


@pytest.fixture
def github_writes():
    """Opt in to OBSERVING GitHub writes instead of failing on them.

    A test that exercises a code path whose side effect is a GitHub comment
    requests this fixture and gets the recorded calls. Nothing reaches the
    network either way — this only changes whether an attempt is a defect or
    the thing under test.
    """
    return []


@pytest.fixture(autouse=True)
def _no_github_writes(request, github_writes_recorder, monkeypatch):
    """⛔The default suite may not write to GitHub. Ever.

    Not hypothetical caution. `tests/unit/test_issue_250_terminal_pr_gate.py`
    used `PR = 241` — a real, merged PR — and drove the real result handler,
    which posts a review comment for any review result carrying a pr_number.
    Nothing patched that path, so **every full-suite run posted three comments
    to PR #241**: 228 of that PR's 263 comments were fixture data, 76 from each
    of three test task ids. Two older tests were doing the same to PR #42 (#263).

    Individual tests remembering to patch is precisely what failed, so the block
    is autouse and sits at the boundary. Two escapes, both explicit:

      * request the `github_writes` fixture — the call is recorded and returns
        success, for tests whose subject IS the side effect;
      * mark `@pytest.mark.live_github` — no stubbing at all, for a deliberate
        smoke test that must point at a disposable target.
    """
    if "live_github" in request.keywords:
        approved, why = live_github_approval()
        if approved:
            # ⛔Approval names a target; it does not hand over the write
            #   functions. They all take `repo=None` and fall back to
            #   `get_repo()`, which resolves to the real checkout's origin — so
            #   an approved test calling `post_pr_comment(241, "x")` with no
            #   repo would write to PRODUCTION, which is the thing the marker
            #   was granted an exception from (review of PR #264). Every write
            #   is therefore pinned to the approved repository at the boundary.
            target = str(os.environ.get(LIVE_GITHUB_REPO_ENV, "")).strip()
            for name in GITHUB_WRITE_FUNCTIONS:
                fn = getattr(_gh(), name, None)
                if fn is not None:
                    monkeypatch.setattr(_gh(), name, _pinned_to_repo(name, fn, target))
            # ...and below the aliases, where a module-level import cannot dodge it.
            _install_gh_transport_guard(monkeypatch, _gh(), github_writes_recorder,
                                        False, target=target)
            yield
            refusals = [c["refused"] for c in github_writes_recorder
                        if isinstance(c, dict) and c.get("refused")]
            if refusals:
                # ⛔The helpers wrap their `gh` calls in `except Exception`, so a
                #   refusal that is merely raised is swallowed and the offending
                #   test still passes. The attempt is the defect.
                raise GitHubWriteFromTest(
                    "an approved live test tried to write outside its target:\n  "
                    + "\n  ".join(refusals))
            return
        if not approved:
            # ⛔The marker is a REQUEST, not permission. Left as a bare escape,
            #   any test could opt itself out of the boundary and a normal
            #   `pytest` run would write to the production repo again — the
            #   exact hole this whole guard exists to close (review of PR #264).
            #   Unapproved means skipped AND still stubbed: if some future
            #   collection path runs it anyway, it still cannot write.
            for name in GITHUB_WRITE_FUNCTIONS:
                if hasattr(_gh(), name):
                    monkeypatch.setattr(_gh(), name, _blocked_live(name, why))
            _install_gh_transport_guard(monkeypatch, _gh(), github_writes_recorder,
                                        False, target=None)
            pytest.skip(f"live_github test not approved: {why}")
        yield
        return

    import agent_crew.github as gh

    observing = "github_writes" in request.fixturenames
    sink = request.getfixturevalue("github_writes") if observing else github_writes_recorder

    def _stub(name):
        def _call(*args, **kwargs):
            sink.append({"fn": name, "args": args, "kwargs": kwargs})
            if observing:
                return True
            # ⛔Raised AND recorded. Raising alone is not enough: the dispatcher
            #   wraps GitHub calls in `except Exception: logger.exception`, so a
            #   blocked write is swallowed and the offending test still passes —
            #   which is how three of them targeted a real PR through dozens of
            #   green runs. The teardown turns a swallowed attempt into a failure.
            raise GitHubWriteFromTest(
                f"agent_crew.github.{name}() was called from a test. The suite "
                f"must not mutate real GitHub objects — patch it, request the "
                f"`github_writes` fixture if the write is the thing under test, "
                f"or mark the test @pytest.mark.live_github with a disposable "
                f"target."
            )
        return _call

    for name in GITHUB_WRITE_FUNCTIONS:
        if hasattr(gh, name):
            monkeypatch.setattr(gh, name, _stub(name))
    # ⛔The function stubs are the readable half; this is the load-bearing one.
    #   Patching `agent_crew.github.post_pr_comment` does nothing to a name a
    #   test module already bound with `from agent_crew.github import
    #   post_pr_comment` at collection time — that alias is captured before any
    #   fixture runs and calls the ORIGINAL (review of PR #264). Every helper
    #   ultimately reaches `subprocess.run(["gh", ...])`, and `subprocess.run`
    #   is resolved through the module at call time, so guarding it there is
    #   below every alias.
    _install_gh_transport_guard(monkeypatch, gh, sink, observing, target=None)
    yield
    if not observing and github_writes_recorder:
        calls = "\n  ".join(f"{c['fn']}(kwargs={c['kwargs']})"
                             for c in github_writes_recorder)
        raise GitHubWriteFromTest(
            "this test tried to mutate GitHub; the call was blocked, but the "
            f"attempt is the defect:\n  {calls}"
        )



#: tmux subcommands that WRITE into a pane. `send-keys` and the buffer pair are
#: how the dispatcher delivers a task block; everything else tmux offers here
#: (capture-pane, list-panes, display-message, new-session) only reads or works
#: on the suite's own throwaway session, so it passes through.
TMUX_INJECTION_SUBCOMMANDS = ("send-keys", "paste-buffer", "load-buffer")


def _tmux_injection_argv(argv) -> bool:
    """Is this subprocess argv a tmux write INTO a pane?"""
    if isinstance(argv, (str, bytes)):
        return False
    try:
        parts = [str(a) for a in argv]
    except TypeError:
        return False
    if not parts or os.path.basename(parts[0]) != "tmux":
        return False
    return any(part in TMUX_INJECTION_SUBCOMMANDS for part in parts[1:])


@pytest.fixture
def github_writes_recorder():
    return []


@pytest.fixture(autouse=True)
def _mock_pane_alive_for_push(request):
    """Default all pane liveness checks to True in unit tests.

    Tests that need to simulate dead panes use monkeypatch to override
    agent_crew.server._pane_alive_for_push themselves.
    """
    if "no_pane_alive_mock" in request.keywords:
        yield
        return
    with patch("agent_crew.server._pane_alive_for_push", return_value=True):
        yield


@pytest.fixture
def tmux_injections():
    """Every pane write the suite attempted, as argv tuples."""
    return []


@pytest.fixture(autouse=True)
def _no_tmux_injection(request, tmux_injections, monkeypatch):
    """Keep pane writes issued by a test inside the test.

    A pane id in a fixture is a plausible-looking string, but tmux hands the
    same ids to real panes: `pane_map={"reviewer": "%91"}` pushed a fixture task
    block into a live session on this machine roughly every time the suite ran.
    Guarded at the subprocess boundary, below every import alias, for the same
    reason the gh guard sits there — a test cannot capture it early.

    Pane writes are recorded and answered with fake success. This preserves
    assertions about dispatch attempts while making every test scope incapable
    of reaching the real tmux server; broad production exception handlers
    cannot swallow this containment boundary.
    """
    if "allow_tmux_injection" in request.keywords:
        yield
        return

    real_run = subprocess.run

    def guarded_run(argv, *args, **kwargs):
        if not _tmux_injection_argv(argv):
            return real_run(argv, *args, **kwargs)
        tmux_injections.append(tuple(str(a) for a in argv))
        class _R:
            returncode = 0
            stdout = ""
            stderr = ""
        return _R()

    monkeypatch.setattr(subprocess, "run", guarded_run)
    yield


@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def task_queue(tmp_db):
    return TaskQueue(tmp_db)


@pytest.fixture
def test_client(tmp_db):
    # Keep the shared HTTP fixture on a valid role map. Individual tests may
    # submit test results directly; the default tester provider is script.
    state_path = f"{tmp_db}.state.json"
    with open(state_path, "w") as f:
        json.dump({"role_agents": {"implementer": "codex", "reviewer": "claude",
                                   "tester": "script"}}, f)
    app = create_app(tmp_db, state_path=state_path)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def tmux_session():
    if not shutil.which("tmux"):
        pytest.skip("tmux not available")
    subprocess.run(["tmux", "new-session", "-d", "-s", "test_crew"], capture_output=True)
    yield "test_crew"
    subprocess.run(["tmux", "kill-session", "-t", "test_crew"], capture_output=True)


@pytest.fixture
def resolve_approved():
    """Valid resolve body approving a gate — {"status": "approved"}."""
    return {"status": "approved"}


@pytest.fixture
def resolve_rejected():
    """Valid resolve body rejecting a gate — {"status": "rejected"}."""
    return {"status": "rejected"}


@pytest.fixture
def stub_agents(tmp_path):
    scripts = {}
    for agent in ["claude", "codex"]:
        script = tmp_path / f"{agent}_stub.sh"
        script.write_text("#!/bin/sh\necho stub agent running\n")
        script.chmod(0o755)
        scripts[agent] = str(script)
    return scripts


# ── P6 loosening authority for the suites ────────────────────────────────────
#
# A runtime with no verifier refuses every loosening (`RefuseAllLoosening`), which
# is the fail-closed default and is tested directly in
# `tests/unit/test_sev0_runtime_authority.py`. Suites that legitimately resume a
# runtime need a *verifier that grants*, not a bypass — so they get a real
# `SnapshotLooseningAuthority` over a signed fake snapshot carrying the decision
# record they cite. The verification path under test is the production one; only
# the snapshot is a fixture.

TEST_BUILD_COMMIT = "b" * 40
TEST_DECISION_ID = "D-51-9"
TEST_OWNER_PRINCIPALS = ("owner", "owner:test", "owner:hojun", "owner:alfred", "owner:cli")


def signed_snapshot(*, decision_ids=(TEST_DECISION_ID,), principals=TEST_OWNER_PRINCIPALS,
                    build_commits=(TEST_BUILD_COMMIT,), runtimes=(), generation=7):
    """A `PolicySnapshotProvider` whose snapshot verifies as VALID."""
    from agent_crew.cea.providers import PolicySnapshotRef, SignatureStatus
    from agent_crew.cea.receipt import DecisionRev

    records = tuple(
        DecisionRev(decision_id=d, body_hash="a" * 32, principals=tuple(principals),
                    build_commits=tuple(build_commits), runtimes=tuple(runtimes))
        for d in decision_ids)

    class _Snapshots:
        def current(self, intent=None):
            return PolicySnapshotRef(generation=generation, hash="h" * 16, produced_at=None,
                                     decisions=records, in_scope=records,
                                     signature=SignatureStatus.VALID)

    return _Snapshots()


def granting_authority(**kw):
    """The production verifier, pointed at a snapshot that does grant."""
    from agent_crew.queue import SnapshotLooseningAuthority
    build = kw.pop("build_commit", TEST_BUILD_COMMIT)
    return SnapshotLooseningAuthority(signed_snapshot(**kw), build_commit=build)


@pytest.fixture
def unprotected_pr_destination(monkeypatch):
    """Supply typed outside-scope evidence while exercising the real probe."""
    real_run = subprocess.run
    reads = []

    def run(args, *positional, **kwargs):
        if (len(args) == 3 and args[:2] == ["gh", "api"]
                and re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+", args[2])):
            reads.append(args[2])
            return subprocess.CompletedProcess(
                args, 0, json.dumps({"base": {"ref": "main"}}), "")
        if (len(args) == 3 and args[:2] == ["gh", "api"]
                and re.fullmatch(r"repos/[^/]+/[^/]+/branches/main/protection/"
                                 r"required_status_checks", args[2])):
            reads.append(args[2])
            return subprocess.CompletedProcess(
                args, 1, json.dumps({"status": "404", "message": "Branch not protected"}),
                "gh: Branch not protected (HTTP 404)")
        return real_run(args, *positional, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    return reads
