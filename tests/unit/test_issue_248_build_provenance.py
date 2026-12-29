"""#248 — a dispatcher must be able to say which build it is running.

#247 found that GitHub `main` carried #238 while all four live servers were
still importing an older checkout, so the merged fix had never executed. The
gap was invisible because "the server is up" and "the server is up on the
merged code" were separate questions and only the first had an answer.

The tests that matter here are the ones that stop this tool from recreating the
bug it exists to catch:

  * a report must describe the code the process LOADED, not the checkout at the
    moment you ask — otherwise a later `git pull` makes a stale server look
    current, which is exactly #247 with extra steps;
  * "I cannot tell" must stay distinguishable from "current";
  * nothing here may pull, restart or repair anything.
"""

import json
import os
import subprocess

import pytest

from agent_crew import provenance as prov


def _run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)


def _repo(tmp_path, content="VERSION = 1\n"):
    """A throwaway checkout shaped like the real one: <repo>/src/agent_crew."""
    repo = tmp_path / "checkout"
    pkg = repo / "src" / "agent_crew"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(content)
    _run("git", "init", "-q", ".", cwd=repo)
    _run("git", "config", "user.email", "t@example.com", cwd=repo)
    _run("git", "config", "user.name", "t", cwd=repo)
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "first", cwd=repo)
    return repo, pkg


def _head(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


# ── 1. it describes THIS process's code ───────────────────────────────


def test_capture_reports_the_checkout_it_is_pointed_at(tmp_path):
    repo, pkg = _repo(tmp_path)

    b = prov.capture(str(pkg))

    assert b["commit"] == _head(repo)
    assert b["ref"] in ("main", "master")
    assert b["dirty"] is False
    assert b["source_file_count"] == 1
    assert b["code_fingerprint"]
    assert b["pid"] == os.getpid()
    assert b["started_at"] <= b["captured_at"]


def test_build_is_frozen_after_the_first_call():
    """`build()` is a fact about the process, not a live query."""
    first = prov.build()
    second = prov.build()

    assert first == second
    assert first is not second, "callers must not be able to mutate the frozen build"


# ── 2. ★the regression this whole issue is about ──────────────────────


def test_a_later_git_pull_does_not_make_a_stale_process_look_current(tmp_path):
    """★A process reports the build it LOADED, not the checkout as it is now.

    This is #247 in miniature: the server keeps executing the old bytes while
    someone advances the checkout. A `git rev-parse HEAD` at request time would
    answer with the NEW sha and call the stale runtime current — the exact
    mistake that let a merged fix sit undeployed while being reported as live.
    """
    repo, pkg = _repo(tmp_path)
    loaded = prov.capture(str(pkg))          # the process starts here...

    (pkg / "__init__.py").write_text("VERSION = 2\n")   # ...someone deploys
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "the fix", cwd=repo)
    new_head = _head(repo)

    snap = prov.snapshot(project="p", build_info=loaded)

    assert snap["commit"] == loaded["commit"], "the frozen build moved — it must not"
    assert snap["commit"] != new_head
    assert snap["checkout_commit"] == new_head
    assert snap["checkout_moved_since_start"] is True
    assert snap["source_changed_since_start"] is True


def test_source_change_alone_marks_the_runtime_stale(tmp_path):
    """An uncommitted edit still means the loaded bytes are gone from disk."""
    repo, pkg = _repo(tmp_path)
    loaded = prov.capture(str(pkg))

    (pkg / "__init__.py").write_text("VERSION = 99\n")   # not committed

    snap = prov.snapshot(build_info=loaded)
    assert snap["checkout_moved_since_start"] is False
    assert snap["source_changed_since_start"] is True


def test_an_identical_rewrite_is_not_a_change(tmp_path):
    """Content-addressed, not mtime-based: a no-op pull is not a false alarm."""
    repo, pkg = _repo(tmp_path)
    loaded = prov.capture(str(pkg))

    (pkg / "__init__.py").write_text("VERSION = 1\n")    # same bytes, new mtime
    os.utime(pkg / "__init__.py", (0, 0))

    assert prov.snapshot(build_info=loaded)["source_changed_since_start"] is False


def test_the_fingerprint_notices_a_new_or_moved_file(tmp_path):
    repo, pkg = _repo(tmp_path)
    before, _ = prov.fingerprint_source(str(pkg))

    (pkg / "extra.py").write_text("x = 1\n")
    after, n = prov.fingerprint_source(str(pkg))
    assert after != before and n == 2

    os.rename(pkg / "extra.py", pkg / "renamed.py")
    moved, _ = prov.fingerprint_source(str(pkg))
    assert moved != after, "a rename with identical content must still register"


# ── 3. grading against an expected ref ────────────────────────────────


def test_a_build_containing_the_expected_ref_is_current(tmp_path):
    repo, pkg = _repo(tmp_path)
    expected = _head(repo)
    (pkg / "__init__.py").write_text("VERSION = 2\n")
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "later", cwd=repo)

    snap = prov.snapshot(build_info=prov.capture(str(pkg)))
    assert prov.compare(expected, snap=snap)["status"] == prov.CURRENT


def test_a_build_predating_the_expected_ref_is_stale(tmp_path):
    """★The #247 shape: the fix is merged, the process is older."""
    repo, pkg = _repo(tmp_path)
    loaded = prov.capture(str(pkg))                       # process starts on old code
    (pkg / "fix.py").write_text("fixed = True\n")
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "the merged fix", cwd=repo)
    merged = _head(repo)

    result = prov.compare(merged, snap=prov.snapshot(build_info=loaded))

    assert result["status"] == prov.STALE
    assert "predates" in result["reason"] or "no longer on disk" in result["reason"]


def test_changed_source_overrides_a_current_sha(tmp_path):
    """⛔A matching SHA is not enough. If the loaded files are gone from disk,
    the process is running code nobody can read any more — reporting that as
    `current` would be the same false assurance #247 was given."""
    repo, pkg = _repo(tmp_path)
    loaded = prov.capture(str(pkg))
    expected = loaded["commit"]
    (pkg / "__init__.py").write_text("VERSION = 3\n")     # loaded bytes now gone

    result = prov.compare(expected, snap=prov.snapshot(build_info=loaded))

    assert result["status"] == prov.STALE
    assert "no longer on disk" in result["reason"]


@pytest.mark.parametrize("expected,expect_reason", [
    ("", "no expected ref"),
    ("refs/heads/does-not-exist", "not resolvable"),
])
def test_unanswerable_comparisons_report_unknown_not_current(tmp_path, expected, expect_reason):
    """⛔`unknown` is never collapsed into `current` — #248 requires a build we
    cannot grade to fail validation, not to pass quietly."""
    repo, pkg = _repo(tmp_path)
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))

    result = prov.compare(expected, snap=snap)

    assert result["status"] == prov.UNKNOWN
    assert expect_reason in result["reason"]


def test_a_non_git_source_root_is_unknown_not_a_crash(tmp_path):
    pkg = tmp_path / "plain" / "src" / "agent_crew"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("x = 1\n")

    b = prov.capture(str(pkg))
    assert b["commit"] == ""
    assert prov.compare("anything", snap=prov.snapshot(build_info=b))["status"] == prov.UNKNOWN


def test_provenance_never_raises_when_git_is_unusable(tmp_path, monkeypatch):
    """A health endpoint must answer even on a host with no git."""
    repo, pkg = _repo(tmp_path)      # build the fixture BEFORE breaking git:
                                     # prov.subprocess is the shared module, so
                                     # patching it patches this file's helpers too.

    def boom(*a, **k):
        raise FileNotFoundError("git: not found")

    monkeypatch.setattr(prov.subprocess, "run", boom)

    b = prov.capture(str(pkg))
    assert b["commit"] == "" and b["code_fingerprint"]
    assert prov.compare("HEAD", snap=prov.snapshot(build_info=b))["status"] == prov.UNKNOWN


# ── 4. read-only by contract ──────────────────────────────────────────


def test_provenance_only_ever_runs_read_only_git(tmp_path, monkeypatch):
    """⛔#248's safety line: this must never pull, reset, checkout or restart.

    Asserted on the actual argv rather than by reading the code, so a future
    edit that adds a `git pull` here fails the suite instead of shipping.
    """
    repo, pkg = _repo(tmp_path)      # fixture first — its own `git init` is not
                                     # part of what provenance runs.
    seen = []
    real = subprocess.run

    def spy(args, **kw):
        seen.append(list(args))
        return real(args, **kw)

    monkeypatch.setattr(prov.subprocess, "run", spy)
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))
    prov.compare(snap["commit"], snap=snap)

    read_only = {"rev-parse", "status", "merge-base", "cat-file", "show-ref", "log"}
    for argv in seen:
        assert argv[0] == "git", argv
        verb = argv[3] if argv[1] == "-C" else argv[1]
        assert verb in read_only, f"provenance ran a non-read-only git verb: {argv}"


# ── 5. the operational surface ────────────────────────────────────────


def _client(tmp_db, project="agent_crew"):
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    return TestClient(create_app(db_path=tmp_db, pane_map={}, port=8105,
                                 project=project, watchdog_disabled=True,
                                 anomaly_disabled=True))


def test_health_carries_the_build(tmp_db):
    """The thing that polls "is it up?" must also answer "up on what?"."""
    with _client(tmp_db) as c:
        body = c.get("/health").json()

    assert body["status"] == "ok"
    b = body["build"]
    assert b["commit"] and b["code_fingerprint"]
    assert b["pid"] and b["started_at"]
    assert b["source_root"].endswith("agent_crew")
    assert b["checkout_moved_since_start"] is False


def test_health_reports_unknown_commit_until_git_and_tree_recover(tmp_db, tmp_path, monkeypatch):
    repo, pkg = _repo(tmp_path)
    monkeypatch.setattr(prov, "source_root", lambda: str(pkg))
    git = prov._git
    monkeypatch.setattr(prov, "_git", lambda *args: "")
    with _client(tmp_db) as client:
        missing = client.get("/health").json()["build"]
        assert missing["commit"] is None
        assert missing["commit_short"] == "?"
        assert missing["commit_unknown"] == "rev-parse HEAD unavailable"

        monkeypatch.setattr(prov, "_git", git)
        with monkeypatch.context() as transient:
            transient.setattr(prov, "fingerprint_commit_tree", lambda *args: ("", 0))
            unverified = client.get("/health").json()["build"]
            assert unverified["commit"] is None
            assert unverified["commit_short"] == "?"
            assert unverified["commit_unknown"] == "package fingerprint unavailable"

        recovered = client.get("/health").json()["build"]
        assert recovered["commit"] == _head(repo)
        assert recovered["commit_short"] == recovered["commit"][:9]
        assert "commit_unknown" not in recovered
        assert recovered["code_fingerprint"] == missing["code_fingerprint"]


def test_provenance_endpoint_grades_against_an_expected_ref(tmp_db):
    with _client(tmp_db) as c:
        snap = c.get("/provenance").json()
        graded = c.get("/provenance", params={"expect": snap["commit"]}).json()
        stale = c.get("/provenance", params={"expect": "refs/heads/nope"}).json()

    assert snap["project"] == "agent_crew" and snap["port"] == 8105
    assert stale["expected"]["status"] == prov.UNKNOWN
    # A dirty checkout is confirmable only if its loaded files match the
    # expected commit's tree. Edits to loaded code remain unconfirmable (#256).
    if snap["dirty"]:
        if graded["expected"]["status"] == prov.CURRENT:
            assert "loaded files match its tree" in graded["expected"]["reason"]
        else:
            assert graded["expected"]["status"] == prov.UNKNOWN
            assert "dirty" in graded["expected"]["reason"]
    else:
        assert graded["expected"]["status"] == prov.CURRENT


def test_startup_records_the_build_in_the_durable_event_stream(tmp_path):
    """#248 AC4: a before/after cohort must be cuttable on the PROCESS
    boundary. Merge time is not that boundary — #247 is the proof."""
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    db = str(tmp_path / "t.db")
    with TestClient(create_app(db_path=db, pane_map={}, port=8105,
                               project="alpha_engine", watchdog_disabled=True,
                               anomaly_disabled=True)):
        pass

    events = [json.loads(l) for l in open(tmp_path / "context_events.jsonl")]
    rec = [e for e in events if e["event_type"] == "build_provenance"]
    assert len(rec) == 1
    assert rec[0]["project"] == "alpha_engine"
    assert rec[0]["commit"] and rec[0]["code_fingerprint"]
    assert rec[0]["started_at"] and rec[0]["pid"]


def test_a_broken_provenance_read_does_not_stop_the_server(tmp_path, monkeypatch):
    """Observability may never be the thing that takes a dispatcher down."""
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    monkeypatch.setattr("agent_crew.server._prov.snapshot",
                        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    db = str(tmp_path / "t.db")
    with TestClient(create_app(db_path=db, pane_map={}, port=8105,
                               project="p", watchdog_disabled=True,
                               anomaly_disabled=True)) as c:
        assert c.get("/tasks", headers={"X-Agent-Crew-Project": "p"}).status_code == 200


# ── 6. the CLI gate ───────────────────────────────────────────────────


def test_a_server_too_old_to_answer_is_stale_not_unreachable(monkeypatch, tmp_path):
    """★The first thing this tool meets in production.

    A pre-#248 dispatcher answers 404 on /provenance. Reporting that as
    "unreachable" would file the exact condition #248 exists to surface under
    "probably just down" — so it is a staleness verdict with its own label, and
    it fails the gate.
    """
    import urllib.error

    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    (tmp_path / "alpha_engine").mkdir()
    (tmp_path / "alpha_engine" / "state.json").write_text(json.dumps({"port": 8101}))

    def not_found(*a, **k):
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", not_found)
    res = CliRunner().invoke(crew_cli.crew, ["provenance", "--base", str(tmp_path)])

    assert "STALE" in res.output and "pre-#248" in res.output
    assert res.exit_code == 1, "a stale runtime must fail the gate"


def _down_project(tmp_path, monkeypatch, port=8199):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "state.json").write_text(json.dumps({"port": port}))

    def refused(*a, **k):
        raise ConnectionRefusedError("nope")

    monkeypatch.setattr("urllib.request.urlopen", refused)


def test_a_down_server_is_reported_distinctly_but_still_fails_the_gate(
    monkeypatch, tmp_path,
):
    """★"I could not ask" is not "it is old" — but it is also not a pass.

    The label stays distinct from STALE, because the two are different facts
    and an operator acts on them differently. The EXIT CODE does not: a server
    that cannot be asked is no evidence that it runs the expected build, so a
    validation gated on provenance must not go green while one target could be
    on any build or absent entirely (review of PR #249). Same principle as
    `compare`, where `unknown` is never folded into `current`.
    """
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    _down_project(tmp_path, monkeypatch)
    res = CliRunner().invoke(crew_cli.crew,
                             ["provenance", "--base", str(tmp_path), "--expect", "98d869d"])

    assert "UNREACHABLE" in res.output
    assert "STALE" not in res.output, "a down server must not be mislabelled stale"
    assert "NOT CONFIRMED CURRENT" in res.output
    assert res.exit_code == 1


def test_a_down_server_fails_the_gate_even_without_expect(monkeypatch, tmp_path):
    """The listing form makes the same claim about what it verified."""
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    _down_project(tmp_path, monkeypatch)
    res = CliRunner().invoke(crew_cli.crew, ["provenance", "--base", str(tmp_path)])

    assert res.exit_code == 1


def test_allow_unreachable_is_an_explicit_opt_out(monkeypatch, tmp_path):
    """⛔The escape hatch for hosts where old projects linger is a FLAG, not the
    default. Silently tolerating an unaskable server is the failure being
    fixed; asking for that tolerance out loud is fine."""
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    _down_project(tmp_path, monkeypatch)
    res = CliRunner().invoke(crew_cli.crew,
                             ["provenance", "--base", str(tmp_path),
                              "--expect", "98d869d", "--allow-unreachable"])

    assert "UNREACHABLE" in res.output, "still listed — the flag mutes the gate, not the report"
    assert res.exit_code == 0


def test_allow_unreachable_does_not_excuse_a_stale_server(monkeypatch, tmp_path):
    """⛔The opt-out is scoped to "could not ask", never to "asked and it is old"."""
    import urllib.error

    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "state.json").write_text(json.dumps({"port": 8101}))

    def not_found(*a, **k):
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", not_found)
    res = CliRunner().invoke(crew_cli.crew,
                             ["provenance", "--base", str(tmp_path), "--allow-unreachable"])

    assert "STALE" in res.output
    assert res.exit_code == 1


def test_a_confirmed_current_server_passes_the_gate(monkeypatch, tmp_path):
    """The gate has to be passable, or it teaches people to ignore it."""
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "state.json").write_text(json.dumps({"port": 8101}))

    body = {"commit": "aaa", "commit_short": "aaa", "ref": "main", "dirty": False,
            "uptime_s": 10, "checkout_moved_since_start": False,
            "source_changed_since_start": False,
            "expected": {"status": "current", "reason": "ok"}}

    class _R:
        def read(self): return json.dumps(body).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _R())
    res = CliRunner().invoke(crew_cli.crew,
                             ["provenance", "--base", str(tmp_path), "--expect", "aaa"])

    assert res.exit_code == 0
    assert "NOT CONFIRMED CURRENT" not in res.output


def test_drift_alone_fails_the_gate(monkeypatch, tmp_path):
    """A server on the right SHA whose loaded files changed under it is not
    confirmed current either."""
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "state.json").write_text(json.dumps({"port": 8101}))

    body = {"commit": "aaa", "commit_short": "aaa", "ref": "main", "dirty": False,
            "uptime_s": 10, "checkout_moved_since_start": True,
            "source_changed_since_start": True}

    class _R:
        def read(self): return json.dumps(body).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _R())
    res = CliRunner().invoke(crew_cli.crew, ["provenance", "--base", str(tmp_path)])

    assert res.exit_code == 1
    assert "SOURCE-CHANGED" in res.output


def test_the_gate_passes_only_when_every_server_is_current(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "state.json").write_text(json.dumps({"port": 8101}))

    bodies = iter([
        {"commit": "aaa", "commit_short": "aaa", "ref": "main", "dirty": False,
         "uptime_s": 10, "checkout_moved_since_start": False,
         "source_changed_since_start": False,
         "expected": {"status": "current", "reason": "ok"}},
        {"commit": "bbb", "commit_short": "bbb", "ref": "main", "dirty": False,
         "uptime_s": 10, "checkout_moved_since_start": False,
         "source_changed_since_start": False,
         "expected": {"status": "stale", "reason": "loaded build predates 98d869d"}},
    ])

    class _R:
        def __init__(self, body): self._b = json.dumps(body).encode()
        def read(self): return self._b
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _R(next(bodies)))
    res = CliRunner().invoke(crew_cli.crew,
                             ["provenance", "--base", str(tmp_path), "--expect", "98d869d"])

    assert "STALE" in res.output
    assert "predates 98d869d" in res.output
    assert res.exit_code == 1


def test_identity_falls_back_to_the_state_directory(tmp_path):
    """⛔The module-level `app` every live server is launched from never passes
    `project`, so an identity that depends on it would report "" for all four
    dispatchers — and a provenance gate that cannot name the server it is
    grading is not a gate."""
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    proj = tmp_path / "alpha_engine"
    proj.mkdir()
    db = str(proj / "tasks.db")
    with TestClient(create_app(db_path=db, pane_map={}, port=8101,
                               watchdog_disabled=True, anomaly_disabled=True)) as c:
        health = c.get("/health").json()
        snap = c.get("/provenance").json()

    assert health["project"] == "alpha_engine"          # not passed, derived
    assert health["identity"]["db_path"] == db
    assert snap["identity"]["project"] == "alpha_engine"
    rec = [json.loads(l) for l in open(proj / "context_events.jsonl")]
    assert [e for e in rec if e["event_type"] == "build_provenance"][0]["project"] == "alpha_engine"


# ── 7. a dirty build must not be confirmed on ancestry alone (#256) ───
#
# #248 captured `dirty` at process start and then never used it when grading.
# So this state passed:
#
#     loaded commit == expected (or a descendant)
#     dirty == true at process start
#     checkout_moved_since_start == false
#     source_changed_since_start == false
#
# The process can be executing bytes that never existed in any commit while
# reporting a SHA that says otherwise — a build that cannot honestly anchor a
# production A/B cohort, which is the entire purpose of this gate.


def _dirty_repo(tmp_path, where):
    """A checkout that is dirty in a specific place."""
    repo, pkg = _repo(tmp_path)
    (repo / "README.md").write_text("hi\n")
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "readme", cwd=repo)
    if where == "outside":
        (repo / "README.md").write_text("edited outside the package\n")
    elif where == "untracked":
        (repo / "scratch.txt").write_text("notes\n")
    elif where == "inside":
        (pkg / "__init__.py").write_text("VERSION = 999  # local hack\n")
    return repo, pkg


def test_a_build_dirty_in_its_own_source_is_not_confirmed(tmp_path):
    """★The reported state: matching SHA, no drift after start, still not ours."""
    repo, pkg = _dirty_repo(tmp_path, "inside")
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))

    assert snap["dirty"] is True
    assert snap["checkout_moved_since_start"] is False
    assert snap["source_changed_since_start"] is False

    result = prov.compare(snap["commit"], snap=snap)

    assert result["status"] == prov.UNKNOWN
    assert "does not match the commit's tree" in result["reason"]


@pytest.mark.parametrize("where", ["outside", "untracked"])
def test_dirt_that_cannot_reach_the_loaded_code_still_confirms(tmp_path, where):
    """⛔Not a blanket failure on `dirty`. A checkout is dirty for an edited
    README or a stray scratch file, and refusing to confirm those would leave
    the gate permanently red for reasons that cannot affect the running bytes —
    which teaches operators to ignore it."""
    repo, pkg = _dirty_repo(tmp_path, where)
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))

    assert snap["dirty"] is True
    result = prov.compare(snap["commit"], snap=snap)

    assert result["status"] == prov.CURRENT
    assert "loaded files match its tree" in result["reason"]


def test_a_clean_build_is_unaffected(tmp_path):
    repo, pkg = _dirty_repo(tmp_path, "clean")
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))

    assert snap["dirty"] is False
    assert prov.compare(snap["commit"], snap=snap)["status"] == prov.CURRENT


def test_an_unprovable_tree_comparison_is_unknown_not_current(tmp_path, monkeypatch):
    """⛔When the proof cannot be computed we say so. Falling back to ancestry
    would restore exactly the false assurance being removed."""
    repo, pkg = _dirty_repo(tmp_path, "inside")
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))
    monkeypatch.setattr(prov, "fingerprint_commit_tree", lambda *a, **k: ("", 0))

    result = prov.compare(snap["commit"], snap=snap)

    assert result["status"] == prov.UNKNOWN
    assert "could not be compared" in result["reason"]


def test_the_tree_fingerprint_matches_the_disk_for_a_clean_checkout(tmp_path):
    """The two fingerprints must be computed the same way, or the proof is
    meaningless — it would report every dirty build as unprovable.

    ⛔Several files across nested directories on purpose. `os.walk` and
      `git ls-tree` do not enumerate in the same order, so a fold that depends
      on insertion order agrees only by luck — and with a single file it
      agrees always, which is how a first version of this test passed while
      the fold was order-dependent.
    """
    repo, pkg = _repo(tmp_path)
    (pkg / "zeta.py").write_text("Z = 26\n")
    (pkg / "alpha.py").write_text("A = 1\n")
    (pkg / "sub").mkdir()
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "sub" / "mid.py").write_text("M = 13\n")
    (pkg / "sub" / "deep").mkdir()
    (pkg / "sub" / "deep" / "leaf.py").write_text("L = 12\n")
    (pkg / "notes.md").write_text("not python\n")
    _run("git", "add", "-A", cwd=repo)
    _run("git", "commit", "-qm", "more files", cwd=repo)

    disk, n = prov.fingerprint_source(str(pkg))
    tree, m = prov.fingerprint_commit_tree(str(repo), _head(repo), "src/agent_crew")

    assert n == 6, "the .py files should be counted, and only those"
    assert (tree, m) == (disk, n), "disk and tree fingerprints disagree"


def test_dirty_stays_visible_in_the_raw_provenance(tmp_path):
    """#256 asks that the fact keeps being exposed, not hidden by the grading."""
    repo, pkg = _dirty_repo(tmp_path, "inside")

    snap = prov.snapshot(build_info=prov.capture(str(pkg)))

    assert snap["dirty"] is True
    assert prov.summary_line(snap).count("+dirty") == 1


# ── 8. and the CLI gate must fail on it, end to end ───────────────────


def _graded_body(tmp_db, snap, expect):
    """Run the real `/provenance?expect=` endpoint over `snap`."""
    from fastapi.testclient import TestClient

    from agent_crew.server import create_app

    with TestClient(create_app(db_path=tmp_db, pane_map={}, port=8105,
                               project="agent_crew", watchdog_disabled=True,
                               anomaly_disabled=True)) as c:
        import agent_crew.server as sv

        original = sv._prov.snapshot
        sv._prov.snapshot = lambda **kw: dict(snap, project="agent_crew", port=8105)
        try:
            return c.get("/provenance", params={"expect": expect}).json()
        finally:
            sv._prov.snapshot = original


def _cli_exit(monkeypatch, tmp_path, body):
    import json as _json

    from click.testing import CliRunner

    from agent_crew import cli as crew_cli

    (tmp_path / "agent_crew").mkdir(exist_ok=True)
    (tmp_path / "agent_crew" / "state.json").write_text(_json.dumps({"port": 8105}))

    class _R:
        def read(self): return _json.dumps(body).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _R())
    return CliRunner().invoke(crew_cli.crew,
                              ["provenance", "--base", str(tmp_path),
                               "--expect", body.get("commit", "")])


def test_cli_gate_fails_for_a_dirty_build_with_a_matching_sha(tmp_db, tmp_path, monkeypatch):
    """★★End to end: snapshot → real /provenance grading → CLI exit code."""
    repo, pkg = _dirty_repo(tmp_path, "inside")
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))
    body = _graded_body(tmp_db, snap, snap["commit"])

    assert body["expected"]["status"] == prov.UNKNOWN

    res = _cli_exit(monkeypatch, tmp_path, body)

    assert res.exit_code == 1, "a dirty build passed the provenance gate"
    assert "NOT CONFIRMED CURRENT" in res.output


def test_cli_gate_passes_for_the_clean_counterpart(tmp_db, tmp_path, monkeypatch):
    """The identical process, clean, must still grade CURRENT and exit 0."""
    repo, pkg = _dirty_repo(tmp_path, "clean")
    snap = prov.snapshot(build_info=prov.capture(str(pkg)))
    body = _graded_body(tmp_db, snap, snap["commit"])

    assert body["expected"]["status"] == prov.CURRENT

    res = _cli_exit(monkeypatch, tmp_path, body)

    assert res.exit_code == 0, res.output


@pytest.mark.parametrize("moved", [False, True])
def test_missing_startup_commit_requires_the_loaded_tree(tmp_path, monkeypatch, moved):
    repo, pkg = _repo(tmp_path)
    monkeypatch.setattr(prov, "source_root", lambda: str(pkg))
    with monkeypatch.context() as startup:
        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired("git", 5)
        startup.setattr(subprocess, "run", timeout)
        frozen = prov.build()
        assert frozen["commit"] is None
        assert frozen["commit_unknown"]
    if moved:
        (pkg / "__init__.py").write_text("VERSION = 2\n")
        _run("git", "commit", "-qam", "different tree", cwd=repo)
    recovered = prov.build()
    assert recovered["captured_at"] == frozen["captured_at"]
    assert recovered["code_fingerprint"] == frozen["code_fingerprint"]
    if moved:
        assert recovered["commit"] is None
        assert "mismatch" in recovered["commit_unknown"]
        assert prov.build()["commit"] is None
        assert prov.compare("HEAD")["status"] == prov.UNKNOWN
    else:
        assert recovered["commit"] == _head(repo)
        assert recovered["commit"].startswith(recovered["commit_short"])
        assert "commit_unknown" not in recovered
        assert prov.build() == recovered


def test_rejected_commit_scanned_once_and_matching_head_can_recover(tmp_path, monkeypatch):
    repo, pkg = _repo(tmp_path)
    original = _head(repo)
    monkeypatch.setattr(prov, "source_root", lambda: str(pkg))
    with monkeypatch.context() as startup:
        startup.setattr(prov, "_git", lambda *args: "")
        assert prov.build()["commit"] is None

    (pkg / "__init__.py").write_text("VERSION = 2\n")
    _run("git", "commit", "-qam", "different tree", cwd=repo)
    changed = _head(repo)
    scans = []
    fingerprint = prov.fingerprint_commit_tree

    def track_scan(repo_root, commit, rel_root):
        scans.append(commit)
        return fingerprint(repo_root, commit, rel_root)

    monkeypatch.setattr(prov, "fingerprint_commit_tree", track_scan)
    for _ in range(3):
        build = prov.build()
        assert build["commit"] is None
        assert build["commit_unknown"] == "loaded package fingerprint mismatch"
    assert scans == [changed]

    _run("git", "checkout", "-q", "--detach", original, cwd=repo)
    assert prov.build()["commit"] == original
    assert scans == [changed, original]
