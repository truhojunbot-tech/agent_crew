"""#1329 part A: a test_command that selection cannot read is never silent."""

import builtins
import json
import os
import shlex

import pytest
from fastapi.testclient import TestClient

from agent_crew import script_test_selection as sts
from agent_crew import script_tester, server
from agent_crew.server import create_app

BAD = "python3 -m pytest -q --reruns=2 tests"


@pytest.fixture
def crew(tmp_path, monkeypatch):
    """A project dir with an operator scope, and servers that record notices."""
    monkeypatch.delenv("AGENT_CREW_TEST_SCOPE", raising=False)
    monkeypatch.setenv("AGENT_CREW_BASE", str(tmp_path))
    monkeypatch.setenv("AGENT_CREW_CEA_MODE", "off")
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "0")

    class Crew:
        root = tmp_path / "demo"
        state = root / "state.json"
        scope = root / "test_scope.json"

        def command(self, value):
            self.state.write_text(json.dumps({"test_command": value}))

        def start(self, notify=None):
            """A new server process on the same DB; returns its tick."""
            app = create_app(str(self.root / "tasks.db"), pane_map={}, worktree_map={},
                             state_path=str(self.state), watchdog_disabled=True,
                             anomaly_disabled=True,
                             coordinator_notify_fn=notify or self._post)
            client = TestClient(app)
            client.__enter__()
            self.clients.append(client)
            return app.state.watchdog_tick

        def _post(self, message):
            self.posted.append(message)
            return True

    made = Crew()
    made.posted, made.clients = [], []
    made.root.mkdir()
    made.scope.write_text('{"full_suite": false}')
    yield made
    for client in made.clients:
        client.__exit__(None, None, None)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    (root / "tests").mkdir(parents=True)
    (root / "thing.py").write_text("VALUE = 1\n")
    (root / "tests/test_thing.py").write_text("import thing\n")
    (root / "tests/test_other.py").write_text("")
    return str(root)


def _plan(checkout, command, changed=frozenset({"thing.py"})):
    return sts.selection_plan(checkout, command, changed, project="demo")


def test_case1_unknown_option_runs_full_and_posts_one_notice(crew, checkout):
    for _row in range(3):
        plan = _plan(checkout, BAD)
        assert plan["effective_test_scope"] == "full_suite"
        assert plan["command"] == BAD
        assert plan["scope_fallback"] == "unsupported_command:--reruns"
    crew.command(BAD)
    tick = crew.start()
    for now in range(3):
        tick(float(now))
    assert len(crew.posted) == 1
    message = crew.posted[0]
    assert "kind=test_command_unreadable " in message
    assert "'--reruns'" in message and "project=demo" in message
    assert " fix: " in message and "wake=coordinator" in message
    assert server.COORDINATOR_NOTICE_CLASS["test_command_unreadable"] == "actionable"


@pytest.mark.parametrize("words,named", [
    ("-k smoke", "-k"), ("-m fast", "-m"), ("--ignore tests/slow", "--ignore"),
    ("--ignore=tests/slow", "--ignore"), ("--dist -k smoke", "--dist"),
])
def test_case2_collection_options_are_refused(crew, checkout, words, named):
    command = f"pytest {words} tests"
    assert sts.pytest_parts(command) is None
    plan = _plan(checkout, command)
    assert plan["effective_test_scope"] == "full_suite" and plan["command"] == command
    assert plan["scope_fallback"] == f"unsupported_command:{named}"
    crew.command(command)
    tick = crew.start()
    tick(1.0)
    tick(2.0)
    assert len(crew.posted) == 1 and f"'{named}'" in crew.posted[0]


@pytest.mark.parametrize("dist", ["--dist=loadfile", "--dist loadfile"])
def test_case3_dist_selects_and_is_kept(crew, checkout, dist):
    command = f"python3 -m pytest -q -n 4 {dist} tests"
    plan = _plan(checkout, command)
    assert plan["effective_test_scope"] == "targeted" and "scope_fallback" not in plan
    assert plan["command"] == f"python3 -m pytest -q -n 4 {dist} tests/test_thing.py"
    launched, _env, _evidence = script_tester.cap_xdist_workers(
        plan["command"], dict(os.environ), 2, cwd=checkout)
    assert dist in launched
    assert dist in plan["collection_command"] and dist in plan["rerun_prefix"]
    crew.command(command)
    crew.start()(1.0)
    assert crew.posted == []


def _unreadable_diff():
    raise RuntimeError("git diff failed")


@pytest.mark.parametrize("changed", [set(), None, _unreadable_diff, lambda: set()])
def test_case4_no_diff_is_not_a_command_problem(crew, checkout, changed):
    command = "pytest -q tests"
    plan = _plan(checkout, command, changed)
    assert plan["effective_test_scope"] == "full_suite" and plan["command"] == command
    assert plan["scope_fallback"] == "no_diff"
    crew.command(command)
    crew.start()(1.0)
    assert crew.posted == []


def test_case5_restart_does_not_repeat_the_notice(crew):
    crew.command(BAD)
    crew.start()(1.0)
    assert len(crew.posted) == 1
    crew.start()(2.0)
    assert len(crew.posted) == 1


def test_case6_another_bad_command_is_one_new_notice(crew):
    crew.command(BAD)
    tick = crew.start()
    tick(1.0)
    crew.command("pytest --lf tests")
    tick(2.0)
    tick(3.0)
    assert len(crew.posted) == 2
    assert "'--reruns'" in crew.posted[0] and "'--lf'" in crew.posted[1]


@pytest.mark.parametrize("setup", [
    lambda c: c.state.write_text("{not json"),
    lambda c: c.state.write_text("[]"),
    lambda c: (c.state.unlink(), c.state.mkdir()),
    lambda c: c.state.unlink(),
    lambda c: c.state.write_text("{}"),
    lambda c: c.command(None),
    lambda c: c.command("  "),
    lambda c: c.scope.unlink(),
    lambda c: c.scope.write_text('{"full_suite": true}'),
    lambda c: c.scope.write_text("{not json"),
], ids=["state_malformed", "state_not_object", "state_unreadable", "state_missing",
        "no_command", "null_command", "blank_command", "no_operator_scope",
        "full_suite", "scope_malformed"])
def test_case7_nothing_to_say_is_silent(crew, setup, caplog):
    crew.command(BAD)
    tick = crew.start()
    setup(crew)
    tick(1.0)
    tick(2.0)
    assert crew.posted == []
    assert "test_command check failed" not in caplog.text


def test_unchanged_files_are_not_parsed_again(crew, monkeypatch):
    """#1431: later ticks of this check only stat the two files.

    The post-review step of the same tick reads test_scope.json for its own switch,
    so the check is observed at its parser and at state.json, which only it opens.
    """
    crew.command(BAD)
    tick = crew.start()
    tick(1.0)
    opened, real_open = [], builtins.open
    parsed, real_parse = [], server._unreadable_test_command

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    def parse(*args, **kwargs):
        parsed.append(args)
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(server, "_unreadable_test_command", parse)
    tick(2.0)
    assert not parsed and str(crew.state) not in opened
    crew.scope.write_text('{"full_suite": false }')
    tick(3.0)
    assert len(parsed) == 1
    assert {str(crew.state), str(crew.scope)} <= set(opened)


def test_failed_claim_is_tried_again(crew, monkeypatch):
    """A locked tasks DB must not swallow the only notice."""
    crew.command(BAD)
    tick = crew.start()
    with monkeypatch.context() as patch:
        def locked(*_args, **_kwargs):
            raise server.sqlite3.OperationalError("database is locked")
        patch.setattr(server.TaskQueue, "claim_coordinator_notice", locked)
        tick(1.0)
    assert crew.posted == []
    tick(2.0)
    assert len(crew.posted) == 1


def test_failed_delivery_is_retried_with_the_same_text(crew):
    crew.command(BAD)
    sent = []
    tick = crew.start(lambda message: sent.append(message) or len(sent) > 1)
    for now in range(3):
        tick(float(now))
    assert len(sent) == 2 and sent[0] == sent[1]


@pytest.mark.parametrize("command,named", [
    ("API_KEY=s3cret pytest tests", "API_KEY"), ("make test", "make"),
    ("pytest tests && true", "&&"), ("pytest 'tests", "unbalanced_quote"),
    ("python3 run.py", "python3"), ("pytest tests/test_a.py::test_b", "tests/test_a.py::test_b"),
])
def test_refused_word_is_named_without_its_value(command, named):
    assert sts.read_pytest_command(command) == (None, named)


def test_supported_command_has_no_refused_word():
    command = "pytest -q --dist=loadfile tests"
    assert sts.read_pytest_command(command) == ((shlex.split(command)[:3], ["tests"]), "")
