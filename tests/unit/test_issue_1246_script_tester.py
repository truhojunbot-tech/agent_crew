"""Isolated xdist rechecks and diagnostic-only JUnit excerpts (#1246, #1157)."""
import shlex
from pathlib import Path

import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_1100_suite_receipt import run_case  # noqa: F401

NODE = "tests/test_fts.py::test_parity[procedural-!!!]"
COMMAND = "python3 -m pytest -q --timeout=180 -p no:cacheprovider -n 8 tests"


@pytest.mark.parametrize("option", ["-n 8", "-n8", "-n 0", "-n auto", "-n logical"])
def test_worker_option_without_suite_target(option):
    command = st._isolated_rerun_command(f"pytest {option} -q", NODE)
    assert command is not None
    assert shlex.split(command) == ["pytest", "-n", "0", "-q", NODE]


@pytest.mark.parametrize("option", ["-n", "-n -1", "-n 1.5", "-n many", "-nauto", "-n8x", "-n 8 -k x"])
def test_unknown_worker_or_selector_refuses_recheck(option):
    assert st._isolated_rerun_command(f"pytest {option} tests", NODE) is None


def test_real_capped_recheck_runs_only_the_quoted_node_in_process(tmp_path):
    pytest.importorskip("xdist")
    pytest.importorskip("pytest_timeout")
    path = tmp_path / "tests/test_fts.py"
    path.parent.mkdir()
    path.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('case', ['other', 'procedural-!!!'])\n"
        "def test_parity(case, request):\n"
        "    assert case == 'procedural-!!!'\n"
        "    assert not hasattr(request.config, 'workerinput')\n")
    command = st._isolated_rerun_command(COMMAND, NODE)
    assert command == f"python3 -m pytest -q --timeout=180 -p no:cacheprovider -n 0 '{NODE}'"
    cwd = str(tmp_path)
    capped, env, _ = st.cap_xdist_workers(command, st.test_environment(cwd, {}), 4, cwd=cwd)
    assert capped == command + " --maxprocesses=4"
    run = st.run_recording_nodes(st.run_command, capped, cwd, 30, env)
    assert st.rerun_passed(run, NODE), run.output_tail
    assert run.collected == 1 and run.counts == {"passed": 1}
    assert "failure_text" not in run.to_dict()


def _report(env):
    return Path(next(arg.split("=", 1)[1] for arg in shlex.split(env["PYTEST_ADDOPTS"])
                     if arg.startswith("--junitxml=")))


def _case(node, text, tag="failure"):
    return (f'<testcase><properties><property name="agent_crew_nodeid" value="{node}"/>'
            f'</properties><{tag} message="assert x == y">{text}</{tag}></testcase>')


@pytest.fixture(autouse=True)
def unchanged_test_files(monkeypatch):
    monkeypatch.setattr(st, "pr_test_paths", lambda *args: ({"tests/test_fts.py", "tests/test_x.py"}, set()))


def test_head_and_each_recheck_keep_separate_redacted_excerpts(run_case):
    secret = "ghp_" + "a" * 36
    attempts = iter(["head", "base", "first", "second"])

    def runner(*args, env, **kwargs):
        attempt = next(attempts)
        if attempt == "base":
            return st.RunOutcome(0, counts={"passed": 1}, node_outcomes={NODE: "passed"})
        case = _case(NODE, secret + " " + "x" * 3000 + attempt)
        _report(env).write_text(f"<testsuite>{case}</testsuite>")
        return st.RunOutcome(1, counts={"failed": 1})

    record = run_case(runner)
    assert record["new_failures"] == [NODE]
    first, second = record["reruns"][NODE]
    for run, label in [(record["head"], "head"), (first, "first"), (second, "second")]:
        assert run["failing_ids"] == [NODE]
        text = run["failure_text"][NODE]
        assert len(text) <= 2000 and "truncated" in text
        assert "assert x == y" in text and text.endswith(label)
        assert secret not in text and "[REDACTED]" in text


def test_failure_text_caps_nodes_without_dropping_failures(run_case):
    nodes = [f"tests/test_x.py::test_x[{i}]" for i in range(40)]

    def runner(*args, env, **kwargs):
        cases = "".join(_case(node, "setup failed " + "é" * 2000, "error") for node in nodes)
        _report(env).write_text(f"<testsuite>{cases}</testsuite>")
        return st.RunOutcome(1, counts={"errors": len(nodes)})

    record = run_case(runner)
    assert record["pre_existing"] == nodes
    assert record["head"]["failing_ids"] == nodes
    texts = record["head"]["failure_text"]
    assert list(texts) == nodes[:20]
    assert "setup failed" in texts[nodes[0]]
    assert sum(len(text.encode()) for text in texts.values()) <= 32 * 1024
    assert record["head"]["failure_text_truncated"] == 20
    assert "failure_text" not in record["base"]


def test_damaged_junit_does_not_authorize_a_waiver(run_case):
    def runner(*args, env, **kwargs):
        _report(env).write_text("<testsuite>")
        return st.RunOutcome(1, counts={"failed": 1}, failing_ids=[NODE])

    record = run_case(runner)
    assert record["head"]["failure_text_error"] == "junit_invalid"
    assert record["head"]["node_outcomes_error"] == st.BASE_OUTCOMES_MISSING
    assert record["head"]["failing_ids"] == [NODE]
    assert record["outcome"] == st.FAILED and record["reason"] == "head_failure_identity_unproven"
    assert not record["reruns"]


@pytest.mark.parametrize("xml, error", [(None, "junit_missing"), ("<testsuite>", "junit_invalid")])
def test_unreadable_junit_keeps_independent_verdict_and_receipt(run_case, xml, error):
    def runner(*args, env, **kwargs):
        if xml is not None:
            _report(env).write_text(xml)
        return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={NODE: "failed"})

    damaged = run_case(runner)
    xml = f"<testsuite>{_case(NODE, 'details')}</testsuite>"
    intact = run_case(runner)
    assert damaged["head"]["failure_text_error"] == error
    assert "failure_text" not in damaged["head"]
    assert intact["head"]["failure_text"][NODE].endswith("details")
    assert damaged["pre_existing"] == intact["pre_existing"] == [NODE]
    assert damaged["outcome"] == intact["outcome"] == st.PASSED
    assert damaged["receipt"] == intact["receipt"]
