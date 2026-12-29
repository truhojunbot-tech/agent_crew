"""#1347: an interrupted base must not become evidence for later script tests."""

import json
import signal
from unittest.mock import Mock

import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_1100_suite_receipt import run_case  # noqa: F401

NODE = "tests/test_a.py::test_a"


@pytest.fixture(autouse=True)
def unchanged_test(monkeypatch):
    monkeypatch.setattr(st, "pr_test_paths", lambda *args: ({"tests/test_a.py"}, set()))


def _failure(*args, **kwargs):
    return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={NODE: "failed"})


def _partial_reports():
    # An interrupted pytest or its parent shell can leave valid-looking XML.
    return [
        pytest.param(st.RunOutcome(code, counts={"passed": 1}, node_outcomes={NODE: "passed"}),
                     id=f"partial-exit-{code}")
        for code in (-signal.SIGTERM, 2, 3, 4, 137, 143)
    ]


def _assert_base_refreshed_then_reused(run_case):
    runner = Mock(side_effect=_failure)
    refreshed = run_case(runner)
    assert runner.call_count == 2  # head and fresh base
    assert refreshed["base"]["cached"] is False
    assert refreshed["pre_existing"] == [NODE]

    runner.reset_mock()
    reused = run_case(runner)
    assert runner.call_count == 1  # head only
    assert reused["base"]["cached"] is True
    assert reused["pre_existing"] == [NODE]


@pytest.mark.parametrize("base", [
    *_partial_reports(),
    pytest.param(st.RunOutcome(-signal.SIGTERM), id="sigterm"),
    pytest.param(st.RunOutcome(0), id="missing"),
    pytest.param(st.RunOutcome(0, node_outcomes={}), id="empty"),
    pytest.param(st.RunOutcome(2, node_outcomes_error=st.BASE_COLLECTION_ERROR), id="collection"),
    pytest.param(st.RunOutcome(4, node_outcomes_error=st.BASE_COLLECTION_ERROR), id="usage"),
])
def test_incomplete_base_is_not_written_and_next_test_reruns(run_case, tmp_path, base):
    runs = iter([_failure(), base])
    first = run_case(lambda *args, **kwargs: next(runs))
    assert first["base"]["exit_code"] == base.exit_code
    assert first["outcome"] == st.FAILED
    assert first["flaky"] == []
    if base.exit_code not in (0, 1):
        assert first["no_waiver"] == {NODE: st.BASE_RUN_INCOMPLETE}
    if base.node_outcomes_error == st.BASE_COLLECTION_ERROR:
        assert first["base"]["node_outcomes_error"] == st.BASE_COLLECTION_ERROR
    assert not list((tmp_path / "cache").glob("*.json"))
    _assert_base_refreshed_then_reused(run_case)


@pytest.mark.parametrize("poison", [
    *_partial_reports(),
    pytest.param(st.RunOutcome(-signal.SIGTERM), id="sigterm"),
    pytest.param(st.RunOutcome(False, node_outcomes={NODE: "passed"}), id="boolean-exit"),
    pytest.param(st.RunOutcome(0.0, node_outcomes={NODE: "passed"}), id="float-exit"),
    pytest.param(st.RunOutcome(0), id="missing"),
    pytest.param(st.RunOutcome(0, node_outcomes={}), id="empty"),
    pytest.param(st.RunOutcome(0, timed_out=True, node_outcomes={NODE: "passed"}), id="timeout"),
    pytest.param(st.RunOutcome(1, node_outcomes={NODE: "passed"}), id="inconsistent"),
])
def test_poisoned_current_format_entry_is_replaced(run_case, tmp_path, poison):
    run_case(_failure)
    [path] = (tmp_path / "cache").glob("*.json")
    path.write_text(json.dumps({"cache_format": st.BASE_CACHE_FORMAT, **poison.to_dict()}))

    _assert_base_refreshed_then_reused(run_case)
    assert json.loads(path.read_text())["node_outcomes"] == {NODE: "failed"}


def test_base_cache_separates_selections_with_identical_argv(run_case):  # noqa: F811
    first = "tests/test_a.py::test_first"
    second = "tests/test_a.py::test_second"

    def fail(node):
        return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={node: "failed"})

    runner = Mock(side_effect=[fail(first), fail(first), fail(second), fail(second), fail(first)])
    assert run_case(runner)["pre_existing"] == [first]
    changed = run_case(runner)
    assert changed["pre_existing"] == [second]
    assert not changed["base"]["cached"]
    repeated = run_case(runner)
    assert repeated["pre_existing"] == [first]
    assert repeated["base"]["cached"]
    assert runner.call_count == 5
