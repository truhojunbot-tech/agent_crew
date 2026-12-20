"""#1347: an interrupted base must not become evidence for later script tests."""

import json
import signal

import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_1100_suite_receipt import run_case  # noqa: F401

NODE = "tests/test_a.py::test_a"


@pytest.fixture(autouse=True)
def unchanged_test(monkeypatch):
    monkeypatch.setattr(st, "pr_test_paths", lambda *args: ({"tests/test_a.py"}, set()))


def _failure(*args, **kwargs):
    return st.RunOutcome(1, counts={"failed": 1}, node_outcomes={NODE: "failed"})


@pytest.mark.parametrize("base", [
    st.RunOutcome(-signal.SIGTERM),
    st.RunOutcome(-signal.SIGTERM, node_outcomes={NODE: "passed"}),
    st.RunOutcome(0),
    st.RunOutcome(0, node_outcomes={}),
    st.RunOutcome(2, node_outcomes_error=st.BASE_COLLECTION_ERROR),
    st.RunOutcome(4, node_outcomes_error=st.BASE_COLLECTION_ERROR),
], ids=["sigterm", "partial-report", "missing", "empty", "collection", "usage"])
def test_incomplete_base_is_not_written_and_next_test_reruns(run_case, tmp_path, base):
    runs = iter([_failure(), base])
    first = run_case(lambda *args, **kwargs: next(runs))
    assert first["base"]["exit_code"] == base.exit_code
    assert first["outcome"] == st.FAILED
    assert first["flaky"] == []
    if base.exit_code < 0:
        assert first["no_waiver"] == {NODE: st.BASE_RUN_INCOMPLETE}
    assert not list((tmp_path / "cache").glob("*.json"))

    second = run_case(_failure)
    assert second["base"]["cached"] is False
    assert second["pre_existing"] == [NODE]
    assert run_case(_failure)["base"]["cached"] is True


@pytest.mark.parametrize("poison", [
    st.RunOutcome(-signal.SIGTERM),
    st.RunOutcome(-signal.SIGTERM, node_outcomes={NODE: "passed"}),
    st.RunOutcome(0),
    st.RunOutcome(0, node_outcomes={}),
    st.RunOutcome(0, timed_out=True, node_outcomes={NODE: "passed"}),
    st.RunOutcome(1, node_outcomes={NODE: "passed"}),  # inconsistent report
], ids=["sigterm", "partial-report", "missing", "empty", "timeout", "inconsistent"])
def test_poisoned_current_format_entry_is_replaced(run_case, tmp_path, poison):
    run_case(_failure)
    [path] = (tmp_path / "cache").glob("*.json")
    path.write_text(json.dumps({"cache_format": st.BASE_CACHE_FORMAT, **poison.to_dict()}))

    refreshed = run_case(_failure)
    assert refreshed["base"]["cached"] is False
    assert refreshed["pre_existing"] == [NODE]
    assert json.loads(path.read_text())["node_outcomes"] == {NODE: "failed"}
    assert run_case(_failure)["base"]["cached"] is True
