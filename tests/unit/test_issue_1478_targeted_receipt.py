"""Publication reconstructs the operator's selection from the current squash."""
import pytest

from agent_crew import script_tester as st
from tests.unit.test_issue_772_script_test_stage import PYTEST, _task, project  # noqa: F401
from tests.unit.test_issue_1147_targeted_scope import operator  # noqa: F401
from tests.unit.test_issue_1453_change_selection import mock_pr


@pytest.fixture
def inputs(project, operator, tmp_path, monkeypatch, request):  # noqa: F811
    monkeypatch.setenv(st.WORKERS_ENV, "2")
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_REUSE", raising=False)
    changes = {"src/thing.py": "VALUE = 2\n", **getattr(request, "param", {})}
    repo, head = project({
        "src/thing.py": "VALUE = 1\n",
        "tests/test_thing.py": "import thing\ndef test_value(): assert thing.VALUE == 2\n",
        "tests/test_other.py": "def test_other(): pass\n",
    }, changes)
    base, head = st.resolve_refs(repo, base_branch="main", pr_number=7, head_sha=head)
    return {"repo": repo, "base_sha": base, "head_sha": head, "project": "demo",
            "state": {"test_command": PYTEST + " tests"}, "cache_dir": str(tmp_path / "cache")}


def dispatch_pass(inputs):
    task = _task(inputs["head_sha"])
    dispatch = {k: inputs[k] for k in ("repo", "state", "cache_dir", "project")}
    result = st.execute_test_task(task, **dispatch)
    record = result.error_info["script_test"]
    assert record["outcome"] == st.PASSED
    return record


def test_dispatch_and_publication_select_the_same_squash(inputs, monkeypatch):
    mock_pr(monkeypatch)
    record = dispatch_pass(inputs)
    assert record["selected_test_files"] == ["tests/test_thing.py"]
    assert record["counts"] == {"passed": 1}
    expected = st.expected_receipt(**inputs, pr_number=7)
    assert st.validate_receipt(record, expected) == ""
    assert expected["suite_command"] == record["suite_command"]

    # Without current PR metadata, this same receipt must stop validating.
    assert st.validate_receipt(record, st.expected_receipt(**inputs)) == "command_mismatch"

    # Re-seal each mismatch so a corrupt digest cannot mask a missing check.
    for field, value, reason in [
        ("suite_command", record["suite_command"].replace("test_thing", "test_other"), "command_mismatch"),
        ("base_sha", "other", "base_changed"),
        ("head_sha", "other", "head_changed"),
        ("tree_hash", "other", "tree_hash_mismatch"),
        ("env_fingerprint", "other", "env_fingerprint_mismatch"),
    ]:
        receipt = {**record["receipt"], field: value}
        del receipt["digest"]
        receipt["digest"] = st._receipt_digest(receipt)
        assert st.validate_receipt({**record, "receipt": receipt}, expected) == reason


def test_full_run_can_publish_but_cannot_replace_selected_dispatch(inputs, monkeypatch):
    mock_pr(monkeypatch)
    full = st.run_script_test(**inputs, force_full=True, task_id="full")
    assert full["counts"] == {"passed": 2}
    expected = st.expected_receipt(**inputs, pr_number=7)
    assert st.validate_receipt(full, expected) == ""
    assert st.validate_receipt(full, {**expected, "tree_hash": "other"}) == "tree_hash_mismatch"
    selected = st.run_script_test(**inputs, task_id="selected",
                                  receipt_lookup=lambda *_: [("full", full)])
    assert "reused_receipt" not in selected
    assert selected["counts"] == {"passed": 1}
    assert st.validate_receipt(selected, expected) == ""
    reused = st.run_script_test(**inputs, task_id="again",
                                receipt_lookup=lambda *_: [("selected", selected)],
                                runner=lambda *a, **kw: pytest.fail("duplicate launch"))
    assert reused["reused_receipt"]["task_id"] == "selected"


@pytest.mark.parametrize("inputs,case", [
    ({}, "invalid"),
    ({}, "unknown"),
    ({}, "diff_error"),
    ({"src/broken.py": "invalid syntax!"}, "scan_error"),
    ({"src/unmapped.py": "VALUE = 1"}, "unmapped"),
    ({"tests/conftest.py": ""}, "shared"),
], indirect=["inputs"])
def test_publication_requires_plain_full_command(inputs, case, operator, monkeypatch):  # noqa: F811
    mock_pr(monkeypatch, case)
    if case == "invalid":
        operator.write_text('{"full_suite": "false"}')
    if case == "diff_error":
        def fail(*args):
            raise OSError("unreadable diff")
        monkeypatch.setattr(st, "pr_test_paths", fail)
    full = dispatch_pass(inputs)
    assert full["command"] == inputs["state"]["test_command"]
    assert full["counts"] == {"passed": 2}
    expected = st.expected_receipt(**inputs, pr_number=7)
    assert expected["selection_mode"] == "full"
    assert expected["suite_command"] == full["suite_command"]
    assert st.validate_receipt(full, expected) == ""
