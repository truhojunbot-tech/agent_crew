"""#1201: attribute repo-qualified registry locations to changed PR paths."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_crew.conformance_gate import (
    _conformance_gate_allows_merge,
    _registry_capability_for_paths,
)

REPO = "truhojunbot-tech/athena"
PATHS = {"tools/okx/okx_order.py", "tools/okx/test_okx_order.py"}


def record(**fields):
    return {"capability_id": "athena.tools-okx", "owning_project": "athena",
            "lifecycle_state": "active", **fields}


def registry(tmp_path, records):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"records": records}))
    return str(path)


@pytest.mark.parametrize("fields", [
    {"implementation_location": REPO + ":tools/okx/"},
    {"implementation_location": "tools/okx/"},
    {"implementation_location": REPO + ":tools/okx/okx_order.py"},
    {"identifiers": ["tools/okx/okx_order.py"]},
    {"public_interface": "tools/okx/okx_order.py, tools/okx/okx_run.sh"},
    {"public_interface": ["tools/okx/okx_order.py"]},
    {"evidence": [{"path": REPO + ":tools/okx/"}]},
])
def test_registry_location_forms(tmp_path, fields):
    path = registry(tmp_path, [record(**fields)])
    assert _registry_capability_for_paths("athena", PATHS, path, repo=REPO) == "athena.tools-okx"


@pytest.mark.parametrize("location,changed", [
    (REPO + ":tools/okx/", "tools/okx2/order.py"),
    ("other/athena:tools/okx/", "tools/okx/order.py"),
    ("truhojunbot-tech/other:tools/okx/", "tools/okx/order.py"),
    (REPO + ":tools/okx/", "nested/tools/okx/order.py"),
    (REPO + ":tools/okx/order.py", "nested/tools/okx/order.py"),
    ("other/athena:tools/okx/order.py", "tools/okx/order.py"),
])
def test_location_does_not_match_outside_repo_directory(tmp_path, location, changed):
    path = registry(tmp_path, [record(implementation_location=location)])
    assert _registry_capability_for_paths("athena", {changed}, path, repo=REPO) == ""


@pytest.mark.parametrize("fields", [
    {"lifecycle_state": state} for state in ("withdrawn", "deprecated", "superseded")
] + [{"owning_project": "other"}])
def test_ineligible_records_are_skipped(tmp_path, fields):
    path = registry(tmp_path, [record(implementation_location=REPO + ":tools/okx/", **fields)])
    assert _registry_capability_for_paths("athena", PATHS, path, repo=REPO) == ""


def test_qualified_location_requires_known_repo(tmp_path):
    path = registry(tmp_path, [record(implementation_location=REPO + ":tools/okx/")])
    assert _registry_capability_for_paths("athena", PATHS, path) == ""


def test_score_counts_changed_files_once_and_preserves_ties(tmp_path):
    path = registry(tmp_path, [
        record(implementation_location=REPO + ":tools/okx/",
               identifiers=["tools/okx/okx_order.py"],
               public_interface="tools/okx/okx_order.py"),
        record(capability_id="athena.other", identifiers=["tools/okx/okx_order.py"]),
    ])
    assert _registry_capability_for_paths("athena", PATHS, path, repo=REPO) == "athena.tools-okx"
    assert _registry_capability_for_paths(
        "athena", {"tools/okx/okx_order.py"}, path, repo=REPO) == ""


@pytest.mark.parametrize("context,body,tie,expected,source", [
    ({}, "", False, "athena.tools-okx", "registry_path"),
    ({}, "", True, "athena.issue-841", "derived"),
    ({}, "capability: athena.declared", False, "athena.declared", "issue"),
    ({"capability_id": "athena.context"}, "capability: athena.declared", False,
     "athena.context", "context"),
])
def test_change_builder_precedence_and_issue_reference(
        tmp_path, monkeypatch, context, body, tie, expected, source):
    records = [record(implementation_location=REPO + ":tools/okx/")]
    if tie:
        records.append(record(capability_id="athena.other", identifiers=sorted(PATHS)))
    if context:  # #1535: only a registered context id keeps its precedence
        records.append(record(capability_id=context["capability_id"]))
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", registry(tmp_path, records))
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "fake-gate")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    queue = Mock()
    queue.get_task_context.return_value = context

    def run(cmd, **kwargs):
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, body, "")
        if cmd[:3] == ["gh", "pr", "diff"]:
            diff = "".join(f"diff --git a/{p} b/{p}\n+++ b/{p}\n" for p in sorted(PATHS))
            return subprocess.CompletedProcess(cmd, 0, diff, "")
        assert cmd[0] == "fake-gate"
        Path(cmd[cmd.index("--receipt") + 1]).write_text('{"verdict": "ALLOW"}')
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("agent_crew.conformance_gate.subprocess.run", run)
    assert _conformance_gate_allows_merge(
        queue, "impl-1201", project="athena", pr_number=1173, title="Order fix",
        task_desc="Order fix", issue=841, receipt_dir=str(tmp_path), repo=REPO)
    change = json.loads((tmp_path / "impl-1201-pr1173.change.json").read_text())
    assert change["capability_id"] == expected
    assert change["evidence_source"]["capability_id"] == source
    assert change["owner_evidence"] == {"project": "athena", "ref": "issue#841"}
