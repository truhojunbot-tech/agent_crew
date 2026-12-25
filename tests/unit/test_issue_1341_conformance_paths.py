"""#1341: declare the capability from changed paths, never from the issue number."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_crew.conformance_gate import (
    _conformance_gate_allows_merge,
    _registry_capabilities_by_path,
)

REPO = "truhojunbot-tech/agent_crew"


def rec(cap, location, owner="agent_crew", **fields):
    return {"capability_id": cap, "owning_project": owner, "lifecycle_state": "active",
            "implementation_location": location, **fields}


BASE = [
    rec("agent-crew.task-pipeline-lifecycle",
        "src/agent_crew/{server.py,pipeline.py,queue.py,loop.py,cli.py,github.py}"),
    rec("agent-crew.durable-attribution-lifecycle-stream",
        "src/agent_crew/{context_identity.py,queue.py,server.py}"),
    rec("agent-crew.lineage-human-gate", "src/agent_crew/lineage_human_gate.py"),
    rec("agent-crew.test-suite", "tests/"),
]


def registry(tmp_path, records):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"records": records}))
    return str(path)


def mapping(tmp_path, paths, records=BASE):
    return _registry_capabilities_by_path(
        "agent_crew", set(paths), registry(tmp_path, records), repo=REPO)


def test_registered_paths_declare_the_covering_record(tmp_path):
    m = mapping(tmp_path, ["src/agent_crew/lineage_human_gate.py",
                           "tests/unit/test_issue_1341_x.py"])
    assert m["capability_id"] == "agent-crew.lineage-human-gate"
    assert m["unregistered_paths"] == [] and m["foreign_paths"] == {}
    assert m["path_capabilities"]["tests/unit/test_issue_1341_x.py"] == ["agent-crew.test-suite"]


def test_overlapping_records_pick_the_narrower_one_and_list_all(tmp_path):
    m = mapping(tmp_path, ["src/agent_crew/server.py", "src/agent_crew/queue.py"])
    assert m["capability_id"] == "agent-crew.durable-attribution-lifecycle-stream"
    assert m["capabilities"] == ["agent-crew.durable-attribution-lifecycle-stream",
                                 "agent-crew.task-pipeline-lifecycle"]


def test_split_across_records_declares_the_widest_cover(tmp_path):
    m = mapping(tmp_path, ["src/agent_crew/cli.py", "src/agent_crew/github.py",
                           "src/agent_crew/lineage_human_gate.py"])
    assert m["capability_id"] == "agent-crew.task-pipeline-lifecycle"
    assert set(m["capabilities"]) == {"agent-crew.task-pipeline-lifecycle",
                                      "agent-crew.lineage-human-gate"}


def test_uncovered_path_is_named_and_nothing_is_declared(tmp_path):
    m = mapping(tmp_path, ["src/agent_crew/notify.py", "src/agent_crew/server.py",
                           "tests/unit/test_x.py"])
    assert m["capability_id"] == ""
    assert m["unregistered_paths"] == ["src/agent_crew/notify.py"]


@pytest.mark.parametrize("paths", [
    ["tests/unit/test_x.py"], ["docs/runbook.md"], ["README.md"],
    ["docs/runbook.md", "src/agent_crew/lineage_human_gate.py"],
])
def test_tests_and_docs_are_never_unregistered(tmp_path, paths):
    m = mapping(tmp_path, paths)
    assert m["unregistered_paths"] == []
    assert m["capability_id"] in {"agent-crew.test-suite", "agent-crew.lineage-human-gate"}
    no_suite = mapping(tmp_path, paths, [r for r in BASE if not r["capability_id"].endswith("suite")])
    assert no_suite["unregistered_paths"] == []


def test_foreign_owner_cover_keeps_the_declaration_unfound(tmp_path):
    # A found own declaration narrows the gate's foreign matches to the
    # declared one, which would hide OWNER_CONFLICT.
    records = BASE + [rec("alfred.notify", REPO + ":src/agent_crew/lineage_human_gate.py",
                          owner="alfred")]
    m = mapping(tmp_path, ["src/agent_crew/lineage_human_gate.py"], records)
    assert m["capability_id"] == ""
    assert m["foreign_paths"] == {"src/agent_crew/lineage_human_gate.py": ["alfred.notify"]}


@pytest.mark.parametrize("fields", [
    {"lifecycle_state": state} for state in ("withdrawn", "deprecated", "superseded",
                                             "retired", "archived")
] + [{"superseded_by": "agent-crew.other"}])
def test_retired_records_are_never_selected(tmp_path, fields):
    records = [rec("agent-crew.old-notify", "src/agent_crew/notify.py", **fields)]
    m = mapping(tmp_path, ["src/agent_crew/notify.py"], records)
    assert m["capability_id"] == ""
    assert m["unregistered_paths"] == ["src/agent_crew/notify.py"]
    retired_foreign = [rec("alfred.notify", "src/agent_crew/notify.py", owner="alfred", **fields)]
    assert mapping(tmp_path, ["src/agent_crew/notify.py"], retired_foreign)["foreign_paths"] == {}


def test_unreadable_registry_returns_none(tmp_path):
    assert _registry_capabilities_by_path(
        "agent_crew", {"src/agent_crew/server.py"}, str(tmp_path / "missing.json"),
        repo=REPO) is None


def run_gate(tmp_path, monkeypatch, paths, verdict, records=BASE):
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", registry(tmp_path, records))
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "fake-gate")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    comments = []
    monkeypatch.setattr("agent_crew.github.post_pr_comment",
                        lambda pr, body, **k: comments.append(body) or True)
    queue = Mock()
    queue.get_task_context.return_value = {}

    def run(cmd, **kwargs):
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["gh", "pr", "diff"]:
            diff = "".join(f"diff --git a/{p} b/{p}\n+++ b/{p}\n" for p in sorted(paths))
            return subprocess.CompletedProcess(cmd, 0, diff, "")
        assert cmd[0] == "fake-gate"
        Path(cmd[cmd.index("--receipt") + 1]).write_text(json.dumps({"verdict": verdict}))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("agent_crew.conformance_gate.subprocess.run", run)
    assert _conformance_gate_allows_merge(
        queue, "impl-1341", project="agent_crew", pr_number=1400, title="Fix",
        task_desc="Fix", issue=1341, receipt_dir=str(tmp_path), repo=REPO)
    change = json.loads((tmp_path / "impl-1341-pr1400.change.json").read_text())
    return change, queue, comments


def test_change_evidence_declares_registry_capability(tmp_path, monkeypatch):
    change, _, comments = run_gate(
        tmp_path, monkeypatch,
        ["src/agent_crew/lineage_human_gate.py", "tests/unit/test_x.py"], "ALLOW")
    assert change["capability_id"] == "agent-crew.lineage-human-gate"
    assert change["evidence_source"]["capability_id"] == "registry_path"
    assert "unregistered_paths" not in change and comments == []


def test_change_evidence_names_unregistered_paths(tmp_path, monkeypatch):
    change, queue, comments = run_gate(
        tmp_path, monkeypatch,
        ["src/agent_crew/notify.py", "src/agent_crew/server.py"], "REVIEW")
    assert change["capability_id"] == "agent-crew.issue-1341"
    assert change["evidence_source"]["capability_id"] == "derived"
    assert change["unregistered_paths"] == ["src/agent_crew/notify.py"]
    record = queue.patch_context.call_args[0][1]["conformance_gate"]
    assert record["unregistered_paths"] == ["src/agent_crew/notify.py"]
    assert len(comments) == 1 and "`src/agent_crew/notify.py`" in comments[0]


def test_change_evidence_keeps_foreign_cover_visible(tmp_path, monkeypatch):
    records = BASE + [rec("alfred.gate", REPO + ":src/agent_crew/lineage_human_gate.py",
                          owner="alfred")]
    change, _, _ = run_gate(tmp_path, monkeypatch,
                            ["src/agent_crew/lineage_human_gate.py"], "REVIEW", records)
    assert change["capability_id"] == "agent-crew.issue-1341"
    assert change["foreign_paths"] == {"src/agent_crew/lineage_human_gate.py": ["alfred.gate"]}
