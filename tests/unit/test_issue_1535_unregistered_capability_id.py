"""#1535: a context capability_id with no registry record must not win the ADR-004 gate."""

import json
import subprocess
from pathlib import Path

import pytest

from agent_crew.conformance_gate import _conformance_gate_allows_merge
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue

REPO = "truhojunbot-tech/agent_crew"
UNREGISTERED = "agent-crew.memory-ingest"
CONTEXT_PACK = "agent-crew.durable-memory-context-pack"
# The real changed paths of PR 1529.
PR_1529_PATHS = (
    "scripts/drop_hybrid_memory.py",
    "src/agent_crew/memory_hybrid.py",
    "src/agent_crew/memory_runtime.py",
    "tests/unit/test_issue_1528_project_layer_index.py",
)


def _record(capability_id, owner="agent_crew", state="active", location=""):
    return {"capability_id": capability_id, "owning_project": owner,
            "lifecycle_state": state, "implementation_location": location}


# Owners, states and locations copied from registry generation 29.
RECORDS = [
    _record(CONTEXT_PACK, location="src/agent_crew/memory_runtime.py; src/agent_crew/memory.py; "
            "src/agent_crew/context_pack.py; src/agent_crew/memory_hybrid.py; "
            "src/agent_crew/memory_delivery.py"),
    _record("alfred.adr001-memory-layers", owner="alfred",
            location="~/.agent_crew/memory/adr001_memory.db; "
                     "agent_crew:src/agent_crew/memory_runtime.py"),
    _record("agent-crew.procedural-episode-memory", state="withdrawn",
            location="src/agent_crew/procedural_memory.py"),
    _record("agent-crew.old-memory", state="superseded"),
    _record("agent-crew.registered", location="src/agent_crew/unrelated.py"),
    _record("agent-crew.implemented", state="implemented"),
]


def _checker(change, records):
    """The ADR-004 checker's ownership rules, in its order: retired, foreign, unregistered."""
    by_id = {r["capability_id"]: r for r in records}
    declared = by_id.get(change["capability_id"])
    if declared and declared["lifecycle_state"] in {"withdrawn", "superseded", "deprecated"}:
        return "BLOCK", "RETIRED_COMPONENT"
    owned = declared and declared["owning_project"] == change["project"]
    foreign = [r for r in records if r["owning_project"] != change["project"]
               and any(p in r["implementation_location"] for p in change["changed_paths"])]
    if foreign and not (change["change_type"] == "modify" and owned):
        return "BLOCK", "OWNER_CONFLICT"
    if change["change_type"] == "modify" and not declared:
        return "REVIEW", "UNREGISTERED_MODIFY"
    return "ALLOW", "REUSE_WITH_OWNER_EVIDENCE"


@pytest.fixture
def run_gate(tmp_path, monkeypatch):
    registry = tmp_path / "registry.json"
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", str(registry))
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "fake-gate")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr("agent_crew.github.post_pr_comment", lambda *a, **k: True)

    def gate(context, *, records=RECORDS, registry_text=None, paths=PR_1529_PATHS, issue_body=""):
        """Return (allowed, change.json, receipt). ``registry_text=False`` leaves no file."""
        if registry_text is None:
            registry_text = json.dumps({"generation": 29, "records": records})
        if registry_text is not False:
            registry.write_text(registry_text)

        def run(cmd, **kwargs):
            if cmd[:3] == ["gh", "issue", "view"]:
                return subprocess.CompletedProcess(cmd, 0, issue_body, "")
            if cmd[:3] == ["gh", "pr", "diff"]:
                diff = "".join(f"diff --git a/{p} b/{p}\n+++ b/{p}\n" for p in paths)
                return subprocess.CompletedProcess(cmd, 0, diff, "")
            assert cmd[0] == "fake-gate"
            change = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text())
            verdict, reason = _checker(change, records)
            Path(cmd[cmd.index("--receipt") + 1]).write_text(
                json.dumps({"verdict": verdict, "reason": reason}))
            return subprocess.CompletedProcess(cmd, 10 if verdict == "BLOCK" else 0, "", "")

        monkeypatch.setattr("agent_crew.conformance_gate.subprocess.run", run)
        queue = TaskQueue(str(tmp_path / "tasks.db"))
        queue.enqueue(TaskRequest(task_id="impl-1528", task_type="implement",
                                  description="Index project memory", branch="agent/1528",
                                  context=context))
        allowed = _conformance_gate_allows_merge(
            queue, "impl-1528", project="agent_crew", pr_number=1529,
            title="Index project memory", task_desc="Index project memory", issue=1528,
            receipt_dir=str(tmp_path / "receipts"), repo=REPO)
        # The task row's declared id is never rewritten.
        assert queue.get_task_context("impl-1528").get("capability_id") == \
            context.get("capability_id")
        stem = tmp_path / "receipts" / "impl-1528-pr1529"
        return (allowed, json.loads(Path(f"{stem}.change.json").read_text()),
                json.loads(Path(f"{stem}.receipt.json").read_text()))
    return gate


def _assert_ignored(change, capability_id=UNREGISTERED):
    assert change["evidence_source"]["capability_id_ignored"] == capability_id
    assert change["evidence_source"]["capability_id_ignored_reason"] == "not_in_registry"


def _assert_context_kept(change, capability_id):
    assert change["capability_id"] == capability_id
    assert change["evidence_source"]["capability_id"] == "context"
    assert "capability_id_ignored" not in change["evidence_source"]
    assert "capability_id_ignored_reason" not in change["evidence_source"]


# "create" is the one valid value that changes the rule; the gate defaults the rest to modify.
@pytest.mark.parametrize("extra", [{}, {"change_type": "modify"}, {"change_type": "bogus"}])
def test_a_unregistered_id_derives_registered_owner_and_allows(run_gate, extra):
    allowed, change, receipt = run_gate({"capability_id": UNREGISTERED, **extra})
    assert allowed is True
    assert receipt == {"verdict": "ALLOW", "reason": "REUSE_WITH_OWNER_EVIDENCE"}
    assert change["capability_id"] == CONTEXT_PACK
    assert change["evidence_source"]["capability_id"] == "registry_path"
    _assert_ignored(change)


def test_a_unregistered_id_without_path_match_falls_back_to_derived_id(run_gate):
    _, change, _ = run_gate({"capability_id": UNREGISTERED}, paths=("docs/notes.md",))
    assert change["capability_id"] == "agent-crew.issue-1528"
    assert change["evidence_source"]["capability_id"] == "derived"
    _assert_ignored(change)


def test_b_registered_context_id_wins(run_gate):
    allowed, change, _ = run_gate({"capability_id": "agent-crew.registered"},
                                  issue_body=f"capability: {CONTEXT_PACK}")
    assert allowed is True
    _assert_context_kept(change, "agent-crew.registered")


def test_c_unregistered_id_uses_issue_line_before_paths(run_gate):
    allowed, change, _ = run_gate({"capability_id": UNREGISTERED},
                                  issue_body="intro\ncapability: agent-crew.registered\n")
    assert allowed is True
    assert change["capability_id"] == "agent-crew.registered"
    assert change["evidence_source"]["capability_id"] == "issue"
    _assert_ignored(change)


@pytest.mark.parametrize("registry_text", [
    pytest.param(False, id="missing"),
    pytest.param("{not json", id="not-json"),
    pytest.param("[]", id="not-an-object"),
    pytest.param('{"generation": 29}', id="no-records-key"),
    pytest.param('{"records": null}', id="records-null"),
    pytest.param('{"records": {"agent-crew.x": {}}}', id="records-not-a-list"),
])
def test_d_unreadable_registry_keeps_context_id(run_gate, registry_text):
    _, change, _ = run_gate({"capability_id": UNREGISTERED}, registry_text=registry_text,
                            issue_body="capability: agent-crew.registered")
    _assert_context_kept(change, UNREGISTERED)


def test_e_real_conflict_on_derived_id_still_blocks(run_gate):
    records = [_record("alfred.adr001-memory-layers", owner="alfred",
                       location="agent_crew:src/agent_crew/memory_runtime.py")]
    allowed, change, receipt = run_gate({"capability_id": UNREGISTERED}, records=records)
    assert allowed is False
    assert receipt["reason"] == "OWNER_CONFLICT"
    assert change["capability_id"] == "agent-crew.issue-1528"
    _assert_ignored(change)


@pytest.mark.parametrize("capability_id", [
    "agent-crew.procedural-episode-memory", "agent-crew.old-memory"])
def test_f_retired_context_id_is_kept_and_blocks(run_gate, capability_id):
    allowed, change, receipt = run_gate({"capability_id": capability_id})
    assert allowed is False
    assert receipt == {"verdict": "BLOCK", "reason": "RETIRED_COMPONENT"}
    _assert_context_kept(change, capability_id)


def test_g_implemented_context_id_is_kept(run_gate):
    allowed, change, _ = run_gate({"capability_id": "agent-crew.implemented"})
    assert allowed is True
    _assert_context_kept(change, "agent-crew.implemented")


def test_h_create_keeps_its_new_id(run_gate):
    _, change, _ = run_gate({"capability_id": UNREGISTERED, "change_type": "create"},
                            issue_body="capability: agent-crew.registered")
    assert change["change_type"] == "create"
    _assert_context_kept(change, UNREGISTERED)
