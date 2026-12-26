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


def test_split_across_records_declares_nothing_and_names_the_split(tmp_path):
    # The gate reads one capability_id; declaring the widest cover left the
    # lineage record unevaluated (review of #1409).
    m = mapping(tmp_path, ["src/agent_crew/cli.py", "src/agent_crew/github.py",
                           "src/agent_crew/lineage_human_gate.py"])
    assert m["capability_id"] == ""
    assert m["split_capabilities"] == ["agent-crew.lineage-human-gate",
                                       "agent-crew.task-pipeline-lifecycle"]
    assert m["unregistered_paths"] == []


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
    assert no_suite["support_only"] is (len(paths) == 1)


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


def test_project_scoped_foreign_location_is_foreign(tmp_path):
    # alfred.adr001-memory-layers lists agent_crew:src/agent_crew/memory_runtime.py.
    records = BASE + [
        rec("agent-crew.durable-memory-context-pack", "src/agent_crew/memory_runtime.py"),
        rec("alfred.adr001-memory-layers",
            "~/.agent_crew/memory/adr001_memory.db; agent_crew:src/agent_crew/memory_runtime.py",
            owner="alfred")]
    m = mapping(tmp_path, ["src/agent_crew/memory_runtime.py"], records)
    assert m["foreign_paths"] == {"src/agent_crew/memory_runtime.py":
                                  ["alfred.adr001-memory-layers"]}
    assert m["capability_id"] == ""


def test_unscoped_foreign_location_names_the_owners_repo(tmp_path):
    # Gate rule: an unscoped location is in the owning project's repository.
    records = BASE + [rec("alfred.gate", "src/agent_crew/lineage_human_gate.py",
                          owner="alfred")]
    m = mapping(tmp_path, ["src/agent_crew/lineage_human_gate.py"], records)
    assert m["foreign_paths"] == {}
    assert m["capability_id"] == "agent-crew.lineage-human-gate"


@pytest.mark.parametrize("fields", [
    {"identifiers": ["memory.py"]},
    {"public_interface": "src/agent_crew/telemetry.py"},
    {"evidence": [{"path": "src/agent_crew/telemetry.py"}]},
])
def test_only_implementation_location_covers_a_path(tmp_path, fields):
    records = BASE + [rec("agent-crew.memory", "src/agent_crew/memory_runtime.py", **fields)]
    paths = ["src/agent_crew/cea/memory.py", "src/agent_crew/telemetry.py"]
    m = mapping(tmp_path, paths, records)
    assert m["capability_id"] == ""
    assert m["unregistered_paths"] == paths


def test_implementation_match_is_exact_not_basename_suffix(tmp_path):
    records = BASE + [rec("agent-crew.memory", "memory.py")]
    m = mapping(tmp_path, ["src/agent_crew/cea/memory.py"], records)
    assert m["unregistered_paths"] == ["src/agent_crew/cea/memory.py"]


def run_gate(tmp_path, monkeypatch, paths, verdict, records=BASE, *, reason="",
             project="agent_crew", title="Fix", gate=None, receipt_extra=None,
             ctx=None, issue_body="", allowed=None):
    monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", registry(tmp_path, records))
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "fake-gate")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    comments = []
    monkeypatch.setattr("agent_crew.github.post_pr_comment",
                        lambda pr, body, **k: comments.append(body) or True)
    queue = Mock()
    queue.get_task_context.return_value = dict(ctx or {})

    def run(cmd, **kwargs):
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, issue_body, "")
        if cmd[:3] == ["gh", "pr", "diff"]:
            diff = "".join(f"diff --git a/{p} b/{p}\n+++ b/{p}\n" for p in sorted(paths))
            return subprocess.CompletedProcess(cmd, 0, diff, "")
        assert cmd[0] == "fake-gate"
        change = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text())
        receipt = (gate(change) if gate else
                   {"verdict": verdict, "reason": reason, **(receipt_extra or {})})
        Path(cmd[cmd.index("--receipt") + 1]).write_text(json.dumps(receipt))
        return subprocess.CompletedProcess(cmd, 10 if receipt["verdict"] == "BLOCK" else 0,
                                           "", "")

    monkeypatch.setattr("agent_crew.conformance_gate.subprocess.run", run)
    decision = _conformance_gate_allows_merge(
        queue, "impl-1341", project=project, pr_number=1400, title=title,
        task_desc=title, issue=1341, receipt_dir=str(tmp_path), repo=REPO)
    assert decision is (verdict != "BLOCK" if allowed is None else allowed)
    change = json.loads((tmp_path / "impl-1341-pr1400.change.json").read_text())
    calls = queue.patch_context.call_args or queue.mark_needs_human.call_args
    return change, calls[0][-1]["conformance_gate"], comments


def test_change_evidence_declares_registry_capability(tmp_path, monkeypatch):
    change, _, comments = run_gate(
        tmp_path, monkeypatch,
        ["src/agent_crew/lineage_human_gate.py", "tests/unit/test_x.py"], "ALLOW")
    assert "declared_capabilities" not in change
    assert change["capability_id"] == "agent-crew.lineage-human-gate"
    assert change["evidence_source"]["capability_id"] == "registry_path"
    assert "unregistered_paths" not in change and comments == []


def test_change_evidence_names_unregistered_paths(tmp_path, monkeypatch):
    change, record, comments = run_gate(
        tmp_path, monkeypatch,
        ["src/agent_crew/notify.py", "src/agent_crew/server.py"], "REVIEW")
    assert change["capability_id"] == "agent-crew.issue-1341"
    assert change["evidence_source"]["capability_id"] == "derived"
    assert change["unregistered_paths"] == ["src/agent_crew/notify.py"]
    assert record["unregistered_paths"] == ["src/agent_crew/notify.py"]
    assert len(comments) == 1 and "`src/agent_crew/notify.py`" in comments[0]


def test_change_evidence_keeps_foreign_cover_visible(tmp_path, monkeypatch):
    records = BASE + [rec("alfred.gate", REPO + ":src/agent_crew/lineage_human_gate.py",
                          owner="alfred")]
    change, record, comments = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/lineage_human_gate.py"], "REVIEW", records,
        reason="OWNER_KEYWORD_OVERLAP", allowed=False)
    assert change["capability_id"] == "agent-crew.issue-1341"
    assert change["foreign_paths"] == {"src/agent_crew/lineage_human_gate.py": ["alfred.gate"]}
    assert (record["verdict"], record["effective_reason"]) == ("BLOCK", "OWNER_CONFLICT")
    assert (record["gate_verdict"], record["gate_reason"]) == ("REVIEW", "OWNER_KEYWORD_OVERLAP")
    assert record["merge_allowed"] is False and comments == []


def test_split_change_is_review_naming_the_split(tmp_path, monkeypatch):
    paths = (["src/agent_crew/cli.py", "src/agent_crew/github.py",
              "src/agent_crew/lineage_human_gate.py"] + [f"docs/{i}.md" for i in range(20)])
    change, record, comments = run_gate(tmp_path, monkeypatch, paths, "REVIEW",
                                        reason="UNREGISTERED_MODIFY")
    assert change["capability_id"] == "agent-crew.issue-1341"
    split = ["agent-crew.lineage-human-gate", "agent-crew.task-pipeline-lifecycle"]
    assert change["split_capabilities"] == split and record["split_capabilities"] == split
    # Docs sort first; the implementation files must still reach the gate text.
    assert "src/agent_crew/lineage_human_gate.py" in change["text"]
    assert len(comments) == 1 and "split change" in comments[0]
    assert all(f"`{c}`" in comments[0] for c in split)


def test_split_change_never_allows(tmp_path, monkeypatch):
    paths = ["src/agent_crew/cli.py", "src/agent_crew/lineage_human_gate.py"]
    _, record, comments = run_gate(tmp_path, monkeypatch, paths, "ALLOW",
                                   reason="NEW_CAPABILITY_WITH_OWNER_EVIDENCE")
    assert record["verdict"] == "REVIEW" and record["gate_verdict"] == "ALLOW"
    assert len(comments) == 1


NO_SUITE = [r for r in BASE if not r["capability_id"].endswith("suite")]


def test_support_only_change_without_suite_is_not_unregistered(tmp_path, monkeypatch):
    change, record, comments = run_gate(
        tmp_path, monkeypatch, ["docs/guide.md"], "REVIEW", NO_SUITE,
        reason="UNREGISTERED_MODIFY")
    assert change["excluded_paths"] == ["docs/guide.md"] and change["support_only"] is True
    assert record["verdict"] == "ALLOW" and record["merge_allowed"] is True
    assert record["gate_verdict"] == "REVIEW"
    assert record["gate_reason"] == "UNREGISTERED_MODIFY"
    assert "unregistered_paths" not in record and comments == []


@pytest.mark.parametrize("verdict,reason,extra", [
    ("REVIEW", "UNREGISTERED_MODIFY", {"retired_matches": [{"capability_id": "x.old"}]}),
    ("REVIEW", "OWNER_KEYWORD_OVERLAP", {}),
    ("BLOCK", "OWNER_CONFLICT", {}),
])
def test_support_only_change_keeps_other_gate_checks(tmp_path, monkeypatch, verdict,
                                                     reason, extra):
    _, record, _ = run_gate(tmp_path, monkeypatch, ["docs/guide.md"], verdict, NO_SUITE,
                            reason=reason, receipt_extra=extra)
    assert record["verdict"] == verdict and "gate_verdict" not in record


# --- the real ADR-004 gate (alfred tools/contract_registry.py) ---------------

ALFRED_TOOLS = Path.home() / "alfred" / "tools"
LIVE_REGISTRY = Path.home() / "alfred" / "governance" / "capability_registry.json"


@pytest.fixture
def real_gate(tmp_path, monkeypatch):
    if not (ALFRED_TOOLS / "contract_registry.py").exists() or not LIVE_REGISTRY.exists():
        pytest.skip("ADR-004 gate not installed on this host")
    monkeypatch.syspath_prepend(str(ALFRED_TOOLS))
    import contract_registry as cr
    live = {r["capability_id"]: r for r in json.loads(LIVE_REGISTRY.read_text())["records"]}
    now = cr._dt.datetime.now(cr._dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def build(cap_ids, extra=()):
        records = [dict(live[c], verified_at=now) for c in cap_ids if c in live]
        if len(records) != len(cap_ids):
            pytest.skip("live registry lacks a fixture record")
        records += [dict(e, verified_at=now) for e in extra]
        path = tmp_path / "gate-registry.json"
        path.write_text(json.dumps({
            "schema_version": 1, "generation": 27, "generated_at": now, "max_age_days": 14,
            "covered_projects": ["agent_crew", "alfred", "athena", "quota_core"],
            "records": records}))

        def gate(change):
            return cr.conformance_check(change, registry_path=str(path), contracts=lambda: [])
        return records, gate
    return build


def full_rec(cap, location, owner="agent_crew", **fields):
    return {**{k: None for k in ("canonical_name", "description", "owning_agent",
                                 "public_interface", "dependencies", "related_adrs",
                                 "supersedes", "superseded_by")},
            "canonical_name": cap, "description": cap, "dependencies": [], "related_adrs": [],
            **rec(cap, location, owner, **fields)}


def test_real_gate_project_scoped_foreign_owner_blocks(tmp_path, monkeypatch, real_gate):
    records, gate = real_gate(["agent-crew.durable-memory-context-pack",
                               "alfred.adr001-memory-layers"])
    change, record, _ = run_gate(tmp_path, monkeypatch, ["src/agent_crew/memory_runtime.py"],
                                 "BLOCK", records, title="Fix memory layer", gate=gate)
    assert change["evidence_source"]["capability_id"] == "derived"
    receipt = json.loads(Path(record["receipt_path"]).read_text())
    assert (receipt["verdict"], receipt["reason"]) == ("BLOCK", "OWNER_CONFLICT")


@pytest.mark.parametrize("path", ["src/agent_crew/cea/memory.py", "src/agent_crew/telemetry.py"])
def test_real_gate_reviews_paths_without_implementation(tmp_path, monkeypatch, real_gate, path):
    records, gate = real_gate(["agent-crew.durable-memory-context-pack"], [
        full_rec("agent-crew.telemetry-evidence", "src/agent_crew/server.py",
                 evidence=[{"path": "src/agent_crew/telemetry.py"}])])
    change, record, comments = run_gate(tmp_path, monkeypatch, [path], "REVIEW", records,
                                        gate=gate)
    receipt = json.loads(Path(record["receipt_path"]).read_text())
    assert (receipt["verdict"], receipt["reason"]) == ("REVIEW", "UNREGISTERED_MODIFY")
    assert record["unregistered_paths"] == [path] and f"`{path}`" in comments[0]


def test_real_gate_split_receipt_is_review(tmp_path, monkeypatch, real_gate):
    records, gate = real_gate(["agent-crew.task-pipeline-lifecycle",
                               "agent-crew.lineage-human-gate", "agent-crew.test-suite"])
    paths = (["src/agent_crew/cli.py", "src/agent_crew/github.py",
              "src/agent_crew/lineage_human_gate.py"] + [f"docs/{i}.md" for i in range(20)])
    _, record, comments = run_gate(tmp_path, monkeypatch, paths, "REVIEW", records, gate=gate)
    receipt = json.loads(Path(record["receipt_path"]).read_text())
    assert receipt["verdict"] == "REVIEW" and record["verdict"] == "REVIEW"
    assert record["split_capabilities"] == ["agent-crew.lineage-human-gate",
                                            "agent-crew.task-pipeline-lifecycle"]
    assert "split change" in comments[0]


@pytest.mark.parametrize("project", ["athena", "quota_core"])
def test_real_gate_support_only_without_suite(tmp_path, monkeypatch, real_gate, project):
    records, gate = real_gate([], [full_rec(f"{project}.core", "src/core.py", owner=project)])
    change, record, comments = run_gate(tmp_path, monkeypatch, ["docs/guide.md"], "ALLOW",
                                        records, project=project, gate=gate)
    assert change["excluded_paths"] == ["docs/guide.md"]
    receipt = json.loads(Path(record["receipt_path"]).read_text())
    assert receipt["reason"] == "UNREGISTERED_MODIFY"
    assert record["verdict"] == "ALLOW" and record["gate_reason"] == "UNREGISTERED_MODIFY"
    assert comments == []


MEMORY = ["agent-crew.durable-memory-context-pack", "alfred.adr001-memory-layers"]


def receipt_of(record):
    receipt = json.loads(Path(record["receipt_path"]).read_text())
    return receipt["verdict"], receipt["reason"]


def test_real_gate_foreign_owner_blocks_with_a_neutral_title(tmp_path, monkeypatch, real_gate):
    # Review of #1409: the gate finds owners by text; a title naming nothing
    # left the foreign record unmatched, so REVIEW and merge_allowed.
    records, gate = real_gate(MEMORY)
    change, record, _ = run_gate(tmp_path, monkeypatch, ["src/agent_crew/memory_runtime.py"],
                                 "BLOCK", records, title="Reduce SQLite contention", gate=gate)
    assert change["foreign_paths"] == {"src/agent_crew/memory_runtime.py":
                                       ["alfred.adr001-memory-layers"]}
    assert receipt_of(record) == ("BLOCK", "OWNER_CONFLICT")
    assert record["merge_allowed"] is False and record["verdict"] == "BLOCK"


def declare(source, cap):
    """Explicit declaration from the task context or from the issue body."""
    if source == "context":
        return {"ctx": {"capability_id": cap}}
    return {"issue_body": f"Some text\ncapability_id: {cap}\n"}


@pytest.mark.parametrize("source", ["context", "issue"])
def test_real_gate_explicit_declaration_keeps_foreign_owner_block(tmp_path, monkeypatch,
                                                                 real_gate, source):
    records, gate = real_gate(MEMORY)
    change, record, _ = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/memory_runtime.py"], "BLOCK", records,
        title="Fix memory layer", gate=gate,
        **declare(source, "agent-crew.durable-memory-context-pack"))
    assert change["rejected_declaration"]["source"] == source
    assert receipt_of(record) == ("BLOCK", "OWNER_CONFLICT")
    assert record["merge_allowed"] is False


PIPELINE = ["agent-crew.task-pipeline-lifecycle", "agent-crew.lineage-human-gate",
            "agent-crew.test-suite"]


@pytest.mark.parametrize("source", ["context", "issue"])
@pytest.mark.parametrize("paths", [
    ["src/agent_crew/telemetry.py"],
    ["src/agent_crew/cli.py", "src/agent_crew/lineage_human_gate.py"],
])
def test_real_gate_explicit_declaration_does_not_allow_uncovered_or_split(
        tmp_path, monkeypatch, real_gate, source, paths):
    records, gate = real_gate(PIPELINE)
    change, record, comments = run_gate(
        tmp_path, monkeypatch, paths, "REVIEW", records, gate=gate,
        **declare(source, "agent-crew.task-pipeline-lifecycle"))
    assert change["evidence_source"]["capability_id"] == "derived"
    assert change["rejected_declaration"] == {
        "capability_id": "agent-crew.task-pipeline-lifecycle", "source": source,
        "foreign_paths": [],
        "uncovered_paths": [p for p in paths if "lineage" in p or "telemetry" in p]}
    assert receipt_of(record) == ("REVIEW", "UNREGISTERED_MODIFY")
    assert record["verdict"] == "REVIEW"
    assert "`agent-crew.task-pipeline-lifecycle`" in comments[0]


@pytest.mark.parametrize("source", ["context", "issue"])
def test_real_gate_valid_explicit_declaration_keeps_precedence(tmp_path, monkeypatch,
                                                              real_gate, source):
    # server.py is also covered by a narrower record; the declaration still wins.
    records, gate = real_gate(PIPELINE + ["agent-crew.durable-attribution-lifecycle-stream"])
    change, record, comments = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/server.py", "tests/unit/test_x.py"],
        "ALLOW", records, gate=gate,
        **declare(source, "agent-crew.task-pipeline-lifecycle"))
    assert change["capability_id"] == "agent-crew.task-pipeline-lifecycle"
    assert change["evidence_source"]["capability_id"] == source
    assert "rejected_declaration" not in change
    assert receipt_of(record)[0] == "ALLOW" and record["merge_allowed"] is True
    assert comments == []


def test_real_gate_repo_qualified_foreign_owner_blocks(tmp_path, monkeypatch, real_gate):
    # Review of #1409 (xr1): the gate cannot resolve owner/repo: locations for
    # path overlap, so its raw receipt is REVIEW / OWNER_KEYWORD_OVERLAP.
    records, gate = real_gate(PIPELINE, [
        full_rec("alfred.gate", REPO + ":src/agent_crew/lineage_human_gate.py",
                 owner="alfred")])
    change, record, comments = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/lineage_human_gate.py"], "REVIEW", records,
        title="Reduce SQLite contention", gate=gate, allowed=False)
    assert change["foreign_paths"] == {"src/agent_crew/lineage_human_gate.py": ["alfred.gate"]}
    assert receipt_of(record) == ("REVIEW", "OWNER_KEYWORD_OVERLAP")
    assert (record["verdict"], record["effective_reason"]) == ("BLOCK", "OWNER_CONFLICT")
    assert (record["gate_verdict"], record["gate_reason"]) == ("REVIEW", "OWNER_KEYWORD_OVERLAP")
    assert record["merge_allowed"] is False and comments == []


def old_rec(state):
    return full_rec("agent-crew.old", "src/agent_crew/old.py", lifecycle_state=state)


@pytest.mark.parametrize("source", ["context", "issue"])
@pytest.mark.parametrize("state", ["retired", "archived"])
def test_real_gate_inactive_declaration_does_not_hide_foreign_owner(
        tmp_path, monkeypatch, real_gate, source, state):
    records, gate = real_gate(MEMORY, [old_rec(state)])
    change, record, _ = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/memory_runtime.py"], "BLOCK", records,
        title="Reduce SQLite contention", gate=gate, **declare(source, "agent-crew.old"))
    assert change["capability_id"] == "agent-crew.issue-1341"
    assert change["rejected_declaration"] == {
        "capability_id": "agent-crew.old", "source": source, "lifecycle_state": state,
        "foreign_paths": ["src/agent_crew/memory_runtime.py"], "uncovered_paths": []}
    assert receipt_of(record) == ("BLOCK", "OWNER_CONFLICT")
    assert record["verdict"] == "BLOCK" and record["merge_allowed"] is False


@pytest.mark.parametrize("source", ["context", "issue"])
@pytest.mark.parametrize("state", ["retired", "archived"])
def test_real_gate_inactive_declaration_never_authorizes(tmp_path, monkeypatch, real_gate,
                                                         source, state):
    # No foreign owner: the retired ID alone must not make the change mergeable.
    records, gate = real_gate(PIPELINE, [old_rec(state)])
    change, record, comments = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/server.py"], "BLOCK", records, gate=gate,
        **declare(source, "agent-crew.old"))
    assert change["rejected_declaration"]["lifecycle_state"] == state
    assert change["evidence_source"]["capability_id"] == "derived"
    assert (record["verdict"], record["merge_allowed"]) == ("BLOCK", False)
    assert record["effective_reason"] == "RETIRED_COMPONENT"
    assert record["gate_verdict"] != "BLOCK"
    assert comments == []


@pytest.mark.parametrize("source", ["context", "issue"])
@pytest.mark.parametrize("state", ["deprecated", "withdrawn", "superseded"])
def test_real_gate_keeps_retired_component_block(tmp_path, monkeypatch, real_gate,
                                                 source, state):
    # States the gate itself treats as retired keep its own RETIRED_COMPONENT
    # block in the raw receipt; the declaration is passed through untouched.
    records, gate = real_gate(MEMORY, [old_rec(state)])
    change, record, _ = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/memory_runtime.py"], "BLOCK", records,
        gate=gate, **declare(source, "agent-crew.old"))
    assert change["capability_id"] == "agent-crew.old"
    assert "rejected_declaration" not in change
    assert receipt_of(record) == ("BLOCK", "RETIRED_COMPONENT")
    assert "effective_reason" not in record and record["merge_allowed"] is False


def test_unknown_declaration_is_not_treated_as_inactive(tmp_path, monkeypatch):
    change, record, _ = run_gate(
        tmp_path, monkeypatch, ["src/agent_crew/server.py"], "REVIEW",
        BASE + [rec("agent-crew.old", "src/agent_crew/old.py", lifecycle_state="retired")],
        reason="UNREGISTERED_MODIFY", ctx={"capability_id": "agent-crew.never-registered"})
    assert change["capability_id"] == "agent-crew.never-registered"
    assert "rejected_declaration" not in change and "effective_reason" not in record
