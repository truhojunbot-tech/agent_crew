"""#1535: a context capability_id with no registry record must not win the ADR-004 gate."""

import json
import subprocess
from itertools import count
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
    monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "fake-gate")
    monkeypatch.setattr("agent_crew.github.pr_head_sha", lambda *a, **k: "a" * 40)
    monkeypatch.setattr("agent_crew.github.post_pr_comment", lambda *a, **k: True)
    seq = count(1)

    def gate(context, *, records=RECORDS, registry_text=None, paths=PR_1529_PATHS, issue_body=""):
        """Return (allowed, change.json, receipt). ``registry_text=False`` leaves no file."""
        call_dir = tmp_path / f"call-{next(seq)}"
        call_dir.mkdir()
        registry = call_dir / "registry.json"
        monkeypatch.setenv("AGENT_CREW_CEA_REGISTRY_PATH", str(registry))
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
        queue = TaskQueue(str(call_dir / "tasks.db"))
        queue.enqueue(TaskRequest(task_id="impl-1528", task_type="implement",
                                  description="Index project memory", branch="agent/1528",
                                  context=context))
        allowed = _conformance_gate_allows_merge(
            queue, "impl-1528", project="agent_crew", pr_number=1529,
            title="Index project memory", task_desc="Index project memory", issue=1528,
            receipt_dir=str(call_dir / "receipts"), repo=REPO)
        # The task row's declared id is never rewritten.
        assert queue.get_task_context("impl-1528").get("capability_id") == \
            context.get("capability_id")
        stem = call_dir / "receipts" / "impl-1528-pr1529"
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
    pytest.param("", id="empty-file"),
    pytest.param("{not json", id="not-json"),
    pytest.param("[]", id="not-an-object"),
    pytest.param('{"generation": 29}', id="no-records-key"),
    pytest.param('{"records": null}', id="records-null"),
    pytest.param('{"records": {"agent-crew.x": {}}}', id="records-not-a-list"),
    pytest.param('{"generation": 29, "records": []}', id="empty-records"),
    pytest.param('{"records": [123, "bad"]}', id="damaged-items"),
    pytest.param(
        '{"records": [{"owning_project": "agent_crew"}, '
        '{"capability_id": ""}, {"capability_id": "   "}, {"capability_id": 42}]}',
        id="no-valid-capability-id",
    ),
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


@pytest.mark.parametrize("place", [
    pytest.param("conformance_gate._registry_records", id="conformance_gate._registry_records"),
    pytest.param("conformance_gate._registry_capability_for_paths",
                 id="conformance_gate._registry_capability_for_paths"),
    pytest.param("conformance_gate.context_id_check", id="conformance_gate.context_id_check"),
    pytest.param("conformance_gate.derived_path_handoff",
                 id="conformance_gate.derived_path_handoff"),
    pytest.param("test_issue_588.run_auto_merge_isolation",
                 id="test_issue_588.run_auto_merge_isolation"),
    pytest.param("test_issue_606.real_gate_isolation", id="test_issue_606.real_gate_isolation"),
    pytest.param("test_issue_1201.precedence_isolation",
                 id="test_issue_1201.precedence_isolation"),
    pytest.param("test_issue_1535.run_gate_isolation", id="test_issue_1535.run_gate_isolation"),
])
def test_pr_diff_registry_boundary_places(place, tmp_path, monkeypatch, run_gate):
    """One row per registry-boundary place in PR #1542's diff (validity + isolation)."""
    import builtins
    from agent_crew.cea import wiring
    from agent_crew.conformance_gate import _registry_capability_for_paths, _registry_records

    host_default = wiring.DEFAULT_REGISTRY_PATH

    def _spy_reads(predicate):
        seen = []
        real_open = builtins.open

        def tracked(file, mode="r", *args, **kwargs):
            if not any(flag in str(mode) for flag in ("w", "a", "x")) and predicate(str(file)):
                seen.append(str(file))
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", tracked)
        return seen

    if place == "conformance_gate._registry_records":
        reg = tmp_path / "reg.json"
        for text in ("", '{"generation": 29, "records": []}', '{"records": [123, "bad"]}',
                     '{"records": [{"owning_project": "agent_crew"}, '
                     '{"capability_id": ""}, {"capability_id": "   "}, {"capability_id": 7}]}'):
            reg.write_text(text)
            assert _registry_records(str(reg)) is None
        reg.write_text(json.dumps({"records": [123, {"capability_id": "agent-crew.ok"}]}))
        assert _registry_records(str(reg)) == [{"capability_id": "agent-crew.ok"}]
        return

    if place == "conformance_gate._registry_capability_for_paths":
        reg = tmp_path / "reg.json"
        reg.write_text(json.dumps({"records": RECORDS}))
        reads = _spy_reads(lambda path: path == str(reg))
        assert _registry_capability_for_paths(
            "agent_crew", set(PR_1529_PATHS), str(reg), repo=REPO, records=None) == ""
        assert _registry_capability_for_paths(
            "agent_crew", set(PR_1529_PATHS), str(reg), repo=REPO, records=[]) == ""
        assert _registry_capability_for_paths(
            "agent_crew", set(PR_1529_PATHS), str(reg), repo=REPO,
            records=[123, {"capability_id": "   ", "owning_project": "agent_crew",
                           "lifecycle_state": "active",
                           "implementation_location": "src/agent_crew/memory_runtime.py"}]) == ""
        assert reads == []
        return

    if place == "conformance_gate.context_id_check":
        for text in ('{"generation": 29, "records": []}', '{"records": [123, "bad"]}'):
            _, change, _ = run_gate({"capability_id": UNREGISTERED}, registry_text=text,
                                    issue_body="capability: agent-crew.registered")
            _assert_context_kept(change, UNREGISTERED)
        mixed = json.dumps({"records": [123, _record("agent-crew.registered")]})
        _, change, _ = run_gate({"capability_id": UNREGISTERED}, registry_text=mixed,
                                issue_body="capability: agent-crew.registered")
        assert change["capability_id"] == "agent-crew.registered"
        assert change["evidence_source"]["capability_id"] == "issue"
        _assert_ignored(change)
        return

    if place == "conformance_gate.derived_path_handoff":
        reads = _spy_reads(lambda path: path.endswith("/registry.json"))
        _, change, _ = run_gate({}, registry_text='{"generation": 29, "records": []}')
        assert change["capability_id"] == "agent-crew.issue-1528"
        assert change["evidence_source"]["capability_id"] == "derived"
        assert len(reads) == 1
        reads.clear()
        _, change, _ = run_gate({"capability_id": UNREGISTERED, "change_type": "create"})
        _assert_context_kept(change, UNREGISTERED)
        assert reads == []
        return

    if place == "test_issue_588.run_auto_merge_isolation":
        from agent_crew import cli as cli_mod
        from tests.unit import test_issue_588_conformance_gate as t588

        monkeypatch.setattr(cli_mod, "_require_run_admission", lambda repo, issue: {})
        monkeypatch.setattr("agent_crew.github.post_pr_comment", lambda *a, **k: True)
        monkeypatch.delenv("AGENT_CREW_CEA_REGISTRY_PATH", raising=False)
        monkeypatch.delenv("AGENT_CREW_CEA_CAPABILITY_REGISTRY", raising=False)
        monkeypatch.setenv("AGENT_CREW_CONFORMANCE_GATE_CMD", "'")
        reads = _spy_reads(lambda path: path == host_default)
        work = tmp_path / "case588"
        work.mkdir()
        merges, q, impl_id, _ = t588._run_auto_merge(work, monkeypatch)
        assert merges == []
        assert reads == []
        assert hasattr(t588, "_isolated_registry")
        rec = q.get_task_context(impl_id)["conformance_gate"]
        assert rec["verdict"] == "REVIEW" and "No closing quotation" in rec["error"]
        return

    if place == "test_issue_606.real_gate_isolation":
        from tests.unit import test_issue_606_gate_evidence as t606

        host_dir = tmp_path / "host606"
        host_dir.mkdir()
        fake_host_reg = host_dir / "capability_registry.json"
        fake_host_reg.write_text(json.dumps({"generation": 29, "records": RECORDS}))
        fake_checker = host_dir / "checker.py"
        fake_checker.write_text(
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "out = args[args.index('--receipt') + 1]\n"
            "open(out, 'w').write(json.dumps({'verdict': 'ALLOW', 'registry_generation': 29}))\n"
        )
        monkeypatch.setattr(t606, "CHECKER", fake_checker)
        monkeypatch.setattr(t606, "REGISTRY", fake_host_reg)
        monkeypatch.setattr(wiring, "DEFAULT_REGISTRY_PATH", str(fake_host_reg))
        work = tmp_path / "case606"
        work.mkdir()
        t606._setup_real_gate(work, monkeypatch)
        reads = _spy_reads(lambda path: path in {host_default, str(fake_host_reg)})
        _, allowed, _, receipt = t606._gate(work, monkeypatch, diff=t606._CONTEXT_DIFF)
        assert allowed is True and receipt["verdict"] == "ALLOW"
        assert wiring.DEFAULT_REGISTRY_PATH == str(work / "registry.json")
        assert reads == []
        return

    if place == "test_issue_1201.precedence_isolation":
        from tests.unit import test_issue_1201_capability_paths as t1201

        monkeypatch.delenv("AGENT_CREW_CEA_REGISTRY_PATH", raising=False)
        reads = _spy_reads(lambda path: path == host_default)
        work = tmp_path / "case1201"
        work.mkdir()
        t1201.test_change_builder_precedence_and_issue_reference(
            work, monkeypatch, {"capability_id": "athena.context"},
            "capability: athena.declared", False, "athena.context", "context")
        assert reads == []
        return

    if place == "test_issue_1535.run_gate_isolation":
        reads = _spy_reads(lambda path: path == host_default)
        _, change_missing, _ = run_gate({"capability_id": UNREGISTERED}, registry_text=False)
        _assert_context_kept(change_missing, UNREGISTERED)
        allowed, change_default, _ = run_gate({"capability_id": UNREGISTERED})
        assert allowed is True and change_default["capability_id"] == CONTEXT_PACK
        assert reads == []
        return

    pytest.fail(f"unhandled place: {place}")
