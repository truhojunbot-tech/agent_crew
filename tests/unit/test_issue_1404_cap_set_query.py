"""#1404: admission probes cap history in sets, preserving the first blocker."""
# ruff: noqa: F811  (imported pytest fixtures)
import json
import time

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew.cea import wiring
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import BASE, q, task  # noqa: F401
from tests.unit.test_issue_1194_lock_hold_r2 import trace  # noqa: F401

BUDGET, ROUNDS, GRANT = gate._TERMINAL_PREFIXES
OTHER = "successor_refused: default_branch_unverified"


def test_durable_cap_refusals_first_matching_event_per_task(q, trace):
    for node, reason in [("a", OTHER), ("a", GRANT), ("b", BUDGET), ("a", ROUNDS),
                         ("c", OTHER), ("d", ROUNDS), ("outside", GRANT)]:
        q.record_exec_event(node, "successor_refused", at=1, terminal_reason=reason)
    q.record_exec_event("c", "coordinator_notice", at=1, terminal_reason=GRANT)
    with q._connect() as conn:
        ids = ["a", "b", "c", "d", "missing", "a"]
        expected = {node: reason for node in ids
                    if (reason := gate.durable_cap_refusal(conn, node))}
        assert expected == {"a": GRANT, "b": BUDGET, "d": ROUNDS}
        trace.statements.clear()
        assert gate.durable_cap_refusals(conn, []) == {}
        assert gate.durable_cap_refusals(conn, iter(ids)) == expected
        assert len([s for s in trace.statements if "task_exec_events" in s]) == 1


def _seed(q, size, case):
    """One root and its completed descendants, all on the incoming PR and issue."""
    legacy = case == "legacy"
    cutoff = gate.LEGACY_LINEAGE_END_CUTOFF
    with q._connect() as conn:
        conn.executemany(
            "INSERT INTO tasks (task_id, task_type, description, project, context, "
            "status, verdict, pr_number, created_at, receipt_id) "
            "VALUES (?, ?, 'history', 'agent_crew', ?, 'completed', ?, ?, ?, ?)",
            [(f"t{i}", "review" if legacy and i else "implement",
              json.dumps({**BASE, **({"prev_task_id": "t0"} if i else {})}),
              "request_changes" if legacy and i else None, BASE["pr_number"], cutoff - size + i, f"r{i}")
             for i in range(size)],
        )
    if legacy:
        q.record_exec_event("t2", "coordinator_notice", at=cutoff - 1, kind="lineage_end",
                            terminal_reason=ROUNDS, fix_round=1, fix_round_cap=1)
    else:
        q.record_exec_event("t2", "successor_refused", at=cutoff,
                            terminal_reason=GRANT if case == "refused" else OTHER)
        if case == "refused":
            # Event order must not displace the first blocker in lineage order.
            q.record_exec_event("t1", "successor_refused", at=cutoff, terminal_reason=BUDGET)


def test_legacy_proof_stays_bound_to_each_review(q):
    _seed(q, 9, "legacy")
    cutoff = gate.LEGACY_LINEAGE_END_CUTOFF
    for node, used, at in [("t1", 1, cutoff - 1), ("t3", 2, cutoff - 1),
                           ("t4", True, cutoff - 1), ("t5", 1, cutoff), ("t6", 0, cutoff - 1)]:
        q.record_exec_event(node, "coordinator_notice", at=at, kind="lineage_end",
                            terminal_reason=ROUNDS, fix_round=used, fix_round_cap=1)
    # Both t1 and t3 have children. Only t3's admission preserves its leaf proof.
    q.merge_task_context("t7", {"prev_task_id": "t1"})
    q.merge_task_context("t8", {"prev_task_id": "t3"})
    q.record_exec_event("t0", "lineage_extra_round_admitted", at=cutoff, review_task_id="t3")
    with q._connect() as conn:
        parsed = gate._project_rows(conn, "agent_crew")
        assert gate._legacy_lineage_end_refusals(conn, (r for r, *_ in parsed)) == {"t2", "t3"}


def _post(q, trace):
    app = create_app(q.db_path, project="agent_crew", watchdog_disabled=True,
                     anomaly_disabled=True)
    with TestClient(app) as client:
        trace.statements.clear()
        started = time.perf_counter()
        response = client.post("/tasks", json=task("incoming", prev_task_id="t0").__dict__,
                               headers={"X-Agent-Crew-Project": "agent_crew"})
        elapsed = time.perf_counter() - started
        count = sum("task_exec_events" in s.lower() for s in trace.statements)
    return (response.status_code, response.json()), count, elapsed


@pytest.mark.parametrize("case,blocker", [("unrefused", None), ("refused", "t1"), ("legacy", "t2")])
def test_post_matches_per_row_admission_with_bounded_event_reads(
        q, tmp_path, trace, case, blocker, monkeypatch):
    # Keep external policy providers and shadow reports out of the unit timing.
    monkeypatch.delenv("AGENT_CREW_TOKENOMICS_POLICY_PATH", raising=False)
    monkeypatch.setattr(wiring, "install_from_env", lambda **kw: wiring.Wiring())
    small = TaskQueue(str(tmp_path / "small.db"))
    _seed(small, 7, case)
    _seed(q, 700, case)
    small_answer, small_count, _ = _post(small, trace)
    answer, count, elapsed = _post(q, trace)
    print(f"{case}: 7 rows {small_count} statements, 700 rows {count} in {elapsed:.3f}s")
    # next_admissible names the lineage's newest review, which grows with the seed.
    hint = answer[1].get("detail", {}).pop("next_admissible", None)
    small_hint = small_answer[1].get("detail", {}).pop("next_admissible", None)
    if case == "legacy":
        assert hint["steps"][0]["prev_task_id"] == "t699"
        assert small_hint["steps"][0]["prev_task_id"] == "t6"
        hint["steps"][0]["prev_task_id"] = small_hint["steps"][0]["prev_task_id"]
    assert hint == small_hint
    assert answer == small_answer
    if blocker:
        assert answer == (409, {"detail": {"error": "LINEAGE_HUMAN_GATE",
                                          "reason": "fix_budget_exhausted",
                                          "blocking_task_id": blocker,
                                          "admitted_task_id": None}})
    else:
        assert answer == (201, {"task_id": "incoming"})
    assert 0 < count == small_count <= 8
    assert elapsed < 0.75

    # Replay the same 700 rows with one lookup per task on a fresh database.
    reference = TaskQueue(str(tmp_path / "per-row.db"))
    _seed(reference, 700, case)
    legacy = gate._legacy_lineage_end_refusals

    def per_row(conn, ids):
        return {node: reason for node in ids
                if (reason := gate.durable_cap_refusal(conn, node))}

    def legacy_per_row(conn, rows):
        return {row["task_id"] for row in rows if legacy(conn, [row])}

    monkeypatch.setattr(gate, "durable_cap_refusals", per_row)
    monkeypatch.setattr(gate, "_legacy_lineage_end_refusals", legacy_per_row)
    per_row_answer, per_row_count, _ = _post(reference, trace)
    assert per_row_count >= 700
    per_row_hint = per_row_answer[1].get("detail", {}).pop("next_admissible", None)
    if case == "legacy":
        assert per_row_hint["steps"][0]["prev_task_id"] == "t699"
        per_row_hint["steps"][0]["prev_task_id"] = "t6"
    assert per_row_hint == hint
    assert answer == per_row_answer
