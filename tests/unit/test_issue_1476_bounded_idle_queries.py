"""#1476: periodic queue reads must skip unrelated rows with large JSON payloads."""

import json
import sqlite3

import pytest

from agent_crew.queue import MalformedStoredRow, TaskQueue

QUERIES = [
    ("codex_quota_holds", (), "idx_tasks_codex_quota_hold"),
    ("list_tasks_with_context_key_prefix", ("cloud_",), "idx_tasks_cloud_context"),
    ("pending_rounds_cap_reresolutions", (), "idx_shadow_canary_reason"),
    ("outbox_pending", (), "idx_outbox_state"),
    ("outbox_pending", (False,), "idx_outbox_state"),
]


@pytest.fixture
def legacy(tmp_path):
    """Populate a v15 database before the first index build."""
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    with sqlite3.connect(queue.db_path) as db:
        for _, _, index in QUERIES:
            db.execute(f"DROP INDEX IF EXISTS {index}")
        db.executemany(
            "INSERT INTO tasks(task_type,description,task_id,priority,created_at,status,"
            "error_info,context,quarantine_field,receipt_id) "
            "VALUES ('implement','d',?,?,?,?,?,?,?,'fixture')", [
                ("z", 3, 1, "dispatched", '{"codex_quota_hold":{"probe":true}}',
                 '{"cloud_cost":2}', ""),
                ("a", 3, 1, "blocked", '{"codex_quota_hold":{}}', '{"CLOUD_X":1}', ""),
                ("value", 1, 2, "completed", None, '{"note":"cloud_value"}', ""),
                ("nested", 3, 0, "failed", '{"codex_quota_hold":{"a":1}}',
                 '{"nested":{"cloud_key":1}}', ""),
                ("other", 3, 1, "pending", '{"codex_quota_hold":null}', '{"cloudX":1}', ""),
                ("bad", 3, 1, "pending", '{"codex_quota_hold":', 'broken', ""),
                ("quarantined", 1, 1, "pending", None, '{"cloud_bad":', "context"),
                ("null", 3, 1, "pending", None, 'null', ""),
            ])
        db.executemany(
            "INSERT INTO tokenomics_shadow_receipts(task_id,decision_source,actual_execution_json,"
            "created_at,updated_at,canary_reason,canary_applied,canary_counterfactual) "
            "VALUES (?,'test','{}',0,0,?,?,?)", [
                ("z", "switch_on:pending_reresolve", 0, '{"cascade_pending":true}'),
                ("a", "contract_wait_timeout", 0, '{"pending_reresolve":true}'),
                ("b", "switch_off:pending_reresolve", 0, '{"pending_reresolve":1}'),
                ("c", "switch_on:fresh_reresolved", 0, '{"cascade_pending":1}'),
                ("bad", "contract_wait_timeout", 0, "{"),
                ("null", "contract_wait_timeout", 0, None),
                ("empty", "contract_wait_timeout", 0, "{}"),
                ("applied", "contract_wait_timeout", 1, '{"cascade_pending":true}'),
                ("other", None, 0, '{"cascade_pending":true}'),
            ])
        db.executemany(
            "INSERT INTO cascade_outbox(parent_task_id,state,created_at,result_json) "
            "VALUES (?,?,?,?)", [
                ("z", "replaying", 2, "{"),
                ("a", "pending", 2, "null"),
                ("b", "pending", 1, "{}"),
                ("c", "applied", 0, "{}"),
            ])
    return queue


def test_holds_match_legacy(legacy):
    with sqlite3.connect(legacy.db_path) as db:
        rows = db.execute(
            "SELECT task_id,status,error_info,dispatched_at,dispatch_target FROM tasks "
            "WHERE error_info LIKE '%\"codex_quota_hold\"%' ORDER BY created_at,task_id")
        expected = []
        for task_id, status, raw, at, target in rows:
            try:
                marker = json.loads(raw).get("codex_quota_hold")
            except ValueError:
                continue
            if isinstance(marker, dict):
                expected.append({"task_id": task_id, "status": status, "marker": marker,
                                 "dispatched_at": at, "dispatch_target": target})
    assert TaskQueue(legacy.db_path).codex_quota_holds() == expected


def test_cloud_matches_legacy_including_like_false_positives_and_ties(legacy):
    with sqlite3.connect(legacy.db_path) as db:
        db.row_factory = sqlite3.Row
        rows = legacy._task_rows(
            db, "WHERE quarantine_field='' AND context LIKE ? ESCAPE '\\' "
            "ORDER BY priority ASC, created_at ASC", ('%"cloud\\_%',))
        expected = [legacy._task_from_row(row) for row in rows]
    queue = TaskQueue(legacy.db_path)
    assert queue.list_tasks_with_context_key_prefix("cloud_") == expected
    assert [t.task_id for t in queue.list_tasks_with_context_key_prefix("note")] == ["value"]
    with sqlite3.connect(queue.db_path) as db:
        db.execute("UPDATE tasks SET quarantine_field='' WHERE task_id='quarantined'")
    with pytest.raises(MalformedStoredRow, match="quarantined"):
        queue.list_tasks_with_context_key_prefix("cloud_")


def test_pending_receipts_match_legacy(legacy):
    with sqlite3.connect(legacy.db_path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT task_id, canary_counterfactual FROM tokenomics_shadow_receipts "
            "WHERE canary_reason IN ('switch_off:pending_reresolve', "
            "'switch_on:pending_reresolve', 'switch_on:fresh_reresolved', "
            "'contract_wait_timeout') AND canary_applied=0")
        expected = []
        for row in rows:
            try:
                state = json.loads(row["canary_counterfactual"] or "null")
            except ValueError:
                continue
            if isinstance(state, dict) and (state.get("pending_reresolve") or state.get("cascade_pending")):
                expected.append(dict(row))
    assert TaskQueue(legacy.db_path).pending_rounds_cap_reresolutions() == expected


@pytest.mark.parametrize("include_replaying", [True, False])
def test_outbox_matches_legacy(legacy, include_replaying):
    with sqlite3.connect(legacy.db_path) as db:
        db.row_factory = sqlite3.Row
        clause = "state IN ('pending','replaying')" if include_replaying else "state='pending'"
        expected = [dict(r) for r in db.execute(
            f"SELECT * FROM cascade_outbox WHERE {clause} ORDER BY created_at ASC")]
    assert TaskQueue(legacy.db_path).outbox_pending(include_replaying) == expected


@pytest.mark.parametrize("method,args,index", QUERIES)
def test_indexed_plan_on_upgrade_and_reopen(legacy, method, args, index, monkeypatch):
    # Preserve bindings: expanding LIKE ? into a literal before EXPLAIN can
    # make a partial index appear usable when the real query cannot use it.
    plans = []

    class PlanConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            plans.extend(row[3] for row in super().execute("EXPLAIN QUERY PLAN " + sql, parameters))
            return super().execute(sql, parameters)

    def connect():
        db = sqlite3.connect(legacy.db_path, factory=PlanConnection)
        db.row_factory = sqlite3.Row
        return db

    for reopen in (False, True):
        queue = TaskQueue(legacy.db_path)
        if reopen:
            # The idle DB has many settled rows and few distinct states. With
            # statistics, SQLite can reject a full index on state or reason.
            with sqlite3.connect(queue.db_path) as db:
                ids = [(f"settled-{i}",) for i in range(100)]
                db.executemany(
                    "INSERT INTO cascade_outbox(parent_task_id,state,result_json) "
                    "VALUES (?,'applied','{}')", ids)
                db.executemany(
                    "INSERT INTO tokenomics_shadow_receipts(task_id,decision_source,"
                    "actual_execution_json,created_at,updated_at,canary_reason) "
                    "VALUES (?,'test','{}',0,0,'done')", ids)
                db.execute("ANALYZE")
        monkeypatch.setattr(queue, "_connect", connect)
        plans.clear()
        getattr(queue, method)(*args)
        assert any(index in step for step in plans), plans
        # SCAN ... USING INDEX is bounded for a partial index.
        assert all(index in step for step in plans if step.startswith("SCAN ")), plans


def test_direct_writes_immediately_change_both_task_indexes(tmp_path):
    queue = TaskQueue(str(tmp_path / "tasks.db"))
    with sqlite3.connect(queue.db_path) as db:
        db.execute("INSERT INTO tasks(task_id,task_type,description,created_at,receipt_id) "
                   "VALUES ('t','test','d',1,'fixture')")
    for version in (1, 2, None):
        marker = {"version": version}
        context = {f"cloud_{version}": True} if version else {}
        with sqlite3.connect(queue.db_path) as db:
            db.execute("UPDATE tasks SET error_info=?,context=? WHERE task_id='t'",
                       (json.dumps({"codex_quota_hold": marker}) if version else None,
                        json.dumps(context)))
        assert [r["marker"] for r in queue.codex_quota_holds()] == ([marker] if version else [])
        found = queue.list_tasks_with_context_key_prefix("cloud_")
        assert [t.context for t in found] == ([context] if version else [])
