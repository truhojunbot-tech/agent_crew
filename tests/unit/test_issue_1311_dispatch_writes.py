"""#1311 — a new queue write in a dispatch helper needs an ownership check."""

import ast
import inspect
from pathlib import Path

from agent_crew import server
from agent_crew.queue import TaskQueue


# Follow local helpers, including functions passed to thread and retry wrappers.
# These boundaries run after a successful decision, or in a separate scheduler.
_BOUNDARIES = {
    "_coordinator_notice", "_lineage_end_notice", "_cascade_completed_duplicate_survivor",
    "notify_lineage_end", "coordinator_notice_once",
    "_auto_enqueue_fix", "_stop_worker_for_ended_task", "submit_result",
}
_READS = {
    "get_task", "get_task_status", "get_task_context", "get_attribution", "list_tasks",
    "peek_context_last_task_id", "peek_context_provider_session_id", "task_lineage_root_id",
    "task_receipt_id", "standing_request_changes_review", "cea_admitted_test_scope",
    "count_pool_grant_uses", "for_dispatch", "advance_dispatch", "require_active_dispatch",
}
# Methods delegating the transaction to another queue method.
_TRANSACTIONS = {
    "enqueue": ("authorize_task", "_refuse_admission", "enqueue_with_receipt"),
    "cancel": ("cancel_with_binding",),
    "suppress_review_atomically": ("submit_result",),
}


def _unfenced(source):
    tree = ast.parse(source)
    functions = {n.name: n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    pending = {"_dispatch_task", "_recover_dispatch_exception", "_pool_gate_dispatch"}
    seen = set()
    errors = []
    while pending:
        name = pending.pop()
        if name in seen or name in _BOUNDARIES:
            continue
        seen.add(name)
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Name) and node.id in functions:
                pending.add(node.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if (node.func.id in {"_fail_if_active", "submit_result"}
                        or (node.func.id == "retry_on_sqlite_lock" and node.args
                            and ast.unparse(node.args[0]) == "q().submit_result")):
                    keys = {k.arg for k in node.keywords}
                    if not {"expected_dispatch", "expected_claim_generation"} <= keys:
                        errors.append((name, node.lineno, node.func.id))
            if not isinstance(node, ast.Attribute):
                continue
            method = node.attr
            if method in {"execute", "executescript", "executemany"}:
                errors.append((name, node.lineno, method))
            receiver = ast.unparse(node.value)
            if method == "cancel" and receiver in {"wait_task", "input_task", "timer"}:
                continue
            if method in _READS or not callable(getattr(TaskQueue, method, None)):
                continue
            if name == "_fail_if_active" and method == "submit_result":
                continue  # explicit expected_dispatch and generation checked below
            if receiver not in {"dq", "_claim_queue(task)", "queue", "queue or q()"}:
                errors.append((name, node.lineno, receiver + "." + method))
                continue
            if method == "record_heartbeat":
                sql = inspect.getsource(TaskQueue.record_heartbeat)
                assert all(field in sql for field in (
                    "status='in_progress'", "claim_generation", "dispatch_attempt", "dispatch_target"))
                continue
            for writer in _TRANSACTIONS.get(method, (method,)):
                if "self._check_dispatch_on(conn" not in inspect.getsource(getattr(TaskQueue, writer)):
                    errors.append((name, node.lineno, writer))
    return errors


def test_dispatch_write_inventory():
    source = Path(server.__file__).read_text()
    errors = _unfenced(source)
    assert not errors, repr(errors)
    # Prove the guard sees a new helper reached through a retry callback.
    mutation = source.replace("        dq.require_active_dispatch()", """
        def unsafe():
            return q().annotate_error_info
        unsafe()
        dq.require_active_dispatch()""", 1)
    assert any(site.endswith(".annotate_error_info") for _, _, site in _unfenced(mutation))
