"""#1311 — a new queue write in a dispatch helper needs an ownership check."""

import ast
import inspect
from pathlib import Path

import pytest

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


def _queue_parameters(fn):
    positional = fn.args.posonlyargs + fn.args.args
    return {arg.arg: i if i < len(positional) else None
            for i, arg in enumerate(positional + fn.args.kwonlyargs)
            if arg.annotation and ast.unparse(arg.annotation) in {"TaskQueue", "Optional[TaskQueue]"}}


def _bound_receivers(nodes, parameters):
    # A parameter is trusted only because we check every dispatch caller below.
    # Locals must originate at the claim. Reject even one unverified rebinding.
    bound = set(parameters)
    assignments = {target: node.value for node in nodes if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    unsafe = set()
    for node in nodes:
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Store):
            continue
        value = assignments.get(node)
        if value and ast.unparse(value) == "q().for_dispatch(task)":
            bound.add(node.id)
        elif not (isinstance(value, ast.Call) and ast.unparse(value.func) == f"{node.id}.advance_dispatch"
                  and value.args and ast.unparse(value.args[0]) == "task"):
            unsafe.add(node.id)
    return (bound - unsafe) | {"q().for_dispatch(task)", "_claim_queue(task)"}


def _passes_bound_queue(ref, call, parameters, bound):
    if not isinstance(call, ast.Call):
        return False
    args = call.args
    if ref is not call.func:
        # A callback passed through a thread or retry wrapper.
        if not args or args[0] is not ref or ast.unparse(call.func) not in {
            "asyncio.to_thread", "_retry_locked_dispatch_write", "retry_on_sqlite_lock",
        }:
            return False
        args = args[1:]
    keywords = {k.arg: k.value for k in call.keywords}
    for param, index in parameters.items():
        value = args[index] if index is not None and index < len(args) else keywords.get(param)
        if value is None or ast.unparse(value) not in bound:
            return False
    return True


def _unfenced(source):
    tree = ast.parse(source)
    functions = {n.name: n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # Only the worker loops own dequeued tasks. Exclude unrelated periodic
    # maintenance and scan both the normal and discussion deferrals.
    loop = functions["_dispatcher_loop"]
    loop.body = [n for n in ast.walk(loop) if isinstance(n, ast.For)
                 and ast.unparse(n.iter) in {"_workers", "_discuss_workers"}]
    assert len(loop.body) == 2
    parameters = {name: _queue_parameters(fn) for name, fn in functions.items()}
    pending = {"_dispatcher_loop", "_dispatch_task", "_recover_dispatch_exception", "_pool_gate_dispatch"}
    seen = set()
    errors = []
    while pending:
        name = pending.pop()
        if name in seen or name in _BOUNDARIES:
            continue
        seen.add(name)
        nodes = list(ast.walk(functions[name]))
        parents = {child: n for n in nodes for child in ast.iter_child_nodes(n)}
        bound = _bound_receivers(nodes, parameters[name])
        for node in nodes:
            if isinstance(node, ast.Name) and node.id in functions:
                pending.add(node.id)
                params = parameters[node.id]
                if (params and node.id not in _BOUNDARIES
                        and not _passes_bound_queue(node, parents[node], params, bound)):
                    errors.append((name, node.lineno, node.id))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and (node.func.id in {"_fail_if_active", "submit_result"}
                         or (node.func.id == "retry_on_sqlite_lock" and node.args
                             and ast.unparse(node.args[0]) == "q().submit_result"))):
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
            if name == "_dispatcher_loop" and method in {"dequeue", "dequeue_discuss_for_agent"}:
                continue  # creates the claim
            if name == "_record_orphaned_worker" and receiver == "queue or q()":
                receiver = "queue"  # dispatch callers must supply this optional argument
            if receiver not in bound:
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


@pytest.mark.parametrize("old,new,site,count", [
    ("q().for_dispatch(task).requeue", "q().requeue", "q().requeue", 4),
    ("_restore_task_wip, dq,", "_restore_task_wip, q(),", "_restore_task_wip", 1),
    ("_record_exit_response_telemetry, dq,", "_record_exit_response_telemetry, q(),",
     "_record_exit_response_telemetry", 1),
    ("        dq.require_active_dispatch()\n        logger.info",
     ("        queue = q()\n        queue.annotate_error_info(task.task_id, {})\n"
      "        dq.require_active_dispatch()\n        logger.info"),
     "queue.annotate_error_info", 1),
    ("_claim_spawned_child(task.task_id, _slot, proc, queue=dq)",
     "_claim_spawned_child(task.task_id, _slot, proc, queue=q())", "_claim_spawned_child", 2),
], ids=["deferrals", "restore", "exit-telemetry", "local-queue", "child-handoff"])
def test_dispatch_guard_rejects_unbound_queue(old, new, site, count):
    source = Path(server.__file__).read_text()
    assert source.count(old) == count
    # Mutate one call at a time so another site cannot mask a blind spot.
    start = 0
    for _ in range(count):
        offset = source.index(old, start)
        start = offset + len(old)
        mutated = source[:offset] + new + source[start:]
        line = source.count("\n", 0, offset) + 1 + new[:new.index(site)].count("\n")
        assert any(n == line and detail == site for _, n, detail in _unfenced(mutated)), (site, line)
