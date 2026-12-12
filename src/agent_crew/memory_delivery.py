"""Attempt-bound memory delivery observations; recall never implies adoption."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .memory_runtime import _scope_from_json


def render_predecessors(storage, project, predecessors, *, deadline):
    """Capture identities and rendered bytes together in one read snapshot."""
    records, identities = [], []
    path = Path(storage.path).resolve()
    stat = path.stat()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                                 timeout=max(0, deadline-time.monotonic()))) as db:
        db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
        db.execute("BEGIN")
        schema = db.execute("PRAGMA user_version").fetchone()[0]
        for predecessor in predecessors:
            if time.monotonic() >= deadline:
                raise TimeoutError()
            key = f"task:{predecessor}:decision"
            heads = storage._family_rows(db, key, layer="decision", project=project)
            if len(heads) != 1 or not heads[0][7]:
                continue
            row = heads[0]
            scope = _scope_from_json(row[4])
            if scope.task_id != predecessor or scope.fleet:
                continue
            value = json.loads(row[2])
            raw = json.dumps(value, sort_keys=True, ensure_ascii=False)
            identity = {"db_identity": [stat.st_dev, stat.st_ino, schema],
                        "layer": "decision", "logical_key": key,
                        "canonical_scope_json": row[4], "incarnation": row[7],
                        "revision": row[3],
                        "value_sha256": hashlib.sha256(raw.encode()).hexdigest()}
            records.append({"identity": identity, "value": value})
            identities.append(identity)
        rendered = json.dumps(records, sort_keys=True, ensure_ascii=False)
        if len(rendered.encode()) > 16000 or time.monotonic() >= deadline:
            raise TimeoutError("predecessor render budget")
    return "Predecessor decision evidence (as of dispatch):\n" + rendered, identities


def pending(nonce, transport, payload: bytes, identities, predecessors):
    return {"nonce": nonce, "transport": transport,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "identities": identities,
            "required_keys": [f"task:{p}:decision" for p in predecessors],
            "state": "pending", "adoption": None}


def prove_delivery(observation, pid, *, prompt_path=None, read_cmdline=None):
    """Unavailable/fast-exited processes and unsupported transports stay unknown."""
    proof = dict(observation)
    proof["state"] = "unknown"
    if not pid or not observation.get("nonce"):
        return proof
    expected = observation["payload_sha256"]
    try:
        if observation["transport"] == "argv":
            read = read_cmdline or (lambda pid: Path(f"/proc/{pid}/cmdline").read_bytes())
            delivered = any(hashlib.sha256(part).hexdigest() == expected
                            for part in read(pid).split(b"\0") if part)
        elif observation["transport"] == "stdin_file" and prompt_path:
            # Dispatch writes and fsyncs this file BEFORE handing it to spawn.
            delivered = hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest() == expected
        else:
            delivered = False
        if delivered:
            proof["state"] = "delivered"
    except OSError:
        pass
    return proof


def credit_result(queue, task_id, nonce):
    """Credit only the accepted nonce's delivered bytes, under the task DB lock."""
    if not nonce:
        return
    with closing(queue._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT context FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            return
        context = json.loads(row[0] or "{}")
        observation = context.get("memory_delivery") or {}
        if observation.get("nonce") != nonce or observation.get("state") != "delivered":
            return
        required = observation.get("required_keys") or []
        if not required:
            return
        present = set()
        for item in observation.get("identities", []):
            try:
                scope = _scope_from_json(item.get("canonical_scope_json", "{}"))
            except (TypeError, ValueError):
                continue
            if (scope.task_id and not scope.fleet and item.get("layer") == "decision"
                    and item.get("logical_key") == f"task:{scope.task_id}:decision"):
                present.add(item["logical_key"])
        recalled = all(key in present for key in required)
        observation["state"] = "result_received"
        # No semantic adoption is inferred from a completion or a turn count.
        observation["adoption"] = None
        context["memory_delivery"] = observation
        db.execute("UPDATE tasks SET context=? WHERE task_id=?", (json.dumps(context), task_id))
        db.execute("UPDATE task_attribution SET required_context_recalled=?, updated_at=? "
                   "WHERE task_id=?", (int(recalled), time.time(), task_id))
        queue._refresh_shadow_economics(db, task_id, time.time())
        db.commit()
