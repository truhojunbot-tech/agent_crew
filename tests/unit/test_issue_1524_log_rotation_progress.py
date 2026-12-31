"""#1524: dispatch log progress and post-exit reads follow the open handle, not the path."""
import asyncio
import gc
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.protocol import TaskRequest
from agent_crew.queue import TaskQueue


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    """Never touch the real ~/.agent_crew; keep every test self-contained."""
    for key in list(os.environ):
        if key.startswith("AGENT_CREW_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AGENT_CREW_BASE", str(tmp_path))
    monkeypatch.setenv("AGENT_CREW_DISPATCHER", "1")
    monkeypatch.setenv("AGENT_CREW_WORKTREE_SYNC_DISABLED", "1")
    monkeypatch.setenv("AGENT_CREW_CONTEXT_PACK", "0")
    monkeypatch.setenv("AGENT_CREW_LOG_MAX_MB", "1")
    monkeypatch.setattr(server, "_HEARTBEAT_INTERVAL_S", 0.02)
    monkeypatch.setattr(server, "_stash_dirty_worktree", lambda *a, **k: "")


def _write_fake_claude(bin_dir: Path, body: str) -> Path:
    binary = bin_dir / "claude"
    binary.write_text(f"#!{sys.executable}\n{body}\n")
    binary.chmod(0o755)
    return binary


def _make_app(tmp_path: Path, monkeypatch, port: int, *,
              idle_timeout_s: float = 0.35,
              bin_dir: Path | None = None,
              preseed_bytes: int = 0,
              extra_worktrees: int = 0):
    wt = tmp_path / "wt0"
    wt.mkdir(exist_ok=True)
    wts = [wt]
    for idx in range(1, extra_worktrees + 1):
        sub = tmp_path / f"wt{idx}"
        sub.mkdir(exist_ok=True)
        wts.append(sub)
    if bin_dir is not None:
        monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("AGENT_CREW_DISPATCH_IDLE_TIMEOUT", str(idle_timeout_s))
    db = str(tmp_path / "tasks.db")
    log_path = tmp_path / "dispatch_implementer.log"
    if preseed_bytes:
        log_path.write_bytes(b"p" * preseed_bytes)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "role_agents": {"implementer": "claude", "reviewer": "codex", "tester": "script"},
        "worktrees": {"claude": str(wt)},
    }))
    monkeypatch.setattr(server, "_format_task_message", lambda task, *a, **k: task.task_id)
    app = server.create_app(
        db_path=db, state_path=str(state), pane_map={}, project="demo1524",
        port=port, watchdog_disabled=True, anomaly_disabled=True,
    )
    return app, TaskQueue(db), log_path, wts


def _enqueue_and_claim(queue: TaskQueue, task_id: str, *, context: dict | None = None):
    queue.enqueue(TaskRequest(
        task_id=task_id, task_type="implement", description=task_id,
        branch="main", project="demo1524", context=context or {},
    ))
    task = queue.dequeue(role="implementer")
    assert task is not None and task.task_id == task_id
    return task


def _record_heartbeats(monkeypatch):
    events: list[tuple[str, str, float]] = []
    real_hb = TaskQueue.record_heartbeat

    def spy(self, task_id, *, source, ts=None):
        events.append((task_id, source, time.monotonic()))
        return real_hb(self, task_id, source=source, ts=ts)

    monkeypatch.setattr(TaskQueue, "record_heartbeat", spy)
    return events


def _capture_tails(monkeypatch):
    tails: dict[str, str] = {}
    real_tel = server._record_exit_response_telemetry

    def spy(queue, task_id, agent, task_log_tail, *, project=""):
        tails[task_id] = task_log_tail
        return real_tel(queue, task_id, agent, task_log_tail, project=project)

    monkeypatch.setattr(server, "_record_exit_response_telemetry", spy)
    return tails


def _open_fds() -> set[int]:
    return {int(name) for name in os.listdir("/proc/self/fd") if name.isdigit()}


def _dispatch_log_fds(log_prefix: str) -> list[str]:
    matched = []
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue
        if log_prefix in target:
            matched.append(target)
    return matched


def test_1_rotation_by_other_row_teardown_keeps_heartbeat_and_row_alive(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(1) Rotation by another row's teardown while child keeps writing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "row1.started"
    rotated_flag = tmp_path / "rotated.done"
    db_path = str(tmp_path / "tasks.db")
    _write_fake_claude(bin_dir, f"""
import json, sqlite3, sys, time
from pathlib import Path
task_id = sys.stdin.read().strip()
if task_id == "row-rotator":
    print("rotator done", flush=True)
    with sqlite3.connect({db_path!r}) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
    sys.exit(0)
Path({str(started)!r}).write_text("up")
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-case1"}}), flush=True)
deadline = time.monotonic() + 3.0
while not Path({str(rotated_flag)!r}).exists() and time.monotonic() < deadline:
    print("pre-rotation-tick", flush=True)
    time.sleep(0.05)
# Keep writing past 2x idle_timeout_s after rotation.
for i in range(12):
    print(f"post-rotation-tick-{{i}}", flush=True)
    time.sleep(0.06)
print("compacting conversation", flush=True)
print(json.dumps({{
    "type": "result", "subtype": "success",
    "usage": {{"input_tokens": 11, "output_tokens": 22}},
}}), flush=True)
with sqlite3.connect({db_path!r}) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
""")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=0.30, bin_dir=bin_dir, preseed_bytes=1024 * 1024 + 64,
        extra_worktrees=1,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    tails = _capture_tails(monkeypatch)
    t1 = _enqueue_and_claim(queue, "row-live", context={"dispatch_timeout_s": 5})
    t2 = _enqueue_and_claim(queue, "row-rotator", context={"dispatch_timeout_s": 5})
    rotated_at = {}

    async def run():
        live_coro = asyncio.create_task(
            app.state.dispatch_task(t1, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.02)
        await app.state.dispatch_task(t2, "implementer", dispatch_worktree=str(wts[1]))
        rotated_at["ts"] = time.monotonic()
        rotated_flag.write_text("1")
        await live_coro

    with TestClient(app):
        asyncio.run(run())

    assert (tmp_path / "dispatch_implementer.log.1").exists(), "row-rotator teardown must rotate log"
    assert queue.get_task("row-live").status == "completed"
    post_rot_hbs = [
        ts for tid, src, ts in heartbeats
        if tid == "row-live" and src == "output_progress" and ts > rotated_at["ts"]
    ]
    assert len(post_rot_hbs) >= 3, f"expected heartbeats after rotation, got {post_rot_hbs}"
    assert "post-rotation-tick-11" in tails.get("row-live", "")
    assert "sess-case1" in tails.get("row-live", "")
    attr = queue.get_attribution("row-live")
    assert attr["output_tokens"] == 22
    with sqlite3.connect(str(tmp_path / "tasks.db")) as conn:
        sess_rows = [
            r[0] for r in conn.execute(
                "SELECT provider_session_id FROM context_state WHERE provider_session_id IS NOT NULL"
            )
        ]
    assert "sess-case1" in sess_rows
    events = [
        json.loads(line)
        for line in (tmp_path / "context_events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(
        ev.get("event_type") == "context_compacted" and ev.get("task_id") == "row-live"
        for ev in events
    )


def test_2_three_rows_on_one_log_survive_rotation_with_own_tails(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(2) Three rows on one log, one rotation: all three continue and keep own tails."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    rotated_flag = tmp_path / "rotated.done"
    db_path = str(tmp_path / "tasks.db")
    _write_fake_claude(bin_dir, f"""
import json, sqlite3, sys, time
from pathlib import Path
task_id = sys.stdin.read().strip()
if task_id == "row-rotator":
    print("rotator-end", flush=True)
    with sqlite3.connect({db_path!r}) as conn:
        conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
    sys.exit(0)
(Path({str(tmp_path)!r}) / f"{{task_id}}.up").write_text("1")
deadline = time.monotonic() + 3.0
while not Path({str(rotated_flag)!r}).exists() and time.monotonic() < deadline:
    print(f"{{task_id}}:pre", flush=True)
    time.sleep(0.05)
for i in range(10):
    print(f"{{task_id}}:post:{{i}}", flush=True)
    time.sleep(0.06)
with sqlite3.connect({db_path!r}) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
""")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=0.30, bin_dir=bin_dir, preseed_bytes=1024 * 1024 + 64,
        extra_worktrees=3,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    tails = _capture_tails(monkeypatch)
    ids = ["row-1", "row-2", "row-3"]
    tasks = [_enqueue_and_claim(queue, tid, context={"dispatch_timeout_s": 5}) for tid in ids]
    rot_task = _enqueue_and_claim(queue, "row-rotator", context={"dispatch_timeout_s": 5})
    rotated_at = {}

    async def run():
        coros = [
            asyncio.create_task(
                app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[i]))
            )
            for i, task in enumerate(tasks)
        ]
        while not all((tmp_path / f"{tid}.up").exists() for tid in ids):
            await asyncio.sleep(0.02)
        await app.state.dispatch_task(rot_task, "implementer", dispatch_worktree=str(wts[3]))
        rotated_at["ts"] = time.monotonic()
        rotated_flag.write_text("1")
        await asyncio.gather(*coros)

    with TestClient(app):
        asyncio.run(run())

    assert (tmp_path / "dispatch_implementer.log.1").exists()
    for tid in ids:
        assert queue.get_task(tid).status == "completed", f"{tid} died after rotation"
        post_hbs = [
            ts for t, src, ts in heartbeats
            if t == tid and src == "output_progress" and ts > rotated_at["ts"]
        ]
        assert len(post_hbs) >= 2, f"{tid} lost heartbeats after rotation"
        assert f"{tid}:post:9" in tails.get(tid, ""), f"{tid} missing own post-rotation tail"


def test_3_silent_row_still_hits_idle_limit_across_rotation(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(3) Silent before and after rotation: ends at idle limit; rotation is not output."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "silent.up"
    _write_fake_claude(bin_dir, f"""
import sys, time
from pathlib import Path
Path({str(started)!r}).write_text("1")
time.sleep(10)
""")
    idle_s = 0.35
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=idle_s, bin_dir=bin_dir, preseed_bytes=1024 * 1024 + 64,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    task = _enqueue_and_claim(queue, "row-silent", context={"dispatch_timeout_s": 5})

    async def run():
        t0 = time.monotonic()
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.10)
        # Rotate log and grow the NEW file well past old offset to verify isolation.
        server._rotate_log_if_oversized(str(log_path), max_mb=1)
        log_path.write_bytes(b"other-row-output\n" * 100_000)
        await coro
        return time.monotonic() - t0

    with TestClient(app):
        elapsed = asyncio.run(run())

    row = queue.get_task("row-silent")
    assert row.status == "timed_out"
    assert row.error_info["reason"] == "dispatcher_idle_timeout"
    assert not [
        h for h in heartbeats if h[0] == "row-silent" and h[1] == "output_progress"
    ], "rotation must not count as output progress"
    assert elapsed < 1.5, f"silent row lingered {elapsed:.2f}s instead of ending at idle limit"


@pytest.mark.parametrize("exceeds_start_offset", [False, True])
def test_4_inplace_truncation_resets_offset_and_reads_tail_from_zero(
    tmp_path, monkeypatch, unused_tcp_port, exceeds_start_offset,
):
    """(4) Truncated in place, then child writes on: progress, offset reset, tail from 0."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    phase1 = tmp_path / "phase1.done"
    truncated = tmp_path / "truncated.done"
    db_path = str(tmp_path / "tasks.db")
    pad_lines = 30 if exceeds_start_offset else 0
    _write_fake_claude(bin_dir, f"""
import json, sqlite3, sys, time
from pathlib import Path
task_id = sys.stdin.read().strip()
print("before-trunc-line", flush=True)
Path({str(phase1)!r}).write_text("1")
deadline = time.monotonic() + 3.0
while not Path({str(truncated)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.02)
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-after-trunc"}}), flush=True)
print("AFTER_TRUNC_BYTE_ZERO", flush=True)
for i in range(8):
    print("pad-" + ("x" * {40 if exceeds_start_offset else 4}) + f"-{{i}}", flush=True)
    time.sleep(0.06)
for j in range({pad_lines}):
    print("extra-pad-" + ("y" * 40) + f"-{{j}}", flush=True)
print(json.dumps({{
    "type": "result", "subtype": "success",
    "usage": {{"input_tokens": 5, "output_tokens": 33}},
}}), flush=True)
with sqlite3.connect({db_path!r}) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
""")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=0.30, bin_dir=bin_dir, preseed_bytes=600,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    tails = _capture_tails(monkeypatch)
    task = _enqueue_and_claim(queue, "row-trunc", context={"dispatch_timeout_s": 5})

    async def run():
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not phase1.exists():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.06)
        os.truncate(str(log_path), 0)
        # Let one heartbeat poll observe the truncation before child resumes.
        await asyncio.sleep(0.06)
        truncated.write_text("1")
        await coro

    with TestClient(app):
        asyncio.run(run())

    assert queue.get_task("row-trunc").status == "completed"
    row_hbs = [h for h in heartbeats if h[0] == "row-trunc" and h[1] == "output_progress"]
    assert len(row_hbs) >= 4
    tail = tails.get("row-trunc", "")
    assert "AFTER_TRUNC_BYTE_ZERO" in tail, f"tail missed byte-0 output after truncate: {tail!r}"
    assert "sess-after-trunc" in tail
    assert queue.get_attribution("row-trunc")["output_tokens"] == 33


def test_5_inplace_truncation_then_silent_ends_one_idle_limit_after_truncation(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(5) Truncated in place and then silent: ends one idle limit after truncation."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "silent_trunc.up"
    _write_fake_claude(bin_dir, f"""
import time
from pathlib import Path
Path({str(started)!r}).write_text("1")
time.sleep(10)
""")
    idle_s = 0.30
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=idle_s, bin_dir=bin_dir, preseed_bytes=500,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    task = _enqueue_and_claim(queue, "row-trunc-silent", context={"dispatch_timeout_s": 4})
    marks = {}

    async def run():
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.14)
        os.truncate(str(log_path), 0)
        marks["truncated_at"] = time.monotonic()
        await coro
        marks["ended_at"] = time.monotonic()

    with TestClient(app):
        asyncio.run(run())

    row = queue.get_task("row-trunc-silent")
    assert row.status == "timed_out"
    assert row.error_info["reason"] == "dispatcher_idle_timeout"
    row_hbs = [h for h in heartbeats if h[0] == "row-trunc-silent" and h[1] == "output_progress"]
    assert len(row_hbs) == 1, f"truncation must fire progress once then reset offset, got {len(row_hbs)}"
    after_trunc = marks["ended_at"] - marks["truncated_at"]
    assert after_trunc >= idle_s * 0.85, f"ended too early ({after_trunc:.3f}s) — truncation did not count as progress"
    assert after_trunc < idle_s * 2.5, f"ended too late ({after_trunc:.3f}s) — offset not reset after truncation"


def test_6_multiple_rotations_to_dot3_and_unlinked_keeps_progress_and_tail(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(6) Two+ rotations in one run; child's file shifted to .3 and unlinked."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "multi.up"
    unlinked_flag = tmp_path / "unlinked.done"
    db_path = str(tmp_path / "tasks.db")
    _write_fake_claude(bin_dir, f"""
import json, sqlite3, sys, time
from pathlib import Path
task_id = sys.stdin.read().strip()
print("BEFORE_ROTATIONS", flush=True)
Path({str(started)!r}).write_text("1")
deadline = time.monotonic() + 4.0
tick = 0
while not Path({str(unlinked_flag)!r}).exists() and time.monotonic() < deadline:
    print(f"during-rotations-{{tick}}", flush=True)
    tick += 1
    time.sleep(0.05)
for i in range(10):
    print(f"after-unlink-{{i}}", flush=True)
    time.sleep(0.05)
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-unlinked"}}), flush=True)
print(json.dumps({{
    "type": "result", "subtype": "success",
    "usage": {{"input_tokens": 7, "output_tokens": 44}},
}}), flush=True)
with sqlite3.connect({db_path!r}) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
""")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=0.30, bin_dir=bin_dir, preseed_bytes=1024 * 1024 + 64,
    )
    heartbeats = _record_heartbeats(monkeypatch)
    tails = _capture_tails(monkeypatch)
    task = _enqueue_and_claim(queue, "row-unlinked", context={"dispatch_timeout_s": 6})
    unlinked_at = {}

    async def run():
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.01)
        orig_ino = os.stat(str(log_path)).st_ino
        # 4 rotations with keep=3: orig -> .1 -> .2 -> .3 -> unlinked!
        for n in range(4):
            if n > 0:
                log_path.write_bytes(b"r" * (1024 * 1024 + 64))
            server._rotate_log_if_oversized(str(log_path), max_mb=1, keep=3)
            await asyncio.sleep(0.05)
        surviving_inos = {
            os.stat(str(p)).st_ino
            for p in [log_path, *(Path(f"{log_path}.{i}") for i in (1, 2, 3))]
            if p.exists()
        }
        assert orig_ino not in surviving_inos, "original log inode must be unlinked after 4 rotations"
        unlinked_at["ts"] = time.monotonic()
        unlinked_flag.write_text("1")
        await coro

    with TestClient(app):
        asyncio.run(run())

    assert queue.get_task("row-unlinked").status == "completed"
    post_hbs = [
        ts for tid, src, ts in heartbeats
        if tid == "row-unlinked" and src == "output_progress" and ts > unlinked_at["ts"]
    ]
    assert len(post_hbs) >= 3
    tail = tails.get("row-unlinked", "")
    assert "BEFORE_ROTATIONS" in tail
    assert "after-unlink-9" in tail
    assert "sess-unlinked" in tail
    assert queue.get_attribution("row-unlinked")["output_tokens"] == 44


def test_7a_provider_failure_after_rotation_is_recognised(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(7a) Rate limit printed by the child after rotation is still recognised."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "rl.up"
    rotated_flag = tmp_path / "rl.rot"
    _write_fake_claude(bin_dir, f"""
import json, sys, time
from pathlib import Path
Path({str(started)!r}).write_text("1")
deadline = time.monotonic() + 3.0
while not Path({str(rotated_flag)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.02)
print(json.dumps({{"type": "result", "is_error": True, "api_error_status": 429}}), flush=True)
sys.exit(1)
""")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=2.0, bin_dir=bin_dir, preseed_bytes=1024 * 1024 + 64,
    )
    task = _enqueue_and_claim(queue, "row-rl-own", context={"dispatch_timeout_s": 5})

    async def run():
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.01)
        server._rotate_log_if_oversized(str(log_path), max_mb=1)
        # New path exists and is empty / unrelated.
        log_path.write_text("clean new file\n")
        rotated_flag.write_text("1")
        await coro

    with TestClient(app):
        asyncio.run(run())

    row = queue.get_task("row-rl-own")
    assert row.error_info.get("provider_code") == "http_429", f"missed rate limit: {row.error_info}"
    assert row.error_info.get("kind") == "transient"
    assert row.status == "pending"  # transient 429 requeued on attempt 1


def test_7b_provider_failure_in_new_file_not_attributed_to_old_row(
    tmp_path, monkeypatch, unused_tcp_port,
):
    """(7b) Rate limit printed by another row in the new file is not taken for this row."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / "clean.up"
    rotated_flag = tmp_path / "clean.rot"
    _write_fake_claude(bin_dir, f"""
import sys, time
from pathlib import Path
Path({str(started)!r}).write_text("1")
deadline = time.monotonic() + 3.0
while not Path({str(rotated_flag)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.02)
print("ordinary non-zero exit without rate limit", flush=True)
sys.exit(1)
""")
    # Small initial log (< 100 bytes), rotated explicitly, so the new file easily outgrows start offset.
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=2.0, bin_dir=bin_dir, preseed_bytes=0,
    )
    task = _enqueue_and_claim(queue, "row-rl-other", context={"dispatch_timeout_s": 5})

    async def run():
        coro = asyncio.create_task(
            app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        )
        while not started.exists():
            await asyncio.sleep(0.01)
        os.rename(str(log_path), f"{log_path}.1")
        # Another row writes a 429 well past row-rl-other's start offset into the NEW file.
        rate_limit_line = json.dumps({"type": "result", "is_error": True, "api_error_status": 429})
        log_path.write_text(("padding-from-other-row\n" * 40) + rate_limit_line + "\n")
        rotated_flag.write_text("1")
        await coro

    with TestClient(app):
        asyncio.run(run())

    row = queue.get_task("row-rl-other")
    assert row.status == "failed", f"should fail as exit_1, not requeue on other row's 429: {row}"
    assert row.error_info.get("reason") == "exit_1"
    assert "provider_code" not in row.error_info, f"borrowed other row's failure: {row.error_info}"


@pytest.mark.parametrize("block_mode", ["directory", "write_only"])
def test_8a_unopenable_log_fails_without_fd_leak(
    tmp_path, monkeypatch, unused_tcp_port, block_mode,
):
    """(8a) When the log handle cannot be opened, row fails as today with no fd leak."""
    if block_mode == "write_only" and os.geteuid() == 0:
        pytest.skip("root bypasses chmod 0o200 read restriction")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_fake_claude(bin_dir, "print('unreachable')")
    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=1.0, bin_dir=bin_dir,
    )
    if block_mode == "directory":
        log_path.mkdir()
    else:
        log_path.write_bytes(b"")
        log_path.chmod(0o200)
    task = _enqueue_and_claim(queue, f"row-badlog-{block_mode}", context={"dispatch_timeout_s": 5})

    async def run():
        gc.collect()
        before = _open_fds()
        await app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        gc.collect()
        after = _open_fds()
        return before, after

    try:
        with TestClient(app):
            before, after = asyncio.run(run())
    finally:
        if block_mode == "write_only" and log_path.exists():
            log_path.chmod(0o600)

    row = queue.get_task(f"row-badlog-{block_mode}")
    assert row.status == "failed"
    assert row.error_info.get("reason") == "dispatcher_exception"
    assert _dispatch_log_fds(str(log_path)) == []
    assert len(after) <= len(before), f"fd leak: before={len(before)} after={len(after)}"


@pytest.mark.parametrize("outcome", ["normal", "timeout", "cancel", "failed_spawn"])
def test_8b_no_fd_leak_across_exit_paths(
    tmp_path, monkeypatch, unused_tcp_port, outcome,
):
    """(8b) No handle is left open after normal end, timeout, cancel, or failed spawn."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    started = tmp_path / f"{outcome}.up"
    db_path = str(tmp_path / "tasks.db")
    if outcome == "normal":
        _write_fake_claude(bin_dir, f"""
import sqlite3, sys
task_id = sys.stdin.read().strip()
print("normal ok", flush=True)
with sqlite3.connect({db_path!r}) as conn:
    conn.execute("UPDATE tasks SET status='completed' WHERE task_id=?", (task_id,))
""")
    elif outcome in ("timeout", "cancel"):
        _write_fake_claude(bin_dir, f"""
import time
from pathlib import Path
Path({str(started)!r}).write_text("1")
time.sleep(10)
""")
    elif outcome == "failed_spawn":
        # Non-existent interpreter makes create_subprocess_exec raise FileNotFoundError
        # AFTER the dispatch log handles are opened, while leaving git on PATH.
        bad_claude = bin_dir / "claude"
        bad_claude.write_text("#!/nonexistent/no-such-interpreter\n")
        bad_claude.chmod(0o755)

    app, queue, log_path, wts = _make_app(
        tmp_path, monkeypatch, unused_tcp_port,
        idle_timeout_s=0.20 if outcome == "timeout" else 2.0,
        bin_dir=bin_dir,
    )

    # Warm up one quick queue/log interaction so one-time globals don't skew fd counts.
    task_id = f"row-fd-{outcome}"
    task = _enqueue_and_claim(queue, task_id, context={"dispatch_timeout_s": 5})

    async def run(client: TestClient):
        gc.collect()
        before = _open_fds()
        if outcome == "cancel":
            coro = asyncio.create_task(
                app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
            )
            while not started.exists():
                await asyncio.sleep(0.01)
            resp = client.delete(f"/tasks/{task_id}")
            assert resp.status_code == 200
            await coro
        else:
            await app.state.dispatch_task(task, "implementer", dispatch_worktree=str(wts[0]))
        gc.collect()
        after = _open_fds()
        return before, after

    with TestClient(app) as client:
        before, after = asyncio.run(run(client))

    row = queue.get_task(task_id)
    if outcome == "normal":
        assert row.status == "completed"
    elif outcome == "timeout":
        assert row.status == "timed_out"
    elif outcome == "cancel":
        assert row.status == "cancelled"
    elif outcome == "failed_spawn":
        assert row.status == "failed"
    assert _dispatch_log_fds(str(log_path)) == [], "dispatch log fd leaked"
    assert len(after) <= len(before), f"fd leak on {outcome}: before={len(before)} after={len(after)}"
