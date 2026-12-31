"""C1/C2 facts, as-of history and failure isolation."""

import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agent_crew import lineage_reader as reader
from agent_crew import lineage_shadow as shadow
from agent_crew.lineage_human_gate import LineageSiblingActiveError
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414
from tests.unit.test_issue_1081cr_lineage_admission import task
from tests.unit.test_issue_1092_lineage_rule import history, record
from tests.unit.test_issue_1549_refusal_log import client as client  # noqa: PLC0414


def facts(q, tid):
    with sqlite3.connect(q.db_path) as db:
        return [
            json.loads(x or "null")
            for x in db.execute(
                "SELECT admission,dispatch,finish,decision FROM lineage_facts WHERE task_id=?",
                (tid,),
            ).fetchone()
        ]


def answers(q):
    with sqlite3.connect(q.db_path) as db:
        return [
            json.loads(x)
            for (x,) in db.execute("SELECT answer FROM lineage_shadow ORDER BY rowid")
        ]


@pytest.fixture
def pending(q, monkeypatch):
    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "1")
    monkeypatch.setattr(shadow, "wake", lambda *args: None)
    return q


def test_16_restart_before_dispatch(pending):
    q = pending
    q.enqueue(task("first"))
    q = TaskQueue(q.db_path)
    with pytest.raises(LineageSiblingActiveError):
        q.enqueue(task("other", allow_parallel_implement=True))
    q.cancel("first")
    shadow.drain(q.db_path)
    a, b = answers(q)
    assert a["step"] == 0
    assert (b["code"], b["block"]) == ("sibling_active", "first")


def test_47_restart_once(pending):
    pending.enqueue(task("one", unrelated_prs=[42]))
    for _ in range(2):
        shadow.drain(TaskQueue(pending.db_path).db_path)
    (a,) = answers(pending)
    assert a["unrelated"] == [[42, "unknown"]]
    assert facts(pending, "one")[3]["build"] == "one"


def test_off_cancel_before_worker(q, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_LINEAGE_SHADOW", raising=False)
    q.enqueue(task("aborted"))
    q.cancel("aborted")
    shadow.drain(q.db_path)
    _admission, handoff, end, decision = facts(q, "aborted")
    assert handoff is None and end["started"] is False
    assert end["end"] and decision["step"] == 0
    assert answers(q) == []


def test_off_starts_no_worker_and_on_catches_up(q, monkeypatch):
    monkeypatch.delenv("AGENT_CREW_LINEAGE_SHADOW", raising=False)
    started = []
    monkeypatch.setattr(shadow, "drain", lambda *args: started.append(args))
    monkeypatch.setattr(shadow.threading.Thread, "start", lambda self: self.run())
    q.enqueue(task("quiet"))
    TaskQueue(q.db_path)
    assert started == [] and facts(q, "quiet")[3] is None
    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "1")
    TaskQueue(q.db_path)
    assert len(started) == 1


def test_death_names_missing(pending):
    q = pending
    q.enqueue(task("die"))
    q.dequeue(role="implementer")
    q.record_dispatch("die", agent="agy-claude", channel="api")
    assert q.force_fail("die", "silent")
    _, start, end, _ = facts(q, "die")
    assert start["family"] == "claude" and end["started"] and end["end"]
    assert {"head", "digest"} <= set(end["missing"])


def test_new_work_start_is_not_target(tmp_path):
    h = history(tmp_path)
    h.git.independent = lambda start, *_: start == "base"
    h.add(record("impl", 1))
    h.add(record("approved", 3, kind="review", verdict="approve"))
    r = record(
        "impl-1780-mac-split-cx",
        7,
        None,
        prev_task_id="approved",
        admission_head_sha="",
        worktree_base_sha="base",
    )
    assert h.ask(r).build == r["task_id"]
    h.add(record("active", 8, 100, admission_head_sha="base", status="pending"))
    r["created_at"] += 2
    r["context"].update(lineage_root_task_id="impl", prev_task_id=None)
    assert h.ask(r).code != "sibling_active"


def test_design_review_links_nothing(tmp_path):
    h = history(tmp_path)
    h.git.design_only = lambda *args: True
    h.add(record("plan", 1, 300, kind="review", verdict="approve"))
    h.add(record("first", 3, 100))
    r = record(
        "impl-athena1634p2-join-cx",
        7,
        None,
        prev_task_id="plan",
        lineage_root_task_id="first",
    )
    assert h.ask(r).build == "first"


def test_29_coordinator_script(pending, tmp_path, monkeypatch):
    import os

    inventory = tmp_path / "bot_inventory.json"
    bots = json.loads(inventory.read_text())
    bots["bots"][0]["session"] = "project-coordinator"
    inventory.write_text(json.dumps(bots))
    original = subprocess.check_output

    def panes(command, **kwargs):
        if command[0] == "tmux":
            return f"{os.getppid()} project-coordinator:0.0\n"
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", panes)
    token = shadow.wire.set({"pid": os.getpid()})
    try:
        pending.enqueue(task("script"))
    finally:
        shadow.wire.reset(token)
    proof = facts(pending, "script")[0]["proof"]
    assert proof["coordinator"] is True and proof["poster"] == "project-coordinator:0.0"
    assert shadow.poster("athena", os.getpid()) is None


def test_109_shadow_isolated(pending, monkeypatch):
    def fail(*args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(shadow, "evaluate", fail)
    assert pending.enqueue(task("safe")) == "safe"
    shadow.drain(pending.db_path)
    assert answers(pending)[0]["error"] == "RuntimeError"


def test_timeout_and_db_failure(pending, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(shadow, "TIMEOUT", 0.05)
    monkeypatch.setattr(shadow, "evaluate", lambda *args: release.wait(5))
    pending.enqueue(task("slow"))
    try:
        shadow.drain(pending.db_path)
        assert answers(pending)[0]["error"] == "timeout"
    finally:
        release.set()

    def busy(*args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(shadow, "evaluate", busy)
    pending.cancel("slow")
    assert pending.enqueue(task("locked")) == "locked"
    shadow.drain(pending.db_path)
    assert answers(pending)[1]["error"] == "OperationalError"


def test_two_projects(pending):
    first = task("first")
    pending.enqueue(first)
    second = task("second")
    second.project = "other"
    pending.enqueue(second)
    shadow.drain(pending.db_path)
    assert [a["build"] for a in answers(pending)] == ["first", "second"]


def test_legacy_branch_ownership(tmp_path):
    git = reader.Git(tmp_path)
    r = record("old", 3, status="failed", result_commit=None)
    at = int(r["created_at"])
    r["status_changed_at"] = at + 5
    git.read = lambda *args: f"{at + 2} only\n{at - 1} start".encode()
    assert shadow.derive(git, r, {}) == "only"
    assert shadow.derive(git, r, {"later": (at + 0.4, "work", None, None)}) is None
    assert shadow.derive(git, r, {"prior": (at - 10, "work", at + 1, "only")}) is None
    git.read = lambda *args: f"{at + 3} later\n{at + 2} only".encode()
    assert shadow.derive(git, r, {}) is None


def test_as_of_answer(pending):
    q = pending
    q.enqueue(task("base", pr_number=None))
    q.enqueue(task("next", allow_parallel_implement=True))
    q.submit_result("base", TaskResult("base", "completed", "ok", pr_number=1090))
    shadow.drain(q.db_path)
    assert answers(q)[1]["build"] == "next"


def test_git_and_report(pending, tmp_path, monkeypatch, capsys):
    from scripts.lineage_shadow_report import report

    repo = tmp_path / "checkout"
    repo.mkdir()
    monkeypatch.setattr(shadow, "checkout", lambda *args: repo)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/truhojunbot-tech/agent_crew.git")
    git(
        "-c",
        "user.email=test@example.com",
        "-c",
        "user.name=Test",
        "commit",
        "--allow-empty",
        "-m",
        "base",
    )
    base = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", base)
    pending.enqueue(task("git", pr_number=None))
    assert facts(pending, "git")[0]["proof"]["start"] == base
    pending.record_dispatch("git", channel="api", agent="codex")
    docs = repo / "docs" / "design"
    docs.mkdir(parents=True)
    (docs / "foo.md").write_text("design")
    git("add", ".")
    git(
        "-c",
        "user.email=test@example.com",
        "-c",
        "user.name=Test",
        "commit",
        "-m",
        "docs",
    )
    head = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/agent/1081cr-test", head)
    assert reader.Git(repo).design_only(head, base) is True
    pending.cancel("git")
    _, start, end, _ = facts(pending, "git")
    assert start["head"] == base and end["head"] == head
    assert start["digest"] and end["digest"] and start["digest"] != end["digest"]
    shadow.drain(pending.db_path)
    report(Path(pending.db_path), 0, time.time())
    out = capsys.readouterr().out
    assert "same 1" in out and "p95_seconds" in out


def test_http_refusal_from_wire(client, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from agent_crew.lineage_human_gate import LineageHumanGateError
    from tests.unit.test_issue_1549_refusal_log import records
    from tests.unit.test_issue_1549_refusal_log import task as payload

    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "1")
    monkeypatch.setattr(
        TaskQueue, "enqueue", Mock(side_effect=LineageHumanGateError("r", "unresolved"))
    )
    monkeypatch.setattr(shadow, "wake", lambda *args: None)
    body = payload(context={"issue": 1549, "risk_tier": 2, "pr_number": 1093})
    assert client.post("/tasks", json=body).status_code == 409
    path = tmp_path / "tasks.db"
    for _ in range(2):
        shadow.drain(path)
    with sqlite3.connect(path) as db:
        (row,) = db.execute("SELECT old, request FROM lineage_shadow").fetchall()
    assert json.loads(row[0]) == records(tmp_path)[0]
    assert json.loads(row[1])["request"] == body


def test_http_shadow_after_send(client, tmp_path, monkeypatch):
    from tests.unit.test_issue_1549_refusal_log import task as payload

    monkeypatch.setenv("AGENT_CREW_LINEAGE_SHADOW", "1")
    monkeypatch.setattr(shadow, "TIMEOUT", 0.1)
    release = threading.Event()
    started = threading.Event()

    def stall(*_):
        started.set()
        release.wait(10)
        raise RuntimeError

    monkeypatch.setattr(shadow, "evaluate", stall)
    try:
        began = time.monotonic()
        response = client.post("/tasks", json=payload(pr_number=None))
        assert response.status_code == 201, response.text
        assert response.json()["task_id"] == "impl-1549"
        assert time.monotonic() - began < 2
        assert started.wait(2)
        path = tmp_path / "tasks.db"
        shadow.drain(path)
        with sqlite3.connect(path) as db:
            (answer,) = db.execute("SELECT answer FROM lineage_shadow").fetchone()
        assert json.loads(answer)["error"] == "timeout"
    finally:
        release.set()


@pytest.mark.parametrize(
    "route,pane,automatic,coordinator",
    [
        pytest.param("cascade.integration", None, True, False, id="integration"),
        pytest.param("cascade.fallback", None, True, False, id="fallback"),
        pytest.param("cascade.fix", None, True, False, id="fix"),
        pytest.param("cascade.review", None, True, False, id="review"),
        pytest.param("cascade.test", None, True, False, id="test"),
        pytest.param("explicit", None, True, False, id="explicit"),
        pytest.param("receipt", None, True, False, id="receipt"),
        pytest.param("refused", None, True, False, id="refused"),
        pytest.param("stale", None, True, False, id="stored-history"),
        pytest.param("http.tasks", "project:0.1", False, False, id="27-worker"),
        pytest.param("http.tasks", "alfred:0.0", False, False, id="27-other"),
        pytest.param("http.tasks", "", False, False, id="27-no-pane"),
        pytest.param("http.tasks", "project:0.0", False, True, id="29-parent"),
        pytest.param("http.tasks", None, False, None, id="ss-failure"),
        pytest.param("http.tasks", "missing-map", False, None, id="map-failure"),
        pytest.param("retry.failed_task", None, False, None, id="retry"),
        pytest.param("saved", None, False, None, id="saved-refusal"),
    ],
)
def test_caller_evidence(
    pending, tmp_path, monkeypatch, route, pane, automatic, coordinator
):
    """One server origin must yield the same evidence in admission, history and the rule."""
    from agent_crew.cea.intent import CallerProvenance
    from agent_crew.queue import _CEA_SYSTEM_SUCCESSOR_PROVENANCE

    inventory = tmp_path / "bot_inventory.json"
    bots = json.loads(inventory.read_text())
    bots["bots"][0]["session"] = "project"
    bots["bots"][-1]["session"] = "alfred"
    inventory.write_text(json.dumps(bots))
    if pane == "missing-map":
        (tmp_path / "project_coordinators.json").unlink()
    original = subprocess.check_output
    read_text = Path.read_text

    def observe(command, **kwargs):
        if command[0] == "ss":
            if pane is None:
                raise OSError("unavailable")
            return b"pid=4321"
        if command[0] == "tmux":
            return f"4320 {pane}\n" if pane else ""
        return original(command, **kwargs)

    def ancestry(path, *args, **kwargs):
        if str(path) == "/proc/4321/stat":
            return "4321 (script) S 4320"
        if str(path) == "/proc/4320/stat":
            return "4320 (shell) S 1"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", observe)
    monkeypatch.setattr(Path, "read_text", ancestry)
    item = task(
        "origin",
        fix_round=1,
        authorizer="agent_crew",
        coordinator=True,
        failure_rca={"observed": "broken", "root_cause": "cause"},
    )
    q = pending
    h = history(tmp_path)
    for i in range(3):
        h.add(record(f"prior-{i}", 2 * i, pr=1090))
    at = record("now", 10)["created_at"]
    if route == "saved":
        from dataclasses import asdict

        from scripts.replay_lineage_rule import saved_request

        payload = dict(
            asdict(item), old="admitted", automatic=True, proof={"coordinator": True}
        )
        saved = saved_request({"command": json.dumps(payload)})
        answer = h.ask(dict(saved, created_at=at), stored=False)
        assert (
            answer.code == "not_authorized"
            and answer.missing == "origin: coordinator proof"
        )
        return
    if route == "http.tasks":
        pid = shadow.peer(
            {"client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8105)}
        )
        token = shadow.wire.set({"pid": pid})
        try:
            q.enqueue(item, ingress=route)
        finally:
            shadow.wire.reset(token)
    elif route == "explicit":
        q.enqueue(item, provenance=CallerProvenance.CASCADE)
    elif route == "receipt":
        auth = q.authorize_task(item, provenance=CallerProvenance.CASCADE)
        q.enqueue_with_receipt(item, auth.receipt)
    elif route == "refused":
        q.enqueue(task("other"))
        with pytest.raises(LineageSiblingActiveError):
            q.enqueue(
                item,
                ingress="cascade.integration",
                _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
            )
    else:
        ingress = "cascade.integration" if route == "stale" else route
        if ingress == "retry.failed_task":
            item.context["retry_of"] = "prior"
        q.enqueue(
            item,
            ingress=ingress,
            _successor_provenance=_CEA_SYSTEM_SUCCESSOR_PROVENANCE,
        )

    path = Path(q.db_path)
    if route == "refused":
        (spool,) = path.parent.glob(path.name + ".lineage-*")
        data = json.loads(spool.read_text())
    else:
        data = facts(q, "origin")[0]
        with sqlite3.connect(path) as db:
            (replay,) = reader.read_rows(db, time.time() + 1, ["origin"])
            assert replay["automatic"] is automatic
            if route == "stale":
                db.execute(
                    "UPDATE lineage_facts SET admission=json_set(admission,'$.automatic',json('false'))"
                )
                db.commit()
            later = dict(data, created_at=time.time() + 1, task_id="later")
            rows, _ = shadow.relevant(path, db, later)
            assert rows[0]["automatic"] is automatic
    assert data["automatic"] is automatic
    proof = data["proof"]
    assert proof["coordinator"] is coordinator
    assert proof["poster"] == (
        "crew" if automatic else pane if pane and coordinator is not None else "unknown"
    )
    if route != "refused":
        assert ("coordinator" in data["missing"]) == (coordinator is None)

    answer = h.ask(dict(data, created_at=at), stored=route != "refused")
    if automatic:
        assert answer.code == "round_needs:coordinator"
    elif coordinator:
        assert answer.step == 3
    else:
        assert answer.code == "not_authorized"
    assert answer.missing == (
        "origin: coordinator proof" if coordinator is None else ""
    )


def test_review_as_of(pending):
    pending.enqueue(task("rv", kind="review", reviewed_sha="a" * 40))
    pending.enqueue(task("next", pr_number=None))
    pending.submit_result(
        "rv",
        TaskResult(
            "rv",
            "completed",
            "no",
            verdict="request_changes",
            pr_number=1090,
            findings=["finding"],
        ),
    )
    shadow.drain(pending.db_path)
    (a,) = answers(pending)
    assert a["step"] == 0 and not a["code"]


def test_later_landing_ignored(pending):
    pending.enqueue(task("first"))
    pending.record_dispatch("first", agent="codex", channel="api")
    pending.submit_result(
        "first", TaskResult("first", "completed", "ok", pr_number=1090)
    )
    pending.enqueue(task("after"))
    data = facts(pending, "after")[0]
    data["landings"] = [[1090, data["created_at"] + 1]]
    answer, _ = shadow.evaluate(pending.db_path, data)
    assert "digest" in answer["missing"]


def test_dispatch_timeout_and_rollback(pending):
    q = pending
    q.enqueue(task("worker"))
    q.dequeue(role="implementer")
    q.record_dispatch("worker", channel="api", agent="codex")

    def abort(*args):
        raise RuntimeError("rollback")

    with pytest.raises(RuntimeError, match="rollback"):
        q.submit_result(
            "worker", TaskResult("worker", "timed_out", "late"), before_commit=abort
        )
    assert facts(q, "worker")[2] is None
    q.submit_result("worker", TaskResult("worker", "timed_out", "late"))
    end = facts(q, "worker")[2]
    assert end["status"] == "timed_out" and end["started"] and end["end"]


def test_legacy_saved_once(pending, monkeypatch):
    q = pending
    q.enqueue(task("old"))
    now = time.time()
    with sqlite3.connect(q.db_path) as db:
        db.execute("DELETE FROM lineage_facts")
        db.execute(
            "UPDATE tasks SET created_at=?,status='failed',dispatched_at=?,status_changed_at=?",
            (now - 100, now - 90, now - 50),
        )
    path = Path(q.db_path)
    monkeypatch.setattr(shadow, "derive", lambda *args: "a" * 40)
    assert shadow.backfill(path, "agent_crew") == (1, 1)
    monkeypatch.setattr(
        shadow, "derive", lambda *args: pytest.fail("repeated Git lookup")
    )
    assert shadow.backfill(path, "agent_crew") == (0, 0)
    with sqlite3.connect(path) as db:
        (row,) = reader.read_rows(db, time.time(), ["old"])
    assert row["result_commit"] == row["derived"] == "a" * 40


def test_shadow_report_counts(tmp_path, capsys):
    from scripts.lineage_shadow_report import report

    path = tmp_path / "tasks.db"
    with sqlite3.connect(path) as db:
        shadow.schema(db)
        for i, (old, code, missing) in enumerate(
            [
                ("admitted", "", ""),
                ("admitted", "round_needs:supersedes", ""),
                ("refused", "", ""),
                ("refused", "held", "old: digest"),
                ("refused", "error", ""),
                ("admitted", "out_of_range", ""),
            ]
        ):
            answer = {
                "code": code,
                "step": 0,
                "missing": missing,
                "block": "71",
                "unrelated": [[72, "poster"]],
            }
            if code == "error":
                answer = {"error": "timeout"}
            db.execute(
                "INSERT INTO lineage_shadow VALUES(?,?,?,?,?,?,?)",
                (str(i), i, f"t{i}", json.dumps(old), "{}", json.dumps(answer), i / 10),
            )
    report(path, 0, 5)
    result = capsys.readouterr().out
    for part in [
        "same 1",
        "compared 3",
        "newly_refused 1",
        "newly_admitted 1",
        "not_available 1",
        "questions 1",
        "unrelated 4",
        "errors 1",
        "t1 newly_refused",
        "t2 newly_admitted",
        "old: digest",
        "p95_seconds 0.4",
    ]:
        assert part in result
    assert "t5" not in result


def test_design_binding_cannot_replace_files(tmp_path):
    h = history(tmp_path)
    h.add(
        record(
            "named-design",
            1,
            300,
            kind="review",
            verdict="approve",
            design_binding="claimed",
        )
    )
    h.add(record("first", 3, 100))
    r = record(
        "next", 7, None, prev_task_id="named-design", lineage_root_task_id="first"
    )
    assert h.ask(r).missing == "named-design: reviewed files"
    h.records["named-design"]["design_only"] = False
    assert h.ask(r).code == "lineage_conflict"


def test_explicit_existing_branch_start(tmp_path, monkeypatch):
    def read(self, *args):
        if args[0] == "for-each-ref":
            return f"{'a' * 40} main\n{'b' * 40} feature\n".encode()
        return b""

    monkeypatch.setattr(reader.Git, "read", read)
    monkeypatch.setattr(shadow, "checkout", lambda *args: tmp_path)
    proof = shadow.envelope(tmp_path / "tasks.db", {"branch": "feature"}, "test")[
        "proof"
    ]
    assert proof["start"] == "b" * 40 and proof["tip"] == "a" * 40
    assert "head" not in proof
