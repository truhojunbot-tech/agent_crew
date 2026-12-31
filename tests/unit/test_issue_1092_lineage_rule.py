"""Executable cases from parts A and B of docs/design/1092-lineage-rule.md."""

import json
import os
import random
import sqlite3
import subprocess
import sys
from dataclasses import replace
from itertools import product
from time import perf_counter

import pytest

from agent_crew.lineage import (
    Design,
    Facts,
    Landing,
    Request,
    Row,
    Signature,
    decide,
    digest,
)
from scripts import replay_lineage_rule as reader

D = Design("d", "hash", "hash", "a", "b", issue=9)
Q = Request("next", repo="repo", issue=9, pr=100, risk=2, coordinator=True, family="c", finding="why")
T = replace(Q, pr=None, names=(100,), design=D)
F = Facts(100, head="h", base="tip", exists=(100, 200, 300))


def work(n=0, **kw):
    return replace(
        Row(
            f"w{n}",
            "B",
            repo="repo",
            pr=100,
            at=n + 1,
            end=n + 2,
            step=n,
            head="h",
            changed=True,
            family="ab"[n % 2],
        ),
        **kw,
    )


def review(verdict="approve", **kw):
    return replace(work(id="rv", kind="review", verdict=verdict, at=20, end=21, changed=False), **kw)


def check(rows, expected, q=Q, **kw):
    a = decide(q, rows, replace(F, **kw))
    if isinstance(expected, str):
        assert a.code == expected and a.block and a.action and a.actor and a.step is None, a
    else:
        assert a.step == expected and not a.code, a
    return a


def test_1_new_issue_work():
    for rows in ([], [work()], [work(2)]):
        check(rows, 0, replace(Q, pr=None), landings=(Landing(100, 30),) if rows == [work(2)] else ())


@pytest.mark.parametrize("closed", [False, True])
def test_5_stacked_pr(closed):
    other = work(6, pr=200, head="h")
    assert check([other], 0, Q, open_pr=not closed).build == Q.id


def test_100_copied_commits(tmp_path):
    h = history(tmp_path)
    h.add(record("original", 1, pr=200))
    h.add(record("copy", 4, pr=100, admission_head_sha="original", pr_title="same"))
    assert h.rows["copy"].build != h.rows["original"].build


def test_14_quoted_finding():
    check([work(6, pr=200)], 0, replace(Q, finding="supersedes #200"))


def test_15_pr_fields_and_inherited_root():
    rows = [work(), work(4, build="other", id="root", pr=200)]
    check(rows, "lineage_conflict", replace(Q, other_pr=200))
    assert check(rows, 1, replace(Q, root="root")).build == "B"


def test_31_shared_design():
    rows = [review(kind="design")]
    for task in ("first", "second"):
        assert check(rows, 0, replace(Q, id=task, pr=None, prev="rv")).build == task
        rows.append(work(id=task, build=task, pr=None, prev="rv"))


def test_51_same_pr_exhausted():
    check([work(6)], "rounds_spent")


def test_73_repository_of_pr():
    p = record("first", 1, repo="foreign")
    assert reader.request(p, "repo").repo == Q.repo
    check([work(4, repo="foreign")], 0)


def test_78_same_pr_two_pieces():
    check([work(2), work(4)], 5, replace(Q, design=D))


@pytest.mark.parametrize("parent", [review(), review("", kind="test"), review("", kind="test", end=None)])
def test_79_parent_on_same_pr(parent):
    check([work(1), parent], 2, replace(Q, prev=parent.id))


def test_81_root_is_review():
    assert check([work(), review()], 1, replace(Q, pr=None, root="rv")).build == "B"


def test_95_open_empty_and_nonexistent():
    check([], 0)
    check([], "unknown_reference", exists=())
    check([], "unknown_reference", replace(T, names=("absent",)))


@pytest.mark.parametrize("q", [replace(T, prev="alt"), replace(T, pr=200), replace(T, names=(100, 200))])
def test_99_conflicts(q):
    a = check([work(), work(id="alt", pr=200, build="C")], "lineage_conflict", q)
    assert "B" in a.block and "C" in a.block


def test_99a_never_started_root(tmp_path):
    h = history(tmp_path)
    h.add(record("A", 1))
    h.add(
        record(
            "U", 3, pr=None, lineage_root_task_id="A", status="cancelled", claimed_at=None, result_commit=None
        )
    )
    assert h.ask(record("V", 6, pr=None, prev_task_id="U")).step == 1


def test_110_empty_pr_uses_parent_or_root():
    for link in ({"root": "w6"}, {"prev": "w6"}):
        q = replace(Q, pr=200, **link)
        check([work(6, hold="owner")], "held", q)
        check([work(6)], "rounds_spent", q)


def test_111_design_parent_has_held_build():
    check([work(hold="owner"), review(kind="design")], "held", replace(Q, pr=None, prev="rv"))


@pytest.mark.parametrize("rows", [[work(), review("request_changes")], [work(2)]])
def test_101_question(rows):
    a = check(rows, "round_needs:supersedes", replace(Q, pr=None), unlanded=(100,))
    assert "100" in a.block


def test_102_replace_or_list_with_poster():
    check([work(2)], 3, T, unlanded=(100,))
    q = replace(Q, pr=None, unrelated=(100,), poster="p")
    assert check([], 0, q, unlanded=(100,)).unrelated == ((100, "p"),)
    a = check([], "round_needs:supersedes", q, unlanded=(100, 200))
    assert "200" in a.block and "100" not in a.block


def test_103_exemptions():
    q = replace(Q, pr=None)
    check([work()], 0, q)
    check([work(2), review()], 0, replace(q, prev="rv"), independent=True, unlanded=(100,))
    check([work(2)], 0, replace(q, automatic=True), unlanded=(100,))


def test_67_approval_order():
    q = replace(Q, pr=None, prev="rv")
    rows = [work(), review()]
    fail = review("fail", id="t", kind="test", end=25)
    for extra, step in [
        ([], 0),
        ([fail], 1),
        ([replace(fail, end=19)], 0),
        ([review("request_changes", id="r2", end=30)], 1),
    ]:
        check(rows + extra, step, q, independent=True)


def test_68_unknown_start_or_hold():
    q = replace(Q, pr=None, prev="rv")
    check([work(), review()], 1, q, independent=None)
    check([work(hold="STOP"), review()], "held", q, independent=True)


def test_7_three_no_work():
    check([work()] + [work(i, changed=False) for i in range(1, 4)], 1)


def test_8_rebase_whitespace_binary_and_mode():
    diff = b"diff --git a/x b/x\nindex 111..222 100644\n@@ -1 +2 @@\n+x\n"
    rebased = diff.replace(b"111", b"aaa").replace(b"+2", b"+9")
    for patch, n in [(rebased, 1), (rebased.replace(b"+x", b"+ x"), 2)]:
        check([work(), work(1, changed=digest(diff) != digest(patch))], n)
    binary = b"Binary files a/x and b/x differ\n"
    assert digest(diff + binary) != digest(rebased + binary)
    assert digest(diff) != digest(diff.replace(b"644", b"755"))


def test_49_decisive_digest():
    missing = work(1, changed=None)
    a = check([work(), missing], "held")
    assert "w1" in a.block and "digest" in a.block
    check([missing, work(2)], 3)


def test_84_start_proof():
    check([work(), work(1, started=False)], 1)
    check([work(), work(1, started=None)], 2)
    check([work(), work(1, started=False, hold="STOP")], "held")


def test_10_direct_integration_wrong_branch():
    for landing, step in [
        (Landing(100, 30), 0),
        (Landing(100, 30, "h", 201), 0),
        (Landing(100, 30, on_base=False), 2),
    ]:
        check([work(1)], step, landings=(landing,))


def test_11_duplicate_carriers_and_distinct_heads():
    one = Landing(100, 20, "h", 201)
    two = Landing(100, 40, "h", 202)
    check([work()], 1, landings=(one, two))
    check([work(), work(1, at=25, end=30, head="k")], 0, landings=(one, replace(two, head="k")))
    check([work()], 0, landings=(one, replace(two, at=110)))


def test_12_revert_does_not_restore():
    check([work(6)], 0, landings=(Landing(100, 30),))


def test_39_late_finish():
    check([work(1, end=31)], 2, landings=(Landing(100, 30),))


B = work(3, id="B3", pr=200, at=30, end=31, takeover=True, names=(100,), design="old")
LAND = (Landing(200, 40),)


def test_64_takeover_landed_xdp_orphan():
    rows = [work(6), B]
    check(rows, 0, landings=LAND)
    check(rows, 0, T, landings=LAND)
    check([work(6, hold="owner"), B], "held", landings=LAND)
    check(rows + [work(1, at=50, end=51)], 2, landings=LAND)


def test_104_other_pr_stays():
    check([work(3), work(4, pr=200)], 4, landings=LAND)


def test_2_takeover_design():
    check([work()], "round_needs:design_ref", replace(T, design=None))
    check([work(design="d")], "round_needs:design_ref", T)
    assert check([work()], 3, T).takeover


def cap(count=14):
    rows = [
        work(
            1 + i % 6,
            id=f"w{i}",
            at=i + 1,
            end=i + 2,
            takeover=i in (2, 8),
            names=(f"old{i}",) if i in (2, 8) else (),
        )
        for i in range(count)
    ]
    return rows + [review("request_changes")]


def test_6_both_caps():
    check(cap(10), "takeovers_spent", T)
    check(cap(), "takeovers_spent")


def test_21_invalid_design():
    for design in (replace(D, reviewer="a"), replace(D, current="edit")):
        check([work()], "round_needs:design_ref", replace(T, design=design))


def test_32_repeat_finding():
    rows = [work(3, finding="why")]
    check(rows, "round_needs:design_ref")
    check(rows, 5, replace(Q, design=D))
    check(rows + [work(5, finding="why")], "round_needs:finding")


def test_33_newest_adverse():
    rows = [work(2), review("request_changes"), review("fail", kind="test", id="bad", end=25)]
    assert "bad" in check(rows, "round_needs:finding", replace(Q, prev="rv")).block
    check(rows, 3, head="different")
    check(rows, 3, replace(Q, prev="bad"))
    check(rows, "round_needs:finding", replace(T, prev="rv", pr=200))


def test_45_writer_family():
    check([work(4), work(5)], "round_needs:family", replace(Q, family="a"))
    check([work(4), work(5)], 6)


def test_55_repeat_takeover_name():
    for names in ((), (100,)):
        assert not check([work(), B], 4, replace(Q, pr=200, names=names)).takeover


def test_94_replaced():
    assert "replaced" in check([work(), B], "round_needs:finding").block
    check([work(), B], 4, replace(Q, pr=200))


def test_61_unchanged_takeover_retry():
    assert check([work(), replace(B, changed=False)], 3, T).takeover


REBUILD = replace(T, prev="rv", design=replace(D, landed=40))
RB = replace(B, start="elsewhere", rebuild=True, at=50, end=51)


def test_105_landed_strictly_after():
    for at in (None, 20, 21, 101):
        check(cap(), "takeovers_spent", replace(REBUILD, design=replace(D, landed=at)))
    assert check(cap(), 3, REBUILD).rebuild


def test_106_once_even_after_landing():
    rows = cap() + [RB]
    check(rows, 4, replace(Q, pr=200))
    again = replace(REBUILD, names=(200,), prev=None, design=replace(D, landed=80))
    check(rows, "takeovers_spent", again)
    check(
        rows + [work(1, id="new-step", pr=200, at=70, end=71)],
        "takeovers_spent",
        again,
        landings=(Landing(200, 60),),
    )


def test_112_running_rebuild_and_retry():
    for end in (None, 60):
        rows = cap() + [replace(RB, end=end, changed=False)]
        check(rows, "takeovers_spent", replace(Q, pr=None, prev=RB.id))
        check(rows, "takeovers_spent" if not end else 3, REBUILD)


def test_107_wrong_issue_or_hold():
    check(cap(), "held", replace(REBUILD, hold="owner"))
    check(cap(), "takeovers_spent", replace(REBUILD, design=replace(D, issue=10, landed=40)))


MERGE = replace(Q, prev="rv", finding="")


def test_9_git_conflict_approved_open_only():
    for verdict, conflict, opened, free in [
        ("approve", True, True, True),
        ("request_changes", True, True, False),
        ("approve", False, True, False),
        ("approve", True, False, False),
    ]:
        q = reader.request(record("merge main", 1, prev_task_id="rv"), "repo")
        a = check([work(), review(verdict)], 1, q, conflict=conflict, open_pr=opened)
        assert bool(a.free) == free


def test_69_once_per_base():
    rows = [work(6), review()]
    a = check(rows, 7, MERGE, conflict=True)
    assert a.free == ("h", "tip")
    check(rows + [work(7, free=("other", "tip"))], "rounds_spent", MERGE, conflict=True)


def test_71_free_merge_guards():
    for kw, code in [
        ({"coordinator": False}, "not_authorized"),
        ({"risk": 3}, "held"),
        ({"prohibited": "external"}, "held"),
        ({"hold": "owner"}, "held"),
    ]:
        check([work(6), review()], code, replace(MERGE, **kw), conflict=True)


def test_50_zero_grant():
    check([work()], "round_needs:coordinator", replace(Q, automatic=True), limits=(2, 0, 1))


def test_74_covered_once_and_design_stays():
    q = replace(Q, automatic=True, coordinator=False, prev="rv", finding="")
    rows = [work(2, coordinator=True), review("request_changes", prev="w2")]
    assert check(rows, 3, q, limits=(0,)).covered == "w2"
    check(rows + [work(3, automatic=True, covered="w2")], "round_needs:coordinator", q)
    check([work(4, coordinator=True), review("request_changes", prev="w4")], "round_needs:design_ref", q)


def test_75_hand_posted_fix_round():
    assert not reader.request(record("manual", 1, fix_round=1), "repo").automatic


def test_18_holds_first():
    for h in ("policy", "unreadable", "owner"):
        check([work(6, hold=h)], "held")
        check([work(6, hold=h)], "held", T)


def test_108_siblings():
    for started in (True, False):
        check([work(end=None, started=started)], "sibling_active")
    check([work(pr=200, end=None, start="h")], "sibling_active", replace(Q, root="w0"))
    check([work(pr=200, end=None, start="other")], 1, replace(Q, root="w0"))


def test_19_signature():
    sig = Signature(("repo", 9, 100, "B", "h", "next"), 0, 200)
    q = replace(Q, risk=3)
    for bad in (
        None,
        replace(sig, used=True),
        replace(sig, expires=49 * 3600),
        replace(sig, scope=(*sig.scope[:-1], "other")),
        replace(sig, scope=(*sig.scope[:4], "g", "next")),
    ):
        check([work(2)], "held", replace(q, signature=bad))
    check([work(2)], 3, replace(q, signature=sig))
    check([work(2)], "round_needs:risk", replace(Q, risk=None))


def test_20_coordinator():
    for proof in (False, None):
        check([work(2)], "not_authorized", replace(Q, coordinator=proof))


def test_40_separation():
    rows = [work(2, prohibited="external")]
    sig = Signature(("repo", 9, 100, "B", "h", "next"), 0, 200)
    check(rows, "held", replace(Q, risk=3, signature=sig))
    check(rows, "held", T)
    check(rows, 3, replace(T, design=replace(D, separated=True)))
    check(rows + [B], 4, replace(Q, pr=200))


def test_60_one_action_and_actor():
    for h, actor, phrase in [
        ("STOP", "crew", "authority"),
        ("denied", "coordinator", "Alfred"),
        ("pending", "coordinator", "Alfred"),
        ("unreadable", "crew", "hour"),
        ("github", "crew", "hour"),
        ("signature", "coordinator", "task"),
        ("prohibited", "coordinator", "separated"),
        ("evidence", "crew, then coordinator", "hour"),
    ]:
        a = check([], "held", replace(Q, hold=h))
        assert a.actor == actor and phrase in a.action
    for q, rows, code, actor, phrase in [
        (T, [], "unknown_reference", "poster", "Correct"),
        (replace(Q, other_pr=2), [], "lineage_conflict", "poster", "one"),
        (replace(Q, automatic=True), [work(2)], "round_needs:coordinator", "coordinator", "coordinator"),
        (Q, [work(6)], "rounds_spent", "coordinator", "takeover"),
        (T, cap(), "takeovers_spent", "coordinator", "design"),
        (Q, [work(end=None)], "sibling_active", "crew", "Wait"),
        (replace(Q, coordinator=False), [work(2)], "not_authorized", "coordinator", "session"),
    ]:
        a = check(rows, code, q, exists=())
        assert a.actor == actor and phrase in a.action


def test_A8_generated_properties():
    rng = random.Random(1092)
    for i in range(800):
        n = rng.randrange(7)
        rows = [work(k, changed=rng.choice([True, False])) for k in range(n + 1)]
        q = replace(Q, automatic=rng.choice([True, False]), coordinator=rng.choice([True, False]))
        a = decide(q, rows, F)
        for extra in (
            work(6, id="foreign", build="Z", pr=200, hold="owner"),
            work(6, id="idle", changed=False),
        ):
            assert decide(q, rows + [extra], F) == a
        held = work(id="held", hold="STOP", started=False)
        check(rows + [held], "held", q, landings=LAND)
        capped = cap(rng.randrange(14, 19))
        check(capped, "takeovers_spent", q)
        check(capped, "takeovers_spent", T)
        if rng.choice([True, False]):
            assert check(capped, 3, REBUILD).rebuild
        else:
            approved = review(id="approval", at=31, end=32)
            merge = replace(MERGE, prev="approval")
            assert decide(merge, capped + [approved], replace(F, conflict=True)).free
        if a.code:
            assert a.actor and a.action and a.block


EPOCH = reader.timestamp("2026-12-05T00:00:00Z")


def record(tid, at, pr=100, kind="implement", **kw):
    t = EPOCH + at
    r = {
        "task_id": tid,
        "task_type": kind,
        "created_at": t,
        "status": "completed",
        "status_changed_at": t + 1,
        "claimed_at": t + 0.1,
        "dispatched_at": None,
        "push_at": None,
        "result_posted_at": t + 1,
        "dispatch_agent": "codex",
        "verdict": None,
        "pr_number": pr,
        "automatic": False,
        "branch": "work",
    }
    r.update({k: kw.pop(k) for k in list(kw) if k in r})
    x = {"repo": "repo", "pr_number": pr, "risk_tier": 2, "issue": 9, "agent_override": "codex"}
    if kind == "implement":
        x.update(admission_head_sha="start", result_commit=tid)
    else:
        x.update(reviewed_sha="h")
    return dict(r, context={**x, **kw})


def history(tmp_path, **kw):
    h = reader.History(tmp_path, "main", EPOCH + 500, repo="repo", **kw)
    h.git.delta = lambda head, br, at: head
    h.git.tip = lambda br, at: "base"
    return h


def test_B_1_nested_cause(tmp_path):
    cause = {"observed": "failed", "root_cause": "reason"}
    nested = record("x", 10, technical_extra_round={"failure_rca": cause})
    assert reader.request(nested).finding == reader.request(record("x", 10, failure_rca=cause)).finding != ""
    h = history(tmp_path, posters={"x"})
    for i in range(3):
        h.add(record(f"w{i}", 2 * i))
    assert h.ask(nested).step == 3


def test_B_2_as_of_request(tmp_path):
    h = history(tmp_path, landings=[Landing(100, EPOCH + 30)])
    h.add(dict(record("a", 1, pr=None, result_posted_at=EPOCH + 9), pr_number=100))
    assert h.ask(record("early", 5)).build == "early"
    assert h.ask(record("later", 10)).step == 1
    h.add(record("r", 12, kind="review", verdict="request_changes", result_posted_at=EPOCH + 18))
    assert h.ask(record("root", 15, pr=None)).step == 0
    assert h.ask(record("root", 20, pr=None)).code == "round_needs:supersedes"
    assert h.ask(record("landing", 30)).step == 1
    assert h.ask(record("after", 31)).step == 0


def test_B_2_head_after_request(tmp_path):
    h = history(tmp_path)
    h.add(record("first", 1, status_changed_at=EPOCH + 20, result_posted_at=EPOCH + 21))
    assert h.view("first", EPOCH + 10).head is None
    assert h.view("first", EPOCH + 22).head == "first"


@pytest.mark.parametrize(
    "field,kw,n",
    [
        ("digest", {"result_commit": None}, 1),
        ("end", {"status_changed_at": 0, "result_posted_at": None}, 1),
        ("family", {"dispatch_agent": None}, 6),
    ],
)
def test_B_3_missing_fact(tmp_path, field, kw, n):
    h = history(tmp_path, posters={"next"})
    for i in range(n - 1):
        h.add(record(f"w{i}", 2 * i))
    h.add(record("blocker", 12, **kw))
    a = h.ask(record("next", 20, agent_override="gemini", failure_rca={"observed": "x", "root_cause": "y"}))
    assert field in a.missing and "blocker" in a.missing
    assert reader.comparison(a, True)["code"] == "not available"


@pytest.mark.parametrize("mark", [None, "claimed_at", "push_at", "dispatched_at", "result_commit"])
def test_B_4_cancelled_marks(tmp_path, mark):
    h = history(tmp_path)
    r = record("cancel", 1, claimed_at=None, status="cancelled", result_commit=None)
    if mark == "result_commit":
        r["context"][mark] = "changed"
    elif mark:
        r[mark] = EPOCH + 1.1
    h.add(r)
    a = h.ask(record("next", 10))
    if mark in ("claimed_at", "push_at", "dispatched_at"):
        assert "digest" in a.missing
    else:
        assert a.step == int(bool(mark))


def test_B_4_old_start(tmp_path):
    h = history(tmp_path)
    h.add(record("early", -90 * 86400, claimed_at=None, status="cancelled", result_commit=None))
    assert "early" in h.ask(record("next", 5)).missing


def test_87_B_5_apify_492(tmp_path):
    h = history(tmp_path)
    h.add(record("impl-439econ-2b", 1, 492))
    h.add(record("review-impl-439econ-2b-r0", 3, 492, "review", verdict="request_changes"))
    h.add(
        record(
            "fix-review-impl-439econ-2b-r0-r1",
            5,
            492,
            status="cancelled",
            claimed_at=None,
            result_commit=None,
        )
    )
    h.add(record("fix-review-impl-439econ-2b-r0-r1-g", 7, 492, automatic=True, fix_round=1))
    h.add(record("r", 9, 492, "review", verdict="request_changes"))
    assert h.ask(record("fix", 11, 492, automatic=True, prev_task_id="r")).step == 2


@pytest.mark.parametrize("pr", [6351, 6352])
def test_88_B_5_alpha_never_ran(tmp_path, pr):
    h = history(tmp_path, posters={"fix"})
    h.add(record("base", 1, pr))
    h.add(record("review", 3, pr, "review", verdict="approve"))
    h.add(record("test", 5, pr, "test", status="cancelled", claimed_at=None))
    assert h.ask(record("fix", 7, pr, prev_task_id="test")).step == 1


@pytest.mark.parametrize("claimed", [True, False])
def test_90_B_5_athena_1757(tmp_path, claimed):
    h = history(tmp_path)
    h.add(record("design", 1, 1757))
    h.add(
        dict(
            record(
                "fix-1757-x2-cl",
                3,
                1757,
                status="needs_human",
                risk_tier=3,
                result_commit="start" if claimed else None,
                claimed_at=EPOCH + 3 if claimed else None,
            ),
            summary="see comment 6552822118",
        )
    )
    assert h.ask(record("fix", 5, 1757)).step == 1


@pytest.mark.parametrize(
    "name,parent",
    [
        ("athena1538-3src-search-cx", "review-root-athena1538-cause-search-cx-r0"),
        ("impl-athena1465c-ranking-cl", "review-fix-review-1735-1465c-design-gpt-r1-r1"),
    ],
)
def test_B_5_athena_parent(tmp_path, name, parent):
    h = history(tmp_path, posters={name})
    h.add(record("first", 1))
    h.add(record("cancel", 3, status="cancelled", claimed_at=None, result_commit=None))
    h.add(record(parent, 5, kind="review", verdict="approve"))
    a = h.ask(record(name, 7, pr=None, prev_task_id=parent))
    assert a.step == 1


def test_B_6_forty_nine_text_only_roots(tmp_path):
    h = history(tmp_path)
    for i in range(49):
        at = i * 20000
        pr = 100 + i
        h.add(record(f"prior{i}", at, pr, issue=i + 1))
        h.add(record(f"refusal{i}", at + 2, pr, "review", verdict="request_changes", issue=i + 1))
        q = record(f"root{i}", at + 4, None, issue=i + 1, pr_title=f"supersedes #{pr}")
        a = h.ask(dict(q, description=f"continues closed PR #{pr}"))
        assert reader.comparison(a, True)["outcome"] == "asked"
        assert str(pr) in a.block


def database(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    cols = [k for k in rows[0] if k != "automatic"]
    db.execute("CREATE TABLE tasks (" + ",".join(cols) + ")")
    for r in rows:
        db.execute(
            "INSERT INTO tasks VALUES (" + ",".join("?" for _ in cols) + ")",
            [json.dumps(r[k]) if k == "context" else r[k] for k in cols],
        )
    db.commit()
    db.close()


def test_B_7_read_only_report_and_1430(tmp_path, monkeypatch):
    monkeypatch.setattr(reader.Git, "repository", lambda self: "repo")
    monkeypatch.setattr(reader.Git, "delta", lambda self, h, br, t: h)
    path = tmp_path / "athena" / "tasks.db"
    database(
        path,
        [
            record("base", 1),
            dict(record("mismatch", 4), pr_number=200),
            record("review", 6, kind="review", verdict="request_changes"),
        ],
    )
    merges = tmp_path / "merges.json"
    merges.write_text('{"athena":[]}')
    before = path.read_bytes()
    files = {p for p in tmp_path.rglob("*") if p.is_file()}
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            str(report),
            "--home",
            str(tmp_path),
            "--landings",
            str(merges),
            "--until",
            "2026-12-06T00:00:00Z",
        ],
    )
    reader.main()
    assert path.read_bytes() == before
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == files | {report}
    result = json.loads(report.read_text())["athena"]
    assert result["compared"] == 2
    assert result["pr_mismatches"] == [{"id": "mismatch", "column": 200, "context": 100, "build": "base"}]


def test_B_2_receipt_and_legacy_count(tmp_path):
    path = tmp_path / "tasks.db"
    database(path, [record("fix-review-old-r1", 1, fix_round=1), record("manual", 4, fix_round=1)])
    rows = reader.read_rows(path, EPOCH + 10)
    assert rows[0]["automatic"] and rows[0]["inferred"]
    assert not rows[1]["automatic"]


def test_B_3_saved_refusals(tmp_path, monkeypatch):
    path = tmp_path / "tasks.db"
    database(path, [record("old", 1, result_commit=None)])
    monkeypatch.setattr(reader.Git, "repository", lambda self: "repo")
    saved = [
        {
            "at": EPOCH + 5,
            "number": i,
            "answer": '{"error":"LINEAGE_HUMAN_GATE"}',
            "command": json.dumps(record("new", 5, pr)),
        }
        for i, pr in enumerate((100, None))
    ]
    result = reader.replay(path, tmp_path, saved, EPOCH + 10)
    assert result["not_available"] == 1 and result["newly_admitted"] == 1
    assert result["compared"] == 2 and "old" in result["rows"][1]["reason"]


def test_60_actor_for_automatic_and_exhausted_families():
    a = check([work(4), work(5)], "round_needs:family", replace(Q, family="b"), families=("a", "b"))
    assert "Alfred" in a.action
    for q, code in [(replace(Q, other_pr=200), "lineage_conflict"), (replace(Q, pr=999), "unknown_reference")]:
        assert check([], code, replace(q, automatic=True)).actor == "coordinator"
    assert "Alfred" in check(cap() + [RB], "takeovers_spent", replace(T, names=(200,))).action
    check([], 0, replace(Q, pr=None, hold="github"))


def test_74_cover_through_test_and_coordinator_proof():
    q = replace(Q, automatic=True, coordinator=False, prev="bad", finding="")
    rows = [
        work(3, coordinator=True),
        review(prev="w3"),
        review("fail", kind="test", id="bad", prev="rv", end=23),
    ]
    assert check(rows, 4, q).covered == "w3"
    check([work(3), *rows[1:]], "round_needs:coordinator", q)


def test_40_separation_clears_replaced_review_mark():
    check([work(), review(prohibited="external"), B], 4, replace(Q, pr=200))


def test_49_unknown_head_or_git():
    check([work(6), review(head=None)], "held", MERGE, conflict=True)
    check([work(6), review()], "held", MERGE, conflict=None)
    check([work(6), review()], "rounds_spent", MERGE, open_pr=False, conflict=None)
    check([work(6, changed=None)], 0, landings=(Landing(100, 50),))


def test_69_merge_at_round_cap():
    rows = cap() + [review(id="approved", at=33, end=34)]
    assert check(rows, 7, replace(MERGE, prev="approved"), conflict=True).free


def test_B_2_proof_and_cancel_event(tmp_path):
    path = tmp_path / "tasks.db"
    database(
        path,
        [
            record(
                "cancelled",
                1,
                claimed_at=None,
                status="cancelled",
                status_changed_at=0,
                result_posted_at=None,
                result_commit=None,
            )
        ],
    )
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE task_exec_events(task_id,event,at)")
        db.execute("INSERT INTO task_exec_events VALUES('cancelled','cancelled',?)", (EPOCH + 4,))
    h = history(tmp_path, evidence={"new": {"at": EPOCH + 9, "coordinator": True}})
    h.add(reader.read_rows(path, EPOCH + 10)[0])
    assert h.ask(record("next", 2)).code == "sibling_active"
    assert h.ask(record("next", 6)).step == 0
    assert h.parse(record("new", 8), True).coordinator is None
    assert h.parse(record("new", 10), True).coordinator is True


def test_B_2_receipt_only_when_known(tmp_path):
    path = tmp_path / "tasks.db"
    database(
        path,
        [dict(record("manual", 2, fix_round=1), receipt_id="m"), dict(record("cascade", 4), receipt_id="a")],
    )
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE authorization_receipts(task_id,receipt_id,recorded_at,
                   caller_provenance,issuer,caller_identity,human_gate_state,decision,runtime_state)""")
        for tid, rid, at in [("manual", "m", 3), ("cascade", "a", 4)]:
            db.execute(
                """INSERT INTO authorization_receipts VALUES(?,?,?,'cascade','agent_crew.cea.engine',
                       'agent_crew.in_process:cascade','"DENIED"','HUMAN_GATE','')""",
                (tid, rid, EPOCH + at),
            )
    manual, cascade = reader.read_rows(path, EPOCH + 10)
    assert not manual["automatic"] and cascade["automatic"] and not cascade["inferred"]
    assert reader.hold_at(manual, EPOCH + 2, False) == ""
    assert reader.hold_at(manual, EPOCH + 4, True) == "denied"


def test_B_3_undated_saved_request(tmp_path):
    path = tmp_path / "tasks.db"
    database(path, [record("base", 1)])
    r = reader.replay(path, tmp_path, [{"number": 99, "at": None}], EPOCH + 5)
    assert r["not_available"] == 1
    assert "timestamp" in r["rows"][-1]["reason"]


def test_B_2_github_carrier_as_of_request(tmp_path):
    items = [
        {"pr": 100, "at": EPOCH + t, "base": base, "carrier": t, "head": "h"}
        for t, base in [(3, "staging"), (5, "main"), (10, "main")]
    ]
    h = history(tmp_path, landings=tuple(reader.github(items, "repo", "main")))
    h.add(record("h", 1))
    assert h.ask(record("before", 4)).step == 1
    assert h.ask(record("carried", 6)).step == 0
    assert h.ask(record("ambiguous", 11)).step == 1


@pytest.fixture
def git(tmp_path):
    def run(*args):
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), *args], env=dict(os.environ, GIT_EDITOR="true")
        )

    run("init", "-q", "-b", "main")
    run("config", "user.name", "Test")
    run("config", "user.email", "test@example.org")
    run("config", "commit.gpgsign", "false")
    return run


def patch(git, target="main"):
    base = git("merge-base", target, "HEAD").strip().decode()
    return digest(git("diff", "--full-index", "-U0", base, "HEAD"))


def edit(git, path, text):
    path.write_bytes(text)
    git("add", ".")
    git("commit", "-qm", "edit")


def branch(git, tmp_path):
    path = tmp_path / "f"
    edit(git, path, b"one\ntwo\nthree\nfour\nfive\nsix\nseven\nend\n")
    git("switch", "-qc", "topic")
    edit(git, path, path.read_bytes().replace(b"end", b"a b"))
    return path


def test_8_clean_rebase_moving_hunk(git, tmp_path):
    path = branch(git, tmp_path)
    before = patch(git)
    git("switch", "-q", "main")
    edit(git, path, b"prefix\n" + path.read_bytes())
    git("switch", "-q", "topic")
    git("rebase", "-q", "main")
    check([work(), work(1, changed=before != patch(git))], 1)


def test_9_git_conflict_writes_no_objects(git, tmp_path):
    path = branch(git, tmp_path)
    git("switch", "-q", "main")
    edit(git, path, b"other\n")
    head = git("rev-parse", "topic").decode().strip()
    tip = git("rev-parse", "main").decode().strip()
    directory = tmp_path / ".git" / "objects"
    before = set(directory.rglob("*"))
    probe = reader.Git(tmp_path)
    assert probe.conflict(head, tip) is True
    assert probe.independent(tip, head, tip)
    assert set(directory.rglob("*")) == before


def test_B_3_missing_github_snapshot(tmp_path):
    h = history(tmp_path, landings=None)
    h.add(record("old", 1))
    a = h.ask(record("after", 5))
    assert "old" in a.missing and "GitHub" in a.missing
    assert h.ask(record("other", 5, pr=None)).step == 0


def test_33_takeover_uses_target_head():
    rows = [work(2), review("request_changes", head="previous")]
    a = check(rows, "round_needs:finding", replace(T, pr=200), heads=((100, "previous"),))
    assert "rv" in a.block


def gate_record(*states, canary=None):
    row = record("prior", 1, risk_declaration={"human_gate_required": True})
    row["receipts"] = [
        {
            "recorded_at": EPOCH + i,
            "human_gate_state": json.dumps(state),
            "decision": "HUMAN_GATE",
            "runtime_state": "",
        }
        for i, state in enumerate(states, 3)
    ]
    row["canary_at"] = canary
    return row


def undecided(n, step=0):
    return [work(step, id=f"u{i}", changed=None) for i in range(n)]


def possible_cap(takeovers):
    # The last row keeps step 2 constant. Only 13 changes and no clearing takeover reach 14.
    rows = undecided(13, 1)
    rows.extend(replace(B, id=f"t{i}", changed=None, at=30 + i, end=31 + i) for i in range(takeovers))
    return [*rows, work(1, at=50, end=51)]


def capped_build(adverse):
    return [
        work(),
        work(3, id="t1", pr=200, takeover=True, names=(100,)),
        work(3, id="t2", pr=300, takeover=True, names=(200,), at=6, end=7),
        adverse,
    ]


def exhaustive_answer(q, rows, facts):
    answers = set()
    for values in product((False, True), repeat=sum(r.changed is None for r in rows)):
        bits = iter(values)
        known = [replace(r, changed=next(bits)) if r.changed is None else r for r in rows]
        a = decide(q, known, facts)
        answers.add((a.code, a.step, a.block, a.free, a.rebuild, a.takeover, a.covered))
    return answers.pop() if len(answers) == 1 else "digest"


LATER = record("later", 10)
STALE = replace(T, names=(300,), design=replace(D, landed=25))
MERGED = (Landing(100, 50),)


@pytest.mark.parametrize(
    "rows,q,events,expected",
    [
        pytest.param([gate_record("PENDING", "NOT_REQUIRED")], LATER, (), 1, id="stored-cleared"),
        pytest.param([dict(gate_record("NOT_REQUIRED"), hold="owner")], LATER, (), 1, id="stored-hold"),
        pytest.param(
            [gate_record("NOT_REQUIRED", "PENDING")], LATER, (), "prior: pending", id="latest-pending"
        ),
        pytest.param([gate_record("NOT_REQUIRED", canary=EPOCH + 5)], LATER, (), "prior: canary", id="canary"),
        pytest.param([], gate_record(), (), "owner", id="request-declaration"),
        pytest.param([], dict(LATER, hold="STOP"), (), "STOP", id="request-hold"),
        pytest.param(
            [
                gate_record("PENDING"),
                record("plan", 5, kind="review", verdict="approve", design_binding="d"),
            ],
            record("next", 10, pr=None, prev_task_id="plan"),
            (),
            "prior: pending",
            id="held-parent",
        ),
        pytest.param(
            [record("first", 1), record("unknown", 4, result_commit=None)],
            record("next", 10, pr=None),
            (),
            "unknown: digest",
            id="unlanded-question",
        ),
        pytest.param(undecided(20), Q, (), "digest", id="twenty-differ"),
        pytest.param([work(), *undecided(20)], Q, (), 1, id="twenty-agree"),
        pytest.param(undecided(20, 1), Q, (), "digest", id="twenty-rounds"),
        pytest.param([work(), work(1, changed=None), *undecided(19)], Q, (), "w1: digest", id="decisive-row"),
        pytest.param(possible_cap(1), Q, LAND, "digest", id="ordinary-only-cap"),
        pytest.param(possible_cap(2), Q, LAND, "digest", id="two-clearing-takeovers"),
        *[
            pytest.param([work(), *undecided(n, n % 2)], Q, (), "exhaustive", id=f"exact-{n}")
            for n in range(1, 7)
        ],
        # Step 6 needs two other writers. Only an interior combination permits it.
        pytest.param(
            [work(5, family="c"), *(replace(r, family=f) for r, f in zip(undecided(6, 1), "abcccc"))],
            Q,
            (),
            "exhaustive",
            id="exact-writers",
        ),
        pytest.param(
            capped_build(review("request_changes", end=30)), STALE, MERGED, "2 takeovers", id="landed-review"
        ),
        pytest.param(
            capped_build(review("fail", kind="test", end=30)), STALE, MERGED, "2 takeovers", id="landed-test"
        ),
        pytest.param([review("request_changes"), work(2, at=60, end=61)], Q, MERGED, 3, id="ordinary-citation"),
        pytest.param([review("request_changes", pr=200), RB], replace(Q, pr=200), (), 4, id="rebuild-reset"),
    ],
)
def test_replay_evidence(tmp_path, rows, q, events, expected):
    if isinstance(q, dict):
        h = history(tmp_path)
        for row in rows:
            h.add(row)
        a = h.ask(q)
        if expected == "unknown: digest":
            assert reader.comparison(a, True)["outcome"] == "not_available"
            assert a.missing == expected
            return
    else:
        facts = replace(F, landings=events)
        start = perf_counter()
        a = decide(q, rows, facts)
        elapsed = perf_counter() - start
        if len(rows) >= 20:
            assert elapsed < 1
        if expected == "exhaustive":
            expected = exhaustive_answer(q, rows, facts)

    if isinstance(expected, tuple):
        assert (a.code, a.step, a.block, a.free, a.rebuild, a.takeover, a.covered) == expected
    elif isinstance(expected, int):
        assert not a.code and a.step == expected
    elif expected == "digest":
        assert a.code == "held" and a.missing == a.block
        assert a.block in {f"{r.id}: digest" for r in rows if r.changed is None}
    else:
        assert a.code == ("takeovers_spent" if expected == "2 takeovers" else "held")
        assert a.block == expected
