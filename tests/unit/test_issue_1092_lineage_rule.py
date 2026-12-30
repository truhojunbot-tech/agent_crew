"""Design v4.2 §5 and §10, PR 1. Times are seconds, heads are opaque."""
import json
import os
import sqlite3
import subprocess
from dataclasses import replace

import pytest

from agent_crew.lineage import (
    Decision,
    Design,
    Facts,
    Landing,
    Request,
    Row,
    Signature,
    decide,
    digest,
)

R = Request("next", "repo", risk=2)
Q = replace(R, pr=41, prev="review", finding="failure because cause")
F = Facts(now=4000, head="h", coordinator=True, family="c", families=("a", "b", "c"))
D = Design("new", "hash", "hash", "a", "b", takeover="next")
T = replace(Q, pr=None, supersedes=(41,), design=D)
REVIEW = Row("review", "root", "repo", 41, kind="review", adverse=True, head="h", end=80)


def work(step=0, **kwargs):
    row = Row("root" if not step else f"fix{step}", "root", "repo", 41,
              end=10+step, step=step, before="a", after="b", head="h",
              start_head="old", family="ab"[step % 2])
    return replace(row, **kwargs)


def history(n):
    return [work(i) for i in range(n+1)] + [REVIEW]


def check(q, rows, expected, facts=F):
    answer = decide(q, rows, facts)
    if isinstance(expected, int):
        assert answer == Decision(step=expected)
    else:
        assert answer.code == expected and answer.step is None, answer
        assert answer.block and answer.action and answer.actor
    return answer


def test_01_fresh_root_on_exhausted_issue():
    check(replace(R, issue=1), history(6), 0)


def test_02_takeover_requires_new_design_and_latest_old_review():
    rows = history(6) + [work(5, id="old", design_id="used")]
    check(replace(T, design=replace(D, id="used")), rows, "round_needs:design_ref")
    check(replace(T, prev=None), rows, "round_needs:finding")
    check(T, rows, 3)


def test_05_open_stack_is_separate():
    check(replace(R, pr=42), history(6), 0)


def takeover(name="second", parent="root", pr=42, **kw):
    return work(3, id=name, build=name, parents=(parent,), pr=pr, **kw)


def test_06_third_takeover():
    rows = history(6) + [takeover(), takeover("third", "second", 43)]
    check(replace(T, supersedes=(43,), prev=None), rows, "takeovers_spent")


def test_07_three_failures_without_work():
    check(Q, history(0) + [work(1, id=str(i), after="a") for i in range(3)], 1)


@pytest.mark.parametrize("link", [{"pr": 42}, {"pr": None, "root": "second"}])
@pytest.mark.parametrize("prev", ["review", None])
def test_takeover_no_work_retries_step_three(link, prev):
    attempt = takeover(after="a", start_head="h", prev="review", finding=Q.finding,
                       design_id=D.id, end=90)
    rows = history(6) + [attempt]
    retry = replace(Q, **link, prev=prev, design=replace(D, takeover="second"))
    check(retry, rows, 3)
    newer = replace(REVIEW, kind="test", id="newer", end=100)
    assert check(replace(retry, prev="review"), rows+[newer], "round_needs:finding").block == "newer"
    check(replace(retry, prev="newer"), rows+[newer], 3)
    check(replace(retry, prev=None), rows+[newer], 3)
    check(retry, rows+[replace(newer, id="parallel", end=80)], "round_needs:finding")
    restricted = [work(prohibited="external"), REVIEW, attempt]
    assert check(retry, restricted, "held").block == "external"
    check(replace(retry, design=replace(retry.design, separated=True)), restricted, 3)
    check(replace(retry, prev="review"), history(6)+[takeover()], "lineage_conflict")


def test_takeover_retry_binds_signature_to_inferred_review():
    rows = history(6) + [takeover(after="a", start_head="h", prev="review")]
    retry = replace(Q, pr=42, issue=9, prev=None, risk=3, design=replace(D, takeover="second"))
    scope = ("repo", 9, 42, "second", "review", "h", "next")
    check(retry, rows, 3, replace(F, signature=replace(SIG, scope=scope)))
    unbound = replace(SIG, scope=(*scope[:4], None, *scope[5:]))
    assert check(retry, rows, "held", replace(F, signature=unbound)).block == "signature"


@pytest.fixture
def git(tmp_path):
    def run(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args],
                                       env=dict(os.environ, GIT_EDITOR="true"))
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


def test_08_clean_rebase_moving_hunk(git, tmp_path):
    path = branch(git, tmp_path)
    before = patch(git)
    git("switch", "-q", "main")
    edit(git, path, b"prefix\n" + path.read_bytes())
    git("switch", "-q", "topic")
    git("rebase", "-q", "main")
    check(Q, [work(), work(1, before=before, after=patch(git)), REVIEW], 1)


def test_09_conflict_resolution_changes_diff(git, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_EDITOR", "false")
    path = branch(git, tmp_path)
    before = patch(git)
    git("switch", "-q", "main")
    edit(git, path, b"other\n")
    git("switch", "-q", "topic")
    with pytest.raises(subprocess.CalledProcessError):
        git("rebase", "main")
    path.write_bytes(b"resolved\n")
    git("add", ".")
    git("rebase", "--continue")
    check(Q, [work(), work(1, before=before, after=patch(git)), REVIEW], 2)


BATCH = Landing(41, "h", 50, carrier=100)


def test_10_followup_after_batch():
    check(Q, history(6), 0, replace(F, landings=(BATCH,)))


def test_11_one_verified_carrier_only():
    check(Q, history(1), 0, replace(F, landings=(BATCH,)))
    check(Q, history(1), 2, replace(F, landings=(BATCH, replace(BATCH, carrier=101))))


def test_12_revert_does_not_restore_spent_steps():
    check(Q, history(5)+[work(0, id="revert", end=60)], 1, replace(F, landings=(BATCH,)))


def test_14_quoted_supersedes_ignored():
    check(replace(R, finding="supersedes #41"), history(6), 0)


def test_15_conflicting_pr_fields():
    answer = check(replace(Q, context_pr=42), history(0), "lineage_conflict")
    assert "41" in answer.block and "42" in answer.block
    check(replace(Q, context_pr=41), history(0), 1)


@pytest.mark.parametrize("link", [{"pr": 41}, {"supersedes": (41,)}])
def test_unknown_root_with_valid_link(link):
    assert check(replace(R, root="missing", **link), history(0), "unknown_reference").block == "missing"


@pytest.mark.parametrize("link", [{"root": "foreign"}, {"supersedes": ("foreign",)}])
def test_foreign_build_without_matching_row_id(link):
    check(replace(R, **link), [work(repo="other", build="foreign")], "lineage_conflict")


def test_17_other_denied_receipt():
    check(R, [work(hold="denied")], 0)


def test_18_policy_denial():
    check(R, [], "held", replace(F, hold="policy"))


SIG = Signature(("repo", 9, 41, "root", "review", "h", "next"), 0, 5000)


def test_19_tier_three_binding_and_lifetime():
    q = replace(Q, risk=3, issue=9)
    for signature in (None, replace(SIG, scope=SIG.scope[:-2]+("wrong", "next")),
                      replace(SIG, used=True), replace(SIG, expires=172801)):
        check(q, history(2), "held", replace(F, signature=signature))
    check(q, history(2), 3, replace(F, signature=SIG))


def test_20_other_coordinator():
    check(Q, history(2), "not_authorized", replace(F, coordinator=False))


def test_21_own_family_design():
    check(replace(Q, design=replace(D, reviewer="a")), history(4), "round_needs:design_ref")


def test_22_legacy_route_fact():
    assert decide(Q, history(2), replace(F, legacy=True)) == Decision(legacy=True)


ALPHA = ["4810-renum-tbit", "4810-kr-held-ta", "4810-okx-crypto-names", "4270-video-deferred"]


@pytest.mark.parametrize("name", ALPHA)
def test_23_alpha_original(name):
    # The four 12-30 payloads carry no prev, PR, root or supersedes.
    from scripts.replay_lineage_rule import request
    context = {"repo": "truhojun/alpha_engine", "issue": int(name[:4]), "risk_tier": 2}
    if name in (ALPHA[0], ALPHA[3]):
        context["external_operation_id"] = "present"
    q = request({"task_id": "impl-"+name+"-r0", "context": context})
    check(q, [work(repo=q.repo, hold="denied")], 0)


@pytest.mark.parametrize("name", ALPHA[1:3])
def test_23_alpha_corrected(name):
    from scripts.replay_lineage_rule import request
    payload = {"task_id": "impl-"+name+"-r0", "context": {
        "repo": "truhojun/alpha_engine", "issue": 4810, "risk_tier": 2, "external_operation_id": "corrected"}}
    check(request(payload), [], 0)


def test_31_shared_approved_design_parent():
    parent = replace(REVIEW, kind="design", adverse=False)
    check(replace(R, prev=parent.id), [parent, work(active=True)], 0)


def test_32_repeated_finding_skips_four():
    rows = history(2)+[work(3, finding=Q.finding)]
    check(Q, rows, "round_needs:design_ref")
    check(replace(Q, design=D), rows, 5)
    check(replace(Q, finding="other cause"), rows+[work(5)], 6)


def test_33_stale_review():
    rows = history(2)+[replace(REVIEW, id="old", end=70), replace(REVIEW, id="other", head="x")]
    for prev in ("old", "other"):
        assert check(replace(Q, prev=prev), rows, "round_needs:finding").block == "review"


def test_34_inline_whitespace(git, tmp_path):
    path = branch(git, tmp_path)
    before = patch(git)
    edit(git, path, path.read_bytes().replace(b"a b", b"ab"))
    check(Q, [work(), work(1, before=before, after=patch(git)), REVIEW], 2)


def test_35_moving_main(git, tmp_path):
    branch(git, tmp_path)
    before = patch(git)
    git("switch", "-q", "main")
    edit(git, tmp_path/"other", b"more")
    git("switch", "-q", "topic")
    check(Q, [work(), work(1, before=before, after=patch(git)), REVIEW], 1)


def test_digest_modes_and_binary_ids(git, tmp_path):
    path = branch(git, tmp_path)
    before = patch(git)
    git("update-index", "--chmod=+x", "f")
    git("commit", "-qm", "mode")
    assert before != patch(git)
    edit(git, path, b"\0binary")
    first = patch(git)
    edit(git, path, b"\0changed")
    assert first != patch(git)


def test_37_squash_two_exact_heads():
    other = replace(BATCH, pr=42, head="other")
    for landing in (BATCH, other):
        check(replace(Q, pr=landing.pr, prev=None), [work(pr=landing.pr, head=landing.head)], 0,
              replace(F, landings=(BATCH, other)))
    check(Q, history(1), 2, replace(F, landings=(replace(BATCH, head="wrong"),)))


def test_38_staging_only_then_on_base():
    check(Q, history(0), 1, replace(F, landings=(replace(BATCH, on_base=False),)))
    check(Q, history(0), 0, replace(F, landings=(replace(BATCH, carrier=None),)))


def test_39_finished_after_merge():
    check(Q, [work(), work(2, end=51), REVIEW], 3, replace(F, landings=(BATCH,)))


def test_39_last_two_writers_span_landing():
    rows = history(4) + [work(5, end=51)]
    facts = replace(F, landings=(BATCH,))
    check(Q, rows, 6, facts)
    for family in ("a", "b"):
        check(Q, rows, "round_needs:family", replace(facts, family=family))


def test_40_external_even_signed():
    check(replace(Q, risk=3, issue=9, prohibited="external"), history(2),
          "held", replace(F, signature=SIG))


def test_41_unreadable_receipt_or_canary():
    for hold in ("unreadable", "canary"):
        check(Q, [work(hold=hold)], "held")


def test_44_edited_design():
    check(replace(Q, design=replace(D, current="edited")), history(4), "round_needs:design_ref")


def test_45_no_family():
    assert "signed" in check(Q, history(5), "round_needs:family",
                             replace(F, families=("a", "b"))).action


def test_49_missing_digest():
    assert check(Q, [work(after=None)], "held").block == "root"


def test_50_zero_grant():
    check(replace(Q, automatic=True), history(0), "round_needs:coordinator",
          replace(F, limits=(3, 2, 0)))


def test_51_same_pr_no_parent():
    check(replace(R, pr=41), history(6), "rounds_spent")


def test_53_legacy_hold():
    check(T, [replace(work(hold="denied"), step=None), REVIEW], "held")


def test_55_takeover_next_four():
    check(replace(Q, pr=42, prev="r2"), history(6)+[takeover(), replace(
        REVIEW, pr=42, build="second", id="r2")], 4, replace(F, joined=("root",)))


def test_57_join_four_legacy_fixes():
    rows = [replace(row, step=None) for row in history(4)] + [work(id="other", build="other", pr=42)]
    facts = replace(F, joined=("other",))
    check(Q, rows, "round_needs:design_ref", facts)
    check(replace(Q, design=D), rows, 5, facts)


@pytest.mark.parametrize("category", ["external", "irreversible", "excluded"])
def test_58_separation(category):
    rows = history(2)+[work(1, id="restricted", prohibited=category)]
    check(replace(Q, prohibited=category), rows, "held")
    check(replace(T, prohibited=category), rows, "held")
    check(T, rows, "held")
    separated = replace(T, design=replace(D, separated=True))
    check(separated, rows, 3)
    check(separated, rows+[work(1, id="held", hold="denied")], "held")


@pytest.mark.parametrize("risk", [2, 3])
@pytest.mark.parametrize("invalid", [{"current": "edited"}, {"reviewer": "a"}, {"id": "used"},
                                     {"takeover": "other"}, {"approved": ""}, {"id": ""}])
def test_58_invalid_design_cannot_establish_separation(risk, invalid):
    rows = [work(prohibited="excluded", design_id="used"), REVIEW]
    q = replace(T, risk=risk, prev=None, design=replace(D, separated=True, **invalid))
    answer = check(q, rows, "held")
    assert answer.block == "excluded" and "separation" in answer.action


def test_59_lost_then_recovered():
    rows = [work(after=None, end=400)]
    assert check(T, rows, "held", replace(F, now=3999)).actor == "crew"
    answer = check(T, rows, "held")
    assert answer.block == "root" and answer.actor == "coordinator" and "Alfred" in answer.action
    check(T, [work(settled=False), REVIEW], "held")
    check(T, [work(), REVIEW], 3)


def test_timeout_reservations_require_same_head_proof():
    row = work(3, prev="review", finding=Q.finding, after="a", start_head="h")
    check(Q, history(2)+[row], 3)
    check(Q, history(2)+[replace(row, start_head=None)], "round_needs:finding")
    check(Q, history(2)+[replace(row, start_head="other")], "round_needs:finding")
    check(Q, history(2)+[replace(row, settled=False)], "held")
    check(Q, history(2)+[replace(row, after=None)], "held")


def test_60_single_action_and_actor():
    def expect(code, actor, action, q=Q, rows=None, **facts):
        answer = check(q, history(2) if rows is None else rows, code, replace(F, **facts))
        assert answer.actor == actor and answer.action == action, answer

    crew, coord = "crew", "coordinator"
    refer = "Stop and refer to Alfred for closure or a design decision"
    for reason in ("policy", "STOP", "PARK", "HOLD", "owner", "safety", "conflict", "canary"):
        expect("held", crew, f"Stop affected work until cleared by {reason}", hold=reason)
    for reason, actor, action in [
        ("github", crew, "Retry the required read on recovery"),
        ("suspended", "Alfred", "Decide the disposition of the posted list"),
        ("pending", coord, "Seek the owner's decision through Alfred"),
        ("denied", coord, "Stop work covered by the denial"),
        ("unreadable", "Alfred", "Restore the authoritative receipt and enforce its disposition"),
    ]:
        expect("held", actor, action, hold=reason)
    expect("held", coord, "Obtain Alfred's fresh single-use signature bound to project, issue, "
           "PR, root, review, head and task for at most 48 hours", replace(Q, risk=3))
    expect("held", coord, "Submit a reversible internal takeover with a new independently "
           "approved design confirming complete separation", replace(Q, prohibited="external"))
    expect("held", coord, refer, replace(Q, prohibited="excluded"), impossible=True)
    expect("held", crew, "Retry evidence recovery at each request", rows=[work(end=None, after=None)])
    expect("held", coord, "Recover and verify the evidence", rows=[work(after=None)], recoverable=True)
    expect("held", coord, refer, rows=[work(after=None)])
    pending = [work(settled=False, limit=400)]
    expect("held", crew, "Wait for writers and pushes, stopping the worker at its limit",
           rows=pending, now=3999)
    expect("held", coord, "Resolve outstanding workers, helpers and pushes", rows=pending)
    expect("held", coord, refer, rows=pending, unresolved=True)
    expect("sibling_active", crew, "Wait for this row to release its slot", rows=[work(active=True)])
    for auto, actor in [(True, coord), (False, "poster")]:
        expect("unknown_reference", actor, "Correct the reference to a valid target and repost",
               replace(Q, prev="missing", automatic=auto))
        expect("lineage_conflict", actor, "Reconcile links and PRs to one acyclic same-project "
               "build and repost", replace(Q, context_pr=42, automatic=auto))
    expect("lineage_conflict", coord, "Stop and refer the record defect to Alfred",
           rows=[work(prev="root")])
    expect("unknown_reference", coord, refer, replace(Q, prev="missing"), impossible=True)
    expect("not_authorized", "project coordinator", "Repost with the correct coordinator name "
           "from this project's coordinator session", coordinator=False)
    expect("not_authorized", coord, "Report the recognition defect to Alfred",
           coordinator=False, recognition_failed=True)
    expect("rounds_spent", coord, "Submit a takeover with a new approved design and all "
           "first-row requirements", rows=history(6))
    expect("takeovers_spent", coord, "Stop and bring the last takeover findings to Alfred "
           "for a signed disposition", replace(T, prev=None, supersedes=(43,)),
           history(6)+[takeover(), takeover("third", "second", 43)])
    expect("round_needs:design_ref", coord, "Supply a valid independently approved design_ref",
           rows=history(4))
    expect("round_needs:design_ref", coord, "Supply the independently approved step-5 design",
           rows=history(2)+[work(3, finding=Q.finding)])
    expect("round_needs:family", coord, "Seek Alfred's signed decision", rows=history(5), families=())
    expect("round_needs:family", coord, "Select an eligible provider family", rows=history(5), family="a")
    expect("round_needs:finding", coord, "Supply what failed and why", replace(Q, finding=""))
    expect("round_needs:finding", coord, "Set prev_task_id to the newest eligible assessment "
           "and repost", replace(Q, prev=None))
    expect("round_needs:finding", coord, "Request a fresh adverse review or failed test of the "
           "required head", rows=history(1)+[work(2, prev="review"), REVIEW])


def test_replay_missing_inputs_and_secret(tmp_path, capsys):
    from scripts.replay_lineage_rule import replay, write_report
    secret = "secret-do-not-print"
    path = tmp_path / "tasks.db"
    with sqlite3.connect(path) as conn:
        conn.execute("create table tasks (task_id, task_type, created_at, context, status, "
                     "pr_number, receipt_id, status_changed_at, verdict, dispatch_agent, result_posted_at)")
        conn.execute("insert into tasks values (?,?,?,?,?,?,?,?,?,?,?)",
                     ("missing", "implement", 99, json.dumps({"repo": "x", "risk_tier": 1,
                       "result_commit": "1"*40, "worktree_base_sha": "2"*40}),
                      "completed", 4, None, 100, None, None, 100))
    original = path.read_bytes()
    result = replay(path, tmp_path, [{"command": secret, "answer": secret}], 101)
    assert result["not_available"] == 2 and result["same"] == 0
    assert all(row["whole_enqueue"] == "not available" for row in result["rows"]
               if row["group"] == "refused")
    write_report({"athena": result}, tmp_path)
    assert path.read_bytes() == original
    assert secret not in "".join(capsys.readouterr())
    assert all(secret not in p.read_text() for p in tmp_path.glob("lineage.*"))

def test_tier_zero_and_same_pr_alias():
    rows = [work(), work(1, id="alias")]
    check(replace(R, risk=0, root="alias", pr=41), rows, 2)


def test_cross_project_and_cycle():
    check(replace(R, prev="root"), [work(repo="foreign")], "lineage_conflict")
    check(replace(R, root="next", prev="next"), [], "lineage_conflict")
    check(replace(R, pr=41), [work(parents=("second",)), takeover()], "lineage_conflict")
    check(replace(R, pr=41, root="other"),
          [work(), work(id="other", build="other", pr=42)], "lineage_conflict")


def test_latest_failed_test_and_used_finding():
    rows = history(2) + [replace(REVIEW, kind="test", end=90, id="failed")]
    check(Q, rows, "round_needs:finding")
    check(replace(Q, prev="failed"), rows, 3)
    check(replace(Q, prev="failed"), rows+[work(2, id="used", finding=Q.finding)],
          "round_needs:finding")


def test_no_work_does_not_release_finding_on_different_head():
    row = work(3, prev="retired", finding=Q.finding, after="a", start_head="old", head="old")
    check(Q, history(2)+[row], "round_needs:finding")
    check(Q, history(2)+[replace(row, start_head="h", head="h")], 3)


def test_automatic_ceiling_and_timed_out_slot():
    check(replace(Q, automatic=True), history(2), "round_needs:coordinator")
    check(Q, [work(active=True, limit=400)], "held")


def test_replay_observed_answer_and_unavailable_new_enqueue(tmp_path):
    from scripts.replay_lineage_rule import replay

    path = tmp_path/"tasks.db"
    with sqlite3.connect(path) as conn:
        conn.execute("create table tasks (task_id, task_type, created_at, context, status, "
                     "pr_number, receipt_id, status_changed_at, verdict, dispatch_agent, result_posted_at)")
    payload = {"task_id": "first", "task_type": "implement", "context": {"repo": "repo", "risk_tier": 2}}
    item = {"at": "2026-12-30T00:00:00Z", "command": json.dumps(payload),
            "answer": ('POST_FAILED {"reason":"POST_FAILED","detail":'
                       '{"error":"LINEAGE_HUMAN_GATE","reason":"UNKNOWN_LINEAGE"}}')}
    result = replay(path, tmp_path, [item], 1798640000)
    assert result["newly_admitted"] == 1
    row, = result["rows"]
    assert row["whole_enqueue"] == "refused" and row["new_whole_enqueue"] == "not available"
    payload["context"]["admission_head_sha"] = "a"*40
    result = replay(path, tmp_path, [dict(item, command=json.dumps(payload))], 1798640000)
    assert result["not_available"] == 1



def test_join_cannot_continue_past_fourteen_changed_rounds():
    rows = history(5)
    for build, pr in [("a", 42), ("b", 43)]:
        rows.extend(work(i, id=f"{build}{i}", build=build, pr=pr) for i in range(6))
    result = check(Q, rows, "rounds_spent", replace(F, joined=("a", "b")))
    assert "Alfred" in result.action


@pytest.mark.parametrize("posted, end, expected", [
    (99, 100, 1), (100, 100, 1), (None, 100, "sibling_active"),
    (101, 100, "sibling_active"), (99, 101, "sibling_active"), (99, None, "sibling_active"),
])
def test_replay_needs_human_as_of_request(tmp_path, posted, end, expected):
    from scripts.replay_lineage_rule import History, read_rows

    path = tmp_path / "tasks.db"
    with sqlite3.connect(path) as conn:
        conn.execute("create table tasks (task_id, task_type, created_at, context, status, "
                     "pr_number, receipt_id, status_changed_at, verdict, dispatch_agent, result_posted_at)")
        conn.execute("insert into tasks values (?,?,?,?,?,?,?,?,?,?,?)",
                     ("root", "implement", 90, json.dumps({"repo": "repo", "risk_tier": 2}),
                      "needs_human", 41, None, end, None, "codex", posted))
    record, = read_rows(path, 200)
    history = History(tmp_path, "main", 200)
    history.add(record, True)
    history.deltas["root"] = ("a", "b")
    row = history.row(record, 100)
    check(replace(R, pr=41), [row], expected)
    if expected == 1:
        assert (row.before, row.after, row.end) == ("a", "b", end)
    else:
        assert row.before is row.after is row.end is None


def test_replay_takeover_cannot_restart_at_zero(tmp_path):
    from scripts.replay_lineage_rule import History

    history = History(tmp_path, "main", 200)

    def add(name, pr, before, after, **ctx):
        record = {"task_id": name, "task_type": "implement", "pr_number": pr,
                  "context": {"repo": "repo", "risk_tier": 2, **ctx},
                  "status": "completed", "status_changed_at": 100,
                  "dispatch_agent": "codex", "hold": ""}
        history.add(record, True)
        history.deltas[name] = before, after
        return history.row(record, 150)

    add("first", 41, "a", "b")
    assert add("second", 42, "c", "d", supersedes={"pr_number": 41}).step == 3
    assert add("retry", 42, "d", "d").step == 4
    assert add("fix", 42, "d", "e").step == 4
    payload = {"task_id": "next", "context": {"repo": "repo", "risk_tier": 2,
               "pr_number": 42, "fix_round": 2}}
    assert history.evaluate(payload, 150, False)[:2] == (False, "round_needs:coordinator")
