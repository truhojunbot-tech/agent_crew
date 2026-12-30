"""Design v4.3 §5 and §10, PR 1. Times are seconds, heads are opaque."""
import json
import os
import sqlite3
import subprocess
from dataclasses import replace
from itertools import product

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
        assert answer.step == expected and not answer.code, answer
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
    from scripts.replay_lineage_rule import Git
    head = git("rev-parse", "topic@{1}").strip().decode()
    base = git("rev-parse", "main").strip().decode()
    assert Git(tmp_path).conflict(head, base) is True
    facts = replace(F, head=head, base=base, conflict=True, open_pr=True)
    for approved in (True, False):
        assessment = replace(REVIEW, head=head, adverse=not approved,
                             verdict="approve" if approved else "request_changes")
        rows = [work(head=head), assessment]
        result = check(Q, rows, 1, facts)
        assert result.free_pair == ((head, base) if approved else None)
        changed = work(1, before=before, after=patch(git), free_pair=result.free_pair,
                       incorporated=True, prev=assessment.id)
        check(replace(Q, prev=None), rows+[changed], 1 if approved else 2, facts)
    check(Q, [work(), work(1, before=before, after=patch(git)), REVIEW], 2)


BATCH = Landing(41, "h", 50, carrier=100, repo="repo", verified=True)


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
                     ("root", "implement", 90, json.dumps({"repo": "repo", "risk_tier": 2, "pr_number": 41}),
                      "needs_human", 41, None, end, None, "codex", posted))
    record, = read_rows(path, 200)
    history = History(tmp_path, "main", 200, repo="repo")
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

    history = History(tmp_path, "main", 200, repo="repo")

    def add(name, pr, before, after, **ctx):
        record = {"task_id": name, "task_type": "implement", "pr_number": pr,
                  "context": {"repo": "repo", "risk_tier": 2, "pr_number": pr, **ctx},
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
    assert history.evaluate(payload, 150, False)[0] is None  # no verified poster
    payload["automatic"] = True
    assert history.evaluate(payload, 150, True)[:2] == (False, "round_needs:coordinator")


def approval(**kw):
    return replace(REVIEW, adverse=False, verdict="approve", **kw)


def merge_facts(**kw):
    return replace(replace(F, open_pr=True, base="tip", conflict=True), **kw)


def second_review(**kw):
    return replace(REVIEW, id="r2", build="second", pr=42, **kw)


def test_61_repeat_declared_predecessors_only():
    rows = history(6)+[takeover(), second_review(), work(id="other", build="other", pr=43)]
    q = replace(Q, pr=42, supersedes=(41,), prev="r2")
    check(q, rows, 4)
    check(replace(q, supersedes=(41, 43)), rows, "lineage_conflict", replace(F, joined=("other",)))
    check(replace(q, root="other"), rows, "lineage_conflict")
    check(replace(q, supersedes=(42,)), rows, "lineage_conflict")


def test_61a_repeat_before_and_after_change():
    rows = history(6)+[takeover(after="a", start_head="h", prev="review")]
    for link in ({"pr": 42}, {"root": "second"}):
        q = replace(T, **link, design=replace(D, takeover="second"))
        check(replace(q, design=None), rows, "round_needs:design_ref")
        check(q, rows, 3)
        changed = history(6)+[takeover(), second_review()]
        check(q, changed, "lineage_conflict")
        check(replace(q, prev="r2"), changed, 4)
        for attempts in (rows, changed):
            check(replace(q, prev="review" if attempts is rows else "r2"),
                  [replace(attempts[0], hold="owner")]+attempts[1:], "held")


def test_62_landing_filters_targets():
    facts = replace(F, landings=(BATCH,), heads={"root": ("h", 16)})
    check(replace(T, prev=None), history(6), 0, facts)
    check(T, history(6)[:-1]+[replace(REVIEW, end=40)], 3, replace(facts, now=49))
    rows = history(6)+[work(id="second", build="second", pr=42), second_review()]
    q = replace(T, supersedes=(41, 42), prev="r2")
    check(q, rows, 3, facts)
    check(replace(q, prev=None, pr=41), rows, "lineage_conflict", facts)


def test_62a_order_and_independent_join():
    check(T, history(6)[:-1]+[replace(REVIEW, end=40)], 3,
          replace(F, now=50, landings=(BATCH,), heads={"root": ("h", 16)}))
    facts = replace(F, now=100, heads={"root": ("h", 16)}, landings=(BATCH, replace(BATCH, at=101, carrier=101)))
    check(replace(T, prev=None), history(6), 0, facts)
    other = work(6, id="other", build="other", pr=42)
    for change, expected in [({}, "rounds_spent"), ({"hold": "owner"}, "held"),
                             ({"active": True}, "sibling_active")]:
        check(Q, history(6)+[replace(other, **change)], expected, replace(facts, joined=("other",)))


def test_63_verified_base_only():
    facts = replace(F, heads={"root": ("h", 16)})
    for landing in (replace(BATCH, on_base=False), replace(BATCH, verified=False),
                    replace(BATCH, repo="other"), replace(BATCH, head="wrong")):
        check(T, history(6), 3, replace(facts, landings=(landing,)))
    check(replace(T, prev=None), history(6), 0, replace(facts, landings=(BATCH,)))


def finish():
    return replace(F, landings=(replace(BATCH, pr=42),), heads={"root": ("h", 16)})


def test_64_latest_takeover_lands():
    rows = history(6)+[takeover(admitted=20)]
    check(replace(T, prev=None), rows, 0, finish())
    check(Q, rows, 0, finish())
    check(replace(Q, pr=42, prev=None), rows, 0, finish())


def test_65_xdp_orphan_changed_predecessor():
    rows = history(6)+[takeover(admitted=20), work(1, id="after", end=60)]
    check(replace(T, design=None), rows, "round_needs:design_ref", finish())
    check(T, rows, 3, finish())
    facts = replace(finish(), heads={"root": ("new", 60)})
    rows = history(6)+[takeover(admitted=20), replace(REVIEW, id="new", head="new", end=90)]
    check(T, rows, "round_needs:finding", facts)
    check(replace(T, prev="new"), rows, 3, facts)


def test_65a_keep_late_spend_and_later_takeovers():
    rows = history(6)+[takeover(admitted=20), work(2, id="after", admitted=40, end=60)]
    check(Q, rows, 3, finish())
    rows += [takeover("third", "root", 43, admitted=100, end=110),
             takeover("fourth", "third", 44, admitted=120, end=130)]
    check(replace(T, supersedes=(44,), prev=None), rows, "takeovers_spent", finish())


def test_66_third_takeover_still_refused():
    rows = history(6)+[takeover(), takeover("third", "second", 43)]
    check(replace(T, supersedes=(43,), prev=None), rows, "takeovers_spent", merge_facts())


def test_67_approval_starts_independent_part():
    facts = replace(F, independent=True, earlier_head="h")
    q = replace(R, prev="review")
    check(q, [work(), approval()], 0, facts)
    check(q, history(0), 1, facts)


def test_68_stale_or_related_approval():
    q = replace(R, prev="review")
    rows = [work(), approval()]
    for extra, change in [([replace(REVIEW, id="later", end=90)], {}),
                          ([], {"earlier_head": "new"}), ([], {"independent": False}),
                          ([replace(REVIEW, id="unknown", adverse=False, end=90)], {})]:
        facts = replace(replace(F, independent=True, earlier_head="h"), **change)
        check(q, rows+extra, 1, facts)
    check(Q, rows, 1, replace(F, independent=True, earlier_head="h"))


def test_68a_first_request_and_used_assessment():
    rows = [work(), approval()]
    facts = replace(F, independent=True, earlier_head="h")
    q = replace(R, prev="review")
    check(q, rows, 1, replace(facts, independent=None))
    check(q, rows+[replace(REVIEW, id="tie")], 1, facts)
    check(q, rows+[replace(REVIEW, id="test", kind="test", end=90)], 1, facts)
    check(replace(q, context_pr=41), rows, 1, facts)
    check(replace(q, supersedes=(41,)), rows, 0,
          replace(facts, landings=(BATCH,), heads={"root": ("h", 10)}))
    split = check(q, rows, 0, facts)
    rows += [work(id="next", build=split.build, pr=42, prev="review"),
             replace(REVIEW, id="later", end=90)]
    check(replace(R, id="later-fix", pr=42), rows, 1, facts)
    check(replace(R, id="later-fix", pr=42), rows+[work(6)], "rounds_spent",
          replace(facts, joined=("root",)))
    answer = check(replace(q, id="another"), rows, "round_needs:finding", replace(facts, landings=(BATCH,)))
    assert answer.actor == "coordinator" and "fresh" in answer.action


def test_69_free_at_exhaustion_then_new_pair():
    rows = history(6)[:-1]+[approval()]
    facts = merge_facts()
    pair = check(Q, rows, 7, facts).free_pair
    assert pair == ("h", "tip")
    rows += [work(7, prev="review", free_pair=pair, incorporated=True), approval(id="fresh", end=90)]
    q = replace(Q, prev="fresh")
    check(q, rows, "rounds_spent", facts)
    check(q, rows, "rounds_spent", replace(facts, conflict=None))
    assert check(q, rows, 7, replace(facts, base="new")).free_pair == ("h", "new")


def test_69a_coordinator_pair_and_writer_guards():
    for n in (2, 3, 5, 6):
        rows = history(n)[:-1]+[approval()]
        assert check(Q, rows, n+1, merge_facts()).free_pair
        check(Q, rows, "not_authorized", merge_facts(coordinator=False))
    rows += [work(7, free_pair=("old", "tip"), incorporated=False)]
    check(Q, rows, "rounds_spent", merge_facts())
    check(Q, history(6)[:-1]+[approval(), takeover()], "lineage_conflict", merge_facts())
    rows = history(5)+[work(6, id="free", free_pair=("old", "tip"), incorporated=True,
                           end=50, family="c")]
    check(Q, rows, 6)
    for family in ("a", "b"):
        check(Q, rows, "round_needs:family", replace(F, family=family))


def test_70_merge_text_is_no_proof():
    for conflict in (False, None):
        check(replace(Q, finding="merge main"), history(6)[:-1]+[approval()], "rounds_spent",
              merge_facts(conflict=conflict))


def test_71_free_merge_preserves_guards():
    rows = history(6)[:-1]+[approval()]
    check(Q, rows, "held", merge_facts(hold="STOP"))
    check(Q, rows+[work(1, active=True)], "sibling_active", merge_facts())
    check(replace(Q, prohibited="external"), rows, "held", merge_facts())
    check(replace(Q, risk=3), rows, "held", merge_facts())


def test_72_free_after_same_head_no_work():
    rows = history(5)[:-1]+[approval()]
    pair = check(Q, rows, 6, merge_facts()).free_pair
    rows.append(work(6, free_pair=pair, start_head="h", after="a", prev="review"))
    assert check(Q, rows, 6, merge_facts()).free_pair == pair


def test_72a_free_retry_requires_settlement_and_new_signature():
    q = replace(Q, risk=3, issue=9)
    row = work(3, free_pair=("h", "tip"), start_head="h", after="a", prev="review")
    rows = history(2)[:-1]+[approval()]
    facts = merge_facts(signature=SIG)
    for change in ({"settled": False}, {"after": None}, {"after": "b", "incorporated": None}):
        assert check(q, rows+[replace(row, **change)], "held", facts).block == row.id
    check(q, rows+[row], "held", replace(facts, signature=replace(SIG, used=True)))
    assert check(q, rows+[row], 3, facts).free_pair


def test_73_repository_from_actual_pr(tmp_path):
    from scripts.replay_lineage_rule import History
    h = History(tmp_path, "main", 200, repo="repo")
    original = {"task_id": "root", "task_type": "implement", "pr_number": 41, "created_at": 10,
                    "context": {"repo": "issue-repo", "risk_tier": 2}, "status": "completed",
                    "status_changed_at": 20, "result_posted_at": 20, "dispatch_agent": "codex", "hold": ""}
    h.add(original, True)
    h.deltas["root"] = ("old", "new")
    assert h.row(original, 15).pr is None
    row = h.row(original, 30)
    assert row.repo == "repo"
    check(replace(R, pr=41), [row], 1)


def test_73a_bare_number_cannot_join():
    check(replace(R, pr=41), [work(repo="other")], 0)
    check(replace(R, pr=41, repo=""), [work()], "held")
    check(Q, history(0), 1, replace(F, landings=(replace(BATCH, repo="other"),)))


def test_74_one_covered_automatic_fix():
    rows = history(2)[:-1]+[replace(REVIEW, finding=Q.finding), work(3, coordinator=True)]
    q = replace(Q, automatic=True)
    facts = replace(F, coordinator=False, limits=(1,))
    assert check(q, rows, 4, facts).coverage == "fix3"
    check(q, rows, "round_needs:coordinator", replace(facts, limits=(0,)))
    check(q, rows+[work(4, coordinator=True)], "round_needs:design_ref", facts)
    refusal = check(replace(q, risk=3), rows, "held", facts)
    assert refusal.block == q.id and refusal.actor == "coordinator" and "signature" in refusal.action


def test_74a_covered_repetition_and_grant_boundaries():
    rows = history(6)+[takeover(coordinator=True, finding=Q.finding), second_review(finding=Q.finding)]
    q = replace(Q, pr=42, prev="r2", automatic=True, supersedes=(41,))
    facts = replace(F, coordinator=False, limits=(1,))
    check(q, rows, "round_needs:design_ref", facts)
    assert check(replace(q, design=D), rows, 5, facts).coverage == "second"
    check(replace(q, design=D, risk=3, issue=9), rows, "held", replace(facts, signature=SIG))
    used = work(5, id="auto", build="second", pr=42, coverage="second", automatic=True)
    later = replace(q, prev="r3", finding="new")
    for attempt in range(3):
        for history_rows in (rows+[used, replace(second_review(), id="r3", end=100)], history(2)):
            answer = check(later if used in history_rows else replace(Q, automatic=True),
                           history_rows, "round_needs:coordinator", facts)
            assert answer.actor == "coordinator"
            assert answer.action == "Review the attached assessment and submit the correction"
    check(replace(R, automatic=True), [], "round_needs:coordinator", replace(facts, limits=(0,)))
    check(replace(Q, automatic=True), history(6), "rounds_spent", facts)
    for extra in ([work(3, coordinator=True, build="other", pr=43, id="other")],
                  [work(3, coordinator=True, free_pair=("h", "tip"), incorporated=True)]):
        check(replace(Q, automatic=True), history(2)+extra, "round_needs:coordinator",
              replace(facts, joined=("other",) if extra[0].build == "other" else ()))
    reset = history(2)+[work(3, coordinator=True), work(2, id="late", end=60)]
    check(replace(Q, automatic=True), reset, "round_needs:coordinator", replace(facts, landings=(BATCH,)))


def test_75_cascade_receipt_only(tmp_path):
    from scripts.replay_lineage_rule import read_rows, request
    path = tmp_path/"tasks.db"
    with sqlite3.connect(path) as db:
        db.execute("create table tasks (task_id, task_type, created_at, context, status, "
                   "pr_number, receipt_id, status_changed_at, verdict, dispatch_agent, result_posted_at)")
        db.execute("create table authorization_receipts (task_id, receipt_id, recorded_at, issuer, "
                   "caller_provenance, caller_identity, decision, runtime_state, human_gate_state)")
        for i, origin in enumerate(("direct", "cascade")):
            ctx = {"repo": "repo", "risk_tier": 2, **({} if i else {"fix_round": 1})}
            db.execute("insert into tasks values (?,?,?,?,?,?,?,?,?,?,?)",
                       (origin, "implement", 10, json.dumps(ctx), "completed", 41, i, 20, None, None, 20))
            db.execute("insert into authorization_receipts values (?,?,?,?,?,?,?,?,?)",
                       (origin, i, 9, "agent_crew.cea.engine", origin, "agent_crew.in_process:"+origin,
                        "PROCEED", "RUN", '"NOT_REQUIRED"'))
    for row in read_rows(path, 100):
        assert request(row).automatic == (row["task_id"] == "cascade")


def test_combined_landing_repeat_approval_free_merge_and_covered_fix():
    facts = finish()
    rows = history(6)+[takeover(admitted=20, end=30), work(id="restart", end=60)]
    rows.append(replace(REVIEW, id="refuse", end=90))
    first = check(replace(T, prev="refuse"), rows, 3, facts)
    rows.append(takeover("next", "root", 43, admitted=100, end=110, coordinator=True,
                         prev="refuse", finding=Q.finding))
    assert first.parents == ("root",)
    rows.append(approval(id="ok", build="next", pr=43, end=120))
    merge = replace(R, id="merge", pr=43, prev="ok", supersedes=(41,))
    trial = replace(facts, base="tip", conflict=True, open_pr=True)
    free = check(merge, rows, 4, trial)
    assert free.free_pair == ("h", "tip")
    rows.append(work(4, id="merge", build="next", pr=43, end=130, prev="ok",
                     free_pair=free.free_pair, incorporated=True, coordinator=True, family="c"))
    rows.append(replace(REVIEW, id="fix", build="next", pr=43, end=140, finding="different"))
    auto = replace(merge, id="covered", prev="fix", automatic=True)
    launch = replace(trial, coordinator=False)
    result = check(auto, rows, 4, launch)
    assert result.coverage == "next"
    check(replace(auto, risk=3), rows, "held", launch)
    check(auto, rows+[work(id="busy", active=True)], "sibling_active", launch)
    check(auto, rows+[work(id="stop", hold="STOP")], "held", launch)
    rows.append(work(4, id="covered", build="next", pr=43, end=150, automatic=True,
                     coverage="next", prev="fix", finding="different"))
    for step in (5, 6):
        review = replace(REVIEW, id=f"r{step}", pr=43, build="next", end=150+step*2)
        rows.append(review)
        q = replace(merge, id=f"charge{step}", prev=review.id, finding=review.id, design=D)
        check(q, rows, step, facts)
        rows.append(work(step, id=q.id, pr=43, build="next", end=review.end+1, prev=review.id))
    check(replace(merge, id="extra", prev=None), rows, "rounds_spent", facts)
    rows.append(takeover("last", "next", 44, admitted=200, end=210))
    check(replace(T, id="again", supersedes=(44,), prev=None), rows, "takeovers_spent", facts)


def test_table_b_right_refusals():
    check(replace(R, pr=41), [work(active=True)], "sibling_active")
    check(T, [work(hold="owner"), REVIEW], "held")
    check(Q, history(2)+[work(3, prev="review", automatic=True)], "round_needs:finding")
    rows = history(6)+[takeover()]+[work(i, build="second", pr=42, id=f"f{i}") for i in range(4, 7)]
    check(replace(R, pr=42), rows, "rounds_spent")
    check(replace(R, pr=41), history(6)+[work(7)], "rounds_spent")
    check(T, history(6)+[work(1, id="live", prohibited="external")], "held")


def test_launch_reservations_and_outside_uses():
    rows = history(6)[:-1]+[approval()]
    own = work(7, id=Q.id, prev="review", active=True, free_pair=("h", "tip"))
    facts = merge_facts(prior=(own,))
    assert check(Q, rows, 7, facts).free_pair == own.free_pair
    check(Q, rows, "rounds_spent", replace(facts, base="moved"))
    check(Q, rows, "rounds_spent", replace(facts, prior=(replace(own, id="someone"),)))
    check(Q, rows, "rounds_spent", replace(facts, head="moved", heads={"root": ("h", 10)}))
    check(Q, rows, "rounds_spent", replace(facts, open_pr=False))
    check(Q, rows, "rounds_spent", replace(facts, base=""))
    check(T, history(6), 3, replace(F, landings=(BATCH,), heads={"root": ("h", None)}))
    check(T, history(6), 3, replace(F, landings=(BATCH,)))
    grant = work(3, coordinator=True)
    rows = history(2)[:-1]+[grant, replace(REVIEW, finding="cause")]
    q = replace(Q, automatic=True)
    own = replace(own, coverage=grant.id, free_pair=None)
    assert check(q, rows, 4, replace(F, prior=(own,))).coverage == grant.id
    check(q, rows, "round_needs:coordinator", replace(F, prior=(replace(own, id="someone"),)))


def test_replay_files_and_historical_git_relations(tmp_path, git):
    from scripts.replay_lineage_rule import Git, inputs
    branch(git, tmp_path)
    earlier = git("rev-parse", "HEAD").strip().decode()
    tip = git("rev-parse", "main").strip().decode()
    reader = Git(tmp_path)
    assert reader.independent("later", tip, "topic", earlier, tip)
    assert not reader.independent("topic", tip, "topic", earlier, tip)
    edit(git, tmp_path/"new", b"extra")
    new = git("rev-parse", "HEAD").strip().decode()
    assert not reader.independent("later", new, "topic", earlier, tip)
    assert reader.contains(new, tip)
    assert reader.conflict(new, tip) is False
    assert reader.conflict(new, None) is None
    data = tmp_path/"inputs.json"
    data.write_text(json.dumps({"athena": [{"pr": 41, "head": earlier, "time": 50, "carrier": 88}]}))
    assert inputs(data, "athena", "repo") == (replace(BATCH, carrier=88, head=earlier),)
    data.write_text(json.dumps({"athena": ["task"]}))
    assert inputs(data, "athena", "repo", posters=True) == {"task"}
    assert not inputs(data, "alfred", "repo", posters=True)


def test_replay_keeps_first_classification_and_delays_later_facts(tmp_path, monkeypatch):
    from scripts.replay_lineage_rule import History

    h = History(tmp_path, "main", 200, repo="repo", posters={"split"})
    monkeypatch.setattr(h.git, "tip", lambda *_: "tip")
    monkeypatch.setattr(h.git, "independent", lambda *args: args == ("new", "start", "old", "h", "tip"))

    def record(tid, start, end, pr, kind="implement", branch="old", **context):
        return {"task_id": tid, "task_type": kind, "created_at": start, "branch": branch,
                "context": {"repo": "repo", "risk_tier": 2, **context}, "pr_number": pr,
                "status": "completed", "status_changed_at": end, "result_posted_at": end,
                "dispatch_agent": "codex", "hold": "", "automatic": False}

    old = record("old", 5, 10, 41, result_commit="h")
    h.add(old, True)
    h.deltas["old"] = ("a", "b")
    assert not h.prs
    review = record("approval", 15, 20, 41, "review", pr_number=41, reviewed_sha="h")
    review["verdict"] = "approve"
    h.add(review, True)
    assert h.row(review, 18).verdict == ""
    later = record("later", 21, 60, 41, "review", pr_number=41, reviewed_sha="h")
    later["verdict"] = "request_changes"
    h.add(later, True)
    new = record("split", 30, 50, 42, branch="new", admission_head_sha="start",
                 prev_task_id="approval", result_commit="other")
    h.add(new, True)
    h.deltas["split"] = ("a", "c")
    assert h.row(new, 40).pr is None
    assert h.row(new, 65).build == "split"
    assert h.row(later, 65).adverse
    after = record("after", 70, 80, 42, pr_number=42)
    assert h.evaluate(after, 70, True)[:2] == (True, "step 1")
    assert h.decisions["after"].build == "split"


def test_replay_lists_both_outcomes_with_blocker(tmp_path):
    from scripts.replay_lineage_rule import replay, write_report

    path = tmp_path/"tasks.db"
    with sqlite3.connect(path) as db:
        db.execute("create table tasks (task_id, task_type, created_at, context, status, "
                   "pr_number, receipt_id, status_changed_at, verdict, dispatch_agent, result_posted_at)")
        for i, ctx in enumerate(({}, {"prev_task_id": "first"})):
            db.execute("insert into tasks values (?,?,?,?,?,?,?,?,?,?,?)",
                       (("first", "second")[i], "implement", 1798588801+i,
                        json.dumps({"repo": "repo", "risk_tier": 2, **ctx}), "completed", 41,
                        None, 1798588880, None, None, 1798588880))
    item = {"at": "2026-12-30T00:00:00Z", "number": 7, "answer": '{"error":"LINEAGE_HUMAN_GATE"}',
            "command": json.dumps({"task_id": "new", "task_type": "implement",
                                   "context": {"repo": "repo", "risk_tier": 2}})}
    result = replay(path, tmp_path, [item], 1798640000, posters={"first", "second"})
    assert result["newly_admitted"] == result["newly_refused"] == 1
    write_report({"agent_crew": result}, tmp_path)
    report = (tmp_path/"lineage.md").read_text()
    assert "| `saved-7` | admitted |" in report
    assert "| `second` | sibling_active | first |" in report


def small_histories():
    """All prefixes of length 0–3 after the initial change. Reserve row 5 for a probe.

    Names follow takeover order. Landings are facts between rows. A hold
    can be applied to any live row by the property test below.
    """
    actions = ("work", "auto", "coord", "idle-auto", "idle-coord", "review", "approve",
               "free", "idle-free", "takeover", "idle-takeover", "land")
    for length in range(4):
        for word in product(actions, repeat=length):
            rows, landings = [work(head="root")], []
            builds = ["root"]
            live = ["root"]
            step, unspent = 1, False
            for i, action in enumerate(word, 1):
                at = 10 + 10*i
                idle = action.startswith("idle-")
                kind = action.removeprefix("idle-")
                if kind == "land":
                    if not step or unspent:
                        break
                    landings.append(replace(BATCH, pr=40+len(builds), head=builds[-1], at=at))
                    live, step = [builds[-1]], 0
                    continue
                if kind == "takeover":
                    if len(builds) == 3 or unspent:
                        break
                    builds.append(f"build{i}")
                    live.append(builds[-1])
                    step, unspent = 3, idle
                elif unspent and kind not in ("review", "approve"):
                    break
                build = builds[-1]
                pr = 40+len(builds)
                if kind in ("review", "approve"):
                    row = REVIEW if kind == "review" else approval()
                    rows.append(replace(row, id=f"r{i}", pr=pr, build=build, head=build,
                                        end=at, finding=f"cause{i}"))
                    continue
                row = work(step, id=build if kind == "takeover" else f"w{i}", build=build,
                           parents=(builds[-2],) if kind == "takeover" else (), pr=pr,
                           admitted=at-1, end=at, head=build, start_head=build if idle else "old",
                           after="a" if idle else "b", automatic=kind == "auto",
                           coordinator=kind in ("coord", "takeover", "free"),
                           free_pair=(build, "tip") if kind == "free" else None, incorporated=True)
                rows.append(row)
                if not idle and kind != "free":
                    step += 1
            else:
                facts = merge_facts(head=builds[-1], landings=tuple(landings), independent=True,
                                    earlier_head=builds[-1], heads={b: (b, 10) for b in builds})
                # Enumerate partitions of builds into PRs, including a return
                # to the original PR after a takeover on a different PR.
                for layout in product(*(range(i+1) for i in range(len(builds)))):
                    if max(layout)+1 != len(set(layout)):
                        continue
                    prs = dict(zip(builds, (41+n for n in layout)))
                    history_rows = [replace(r, pr=prs[r.build]) for r in rows]
                    events = tuple(replace(e, pr=prs[e.head]) for e in landings)
                    yield (word, layout), history_rows, replace(facts, landings=events), live, unspent


def test_generated_lineage_properties():
    counts, failures, examples = {}, {}, {}

    def verify(prop, ok, detail, actual):
        counts[prop] = counts.get(prop, 0) + 1
        if not ok:
            failures[prop] = failures.get(prop, 0) + 1
            examples.setdefault(prop, (word, detail, actual))

    histories = 0
    for word, rows, facts, live, unspent in small_histories():
        histories += 1
        build, pr = rows[-1].build, rows[-1].pr
        reviews = [r for r in rows if r.kind == "review" and r.build == build]
        prev = reviews[-1].id if reviews else None
        manual = replace(Q, pr=pr, prev=prev, design=replace(D, takeover=build))
        auto = replace(manual, automatic=True)
        automatic = replace(facts, coordinator=False)
        for q, observation in ((manual, facts), (auto, automatic)):
            expected = decide(q, rows, observation)
            # P1. Same repository and tip, separate PR. Check both ways the
            # reader can supply the reservation, even when it is unsettled.
            if len(facts.heads) < 3:
                for state, outside in product(("pending", "failed", "spent", "held"), (True, False)):
                    active = state == "pending"
                    pair = (build if state == "spent" else "else", "tip")
                    other = work(4, id="other", build="other", pr=99, free_pair=pair,
                                 active=active, settled=not active,
                                 hold="owner" if state == "held" else "", design_id=D.id,
                                 incorporated=None if active else state == "spent")
                    extra = [] if outside else [other]
                    observed = replace(observation, prior=(other,)) if outside else observation
                    actual = decide(q, rows+extra, observed)
                    verify("P1", actual == expected, (state, outside, expected), actual)

            # P3. Equal digests release the pair and do not charge a step
            # or affect automatic limits. Keep the declaration of a takeover.
            for i, row in enumerate(rows):
                if row.kind == "implement" and row.before == row.after and not row.parents:
                    reduced = rows[:i]+rows[i+1:]
                    without = decide(q, reduced, observation)
                    verify("P3", expected == without, (row.id, without), expected)
                    if q.automatic and row.coordinator and not unspent:
                        fresh = replace(REVIEW, id="fresh", build=build, pr=pr, head=build, finding="new")
                        retry = replace(q, prev=fresh.id)
                        actual = decide(retry, rows+[fresh], observation)
                        without = decide(retry, reduced+[fresh], observation)
                        verify("P3", actual == without, ("fresh", without), actual)

        # P6. Extend every active takeover with real decisions through
        # exhaustion. A shared number must neither reopen nor skip a step.
        if len(live) > 1:
            extended = rows.copy()
            charged = sum(r.kind == "implement" and r.build == build and not r.free_pair
                          and r.before != r.after for r in rows)
            for number in range(charged, 5):
                source = live[-2] if number == 0 else build
                source_pr = next(r.pr for r in rows if r.build == source)
                review = replace(REVIEW, id=f"review{number}", build=source, head=source,
                                 pr=source_pr, end=100+number*2)
                extended.append(review)
                q = replace(manual, prev=review.id, id=f"charge{number}", finding=review.id)
                answer = decide(q, extended, facts)
                if number == 4:
                    code = "takeovers_spent" if len(live) == 3 else "rounds_spent"
                    verify("P6", answer.code == code, code, answer)
                    successor = decide(replace(T, prev=review.id, supersedes=(pr,)), extended, facts)
                    ok = (successor.code == "takeovers_spent" if len(live) == 3 else
                          successor.step == 3 and successor.parents == (build,))
                    verify("P6", ok, "takeover limit", successor)
                    break
                ok = answer.step == number+3 and answer.build == build and not answer.free_pair
                verify("P6", ok, number+3, answer)
                if not ok:
                    break
                extended.append(work(answer.step, id=q.id, build=build, pr=pr, head=build,
                                     prev=review.id, finding=q.finding, end=review.end+1))

        # P2. Land the latest changed takeover, then vary each side in turn.
        if len(live) > 1 and not unspent:
            event = replace(BATCH, pr=pr, head=build, at=50)
            landed = replace(facts, landings=(*facts.landings, event))
            for side, other in product(live, repeat=2):
                if side == other:
                    continue
                side_pr = next(r.pr for r in rows if r.build == side)
                other_pr = next(r.pr for r in rows if r.build == other)
                # Only the newest build owns a shared number. Name older
                # sides explicitly when probing a finished declaration.
                shared = any(r.pr == side_pr and r.build != side for r in rows)
                q = replace(R, root=side) if shared else replace(R, pr=side_pr)
                expected = decide(q, rows, landed)
                for step, held in ((0, ""), (1, ""), (0, "owner")):
                    after = work(step, id="later", pr=other_pr, build=other, head="new",
                                 admitted=55, end=60, hold=held)
                    actual = decide(q, rows+[after], landed)
                    verify("P2", actual == expected, (side, other, step, held, expected), actual)

        if unspent:
            parent = live[-2]
            eligible = [r for r in rows if r.build == parent and r.adverse]
            if eligible:
                right = eligible[-1].id
                # P3. The declaration survives a failed takeover but cannot
                # authorize an automatic first change.
                actual = decide(replace(auto, prev=right), rows, automatic)
                verify("P3", actual.code == "round_needs:coordinator", "idle takeover", actual)
                # P4. A citation on the destination must not select its head.
                for repeat in ((), (parent,)):
                    for citation in (None, right, *(r.id for r in reviews)):
                        q = replace(manual, prev=citation, supersedes=repeat)
                        actual = decide(q, rows, facts)
                        ok = actual.step == 3 if citation in (None, right) else (
                            actual.code == "round_needs:finding" and actual.block == right)
                        verify("P4", ok, (citation, right), actual)

        # P5. Exercise each position in the live chain, including a cited
        # approval with no independent PR or root link on the new request.
        for i, row in enumerate(rows):
            if row.build not in live:
                continue
            held = rows.copy()
            held[i] = replace(row, hold="unreadable")
            queries = [replace(R, pr=pr)]
            if row.verdict == "approve" and row.build == build:
                queries.append(replace(R, prev=row.id))
            for q in queries:
                actual = decide(q, held, facts)
                verify("P5", actual.code == "held" and actual.block == row.id, (row.id, q.pr), actual)

    print(f"{histories} histories, checks {counts}, failures {failures}")
    assert histories == 2265
    assert set(counts) == {"P1", "P2", "P3", "P4", "P5", "P6"}
    assert not examples, "\n".join(f"{p} {examples[p]}" for p in sorted(examples))


def test_replay_reads_prior_pairs_only_for_requested_pr(tmp_path, monkeypatch):
    from scripts.replay_lineage_rule import History

    h = History(tmp_path, "main", 200, repo="repo")
    monkeypatch.setattr(h.git, "tip", lambda *_: "tip")
    for pr in (41, 99):
        tid = f"merge-{pr}"
        h.decisions[tid] = Decision(step=3, build=tid, free_pair=("old", "tip"))
        h.add({"task_id": tid, "task_type": "implement", "created_at": 10,
               "context": {"repo": "repo", "risk_tier": 2, "pr_number": pr}}, True)
    reads = []

    def observe(record, at):
        reads.append(record["task_id"])
        return work(id=record["task_id"], build=record["build"], pr=record["context"]["pr_number"])

    monkeypatch.setattr(h, "row", observe)
    for pr in (41, 99):
        reads.clear()
        h.evaluate({"task_id": "follow", "context": {"repo": "repo", "risk_tier": 2,
                    "pr_number": pr}}, 100, False)
        assert reads == [f"merge-{pr}"]


def test_replay_after_landing_counts_only_the_requested_side(tmp_path):
    from scripts.replay_lineage_rule import History

    h = History(tmp_path, "main", 200, repo="repo", landings=finish().landings)

    def add(tid, pr, at, decision):
        h.decisions[tid] = decision
        h.deltas[tid] = ("a", "b")
        h.add({"task_id": tid, "task_type": "implement", "created_at": at,
               "context": {"repo": "repo", "risk_tier": 2, "pr_number": pr, "result_commit": "h"},
               "dispatch_agent": "codex", "automatic": False, "status": "completed",
               "result_posted_at": at+1, "status_changed_at": at+1}, True)

    add("root", 41, 10, Decision(step=0, build="root"))
    add("second", 42, 20, Decision(step=3, build="second", parents=("root",)))
    add("later", 41, 60, Decision(step=1, build="root"))
    payload = {"task_id": "follow", "context": {"repo": "repo", "risk_tier": 2, "pr_number": 42}}
    assert h.evaluate(payload, 100, False) == (True, "step 0", 0)
    h.deltas["later"] = ("a", None)
    assert h.evaluate(payload, 100, False) == (True, "step 0", 0)
    payload["context"]["pr_number"] = 41
    assert h.evaluate(payload, 100, False)[0] is None


def test_no_work_does_not_return_admitted_coverage():
    grant = work(3, coordinator=True)
    review = replace(REVIEW, finding="cause")
    attempt = work(4, after="a", start_head="h", automatic=True, coverage=grant.id, prev=review.id)
    rows = history(2)[:-1]+[grant, review, attempt]
    check(replace(Q, automatic=True), rows, "round_needs:coordinator", replace(F, coordinator=False))


@pytest.mark.parametrize("depth", (1, 2))
@pytest.mark.parametrize("link", ({"pr": 41}, {"context_pr": 41}))
def test_78_shared_pr_continues_latest_takeover(depth, link):
    rows = history(6)+[takeover(pr=41)]
    if depth == 2:
        rows.append(takeover("third", "second", 41))
    newest = rows[-1].build
    rows.append(replace(REVIEW, id="refusal", build=newest, end=100))
    q = replace(R, prev="refusal", finding="new cause", **link)
    assert check(q, rows, 4).build == newest
    check(replace(q, root="root"), rows, "lineage_conflict")


def test_78a_shared_pr_supersedes_only_the_latest_build():
    rows = history(6)+[takeover(pr=41), replace(second_review(), pr=41)]
    q = replace(T, prev="r2")
    assert check(q, rows, 3).parents == ("second",)
    check(replace(T, prev=None), rows+[takeover("third", "second", 41)], "takeovers_spent")
    check(replace(R, pr=41), [work(), work(id="other", build="other")], "lineage_conflict")
    check(replace(T, prev=None), [work(), work(id="other", build="other")], "lineage_conflict")
    cycle = [work(parents=("second",)), takeover(pr=41)]
    check(replace(R, pr=41), cycle, "lineage_conflict")
    check(replace(T, prev=None), cycle, "lineage_conflict")
    # Even after a landing releases the closure, the declaration identifies the PR.
    check(replace(R, pr=41), [work(), takeover(pr=41, admitted=11)], 0,
          replace(F, landings=(BATCH,)))
    indirect = [work(), takeover(), takeover("third", "second", 41)]
    assert check(replace(Q, prev="r3"), indirect+[replace(REVIEW, id="r3", build="third")], 4).build == "third"


@pytest.mark.parametrize("pr", (None, 41))
@pytest.mark.parametrize("kind,status", (("review", "completed"), ("test", "cancelled"), ("test", "queued")))
def test_79_assessment_link_stays_on_own_build(pr, kind, status):
    row = replace(approval(), kind=kind, verdict="approve" if kind == "review" else "",
                  active=status == "queued", end=None if status == "queued" else 80)
    answer = check(replace(R, prev=row.id, pr=pr), [work(), row], 1)
    assert answer.build == "root"


def test_80_nested_cause_is_the_same_finding():
    from scripts.replay_lineage_rule import request

    def read(**fields):
        return request({"task_id": "next", "context": {"risk_tier": 2, "pr_number": 41,
                       "prev_task_id": "review", **fields}}, "repo")

    cause = {"observed": "bad output", "root_cause": "off by one"}
    nested = {"failure_rca": cause}
    q = read(technical_extra_round=nested)
    assert q.finding == read(failure_rca=cause).finding
    check(q, history(2), 3)
    other = {"observed": "other", "root_cause": "different"}
    assert read(failure_rca=other, technical_extra_round=nested).finding == read(failure_rca=other).finding
    assert read(finding="first", technical_extra_round=nested).finding == read(finding="first").finding
    check(read(technical_extra_round={"failure_rca": {"observed": "why?"}}), history(2),
          "round_needs:finding")


def replay_record(tid, at, *, kind="implement", repo="repo", pr=41, **fields):
    return {"task_id": tid, "task_type": kind, "created_at": at, "status": "completed",
            "context": {"repo": repo, "pr_number": pr, "risk_tier": 2, **fields},
            "status_changed_at": at+1, "result_posted_at": at+1, "pr_number": pr,
            "dispatch_agent": "codex", "automatic": False, "verdict": None}


@pytest.mark.parametrize("kind", ("review", "test"))
def test_81_stored_root_row_alias(tmp_path, kind):
    from scripts.replay_lineage_rule import History

    h = History(tmp_path, "main", 200, repo="repo")
    h.add(replay_record("root", 10), True)
    h.deltas["root"] = ("a", "b")
    h.add(replay_record("alias", 20, kind=kind, prev_task_id="root"), True)
    h.add(replay_record("child", 30, kind="test", pr=None, lineage_root_task_id="alias"), True)
    assert h.ids["child"]["build"] == "root"
    q = replay_record("next", 40, pr=None, lineage_root_task_id="alias")
    for stored in (False, True):
        assert h.evaluate(q, 40, stored)[:2] == (True, "step 1")
        assert h.last.build == "root"
    foreign = replay_record("foreign", 50, repo="other", pr=None, lineage_root_task_id="alias")
    assert h.evaluate(foreign, 50, True)[0] is False
    assert h.last.code == "lineage_conflict"
    h.add(foreign, True)
    assert h.ids["foreign"]["build"] != "root"


def test_82_ancestor_landing_on_same_pr_only(tmp_path, git):
    from scripts.replay_lineage_rule import History

    branch(git, tmp_path)
    old = git("rev-parse", "HEAD").strip().decode()
    edit(git, tmp_path/"later", b"next")
    new = git("rev-parse", "HEAD").strip().decode()
    for head, landed, pr, expected in [(old, new, 41, 0), (new, old, 41, 1),
                                       (old, "f"*40, 41, 1), (old, new, 42, 1)]:
        event = replace(BATCH, head=landed, pr=pr)
        h = History(tmp_path, "main", 200, repo="repo", landings=(event,))
        h.add(replay_record("root", 10, result_commit=head), True)
        h.deltas["root"] = ("a", "b")
        q = replay_record("next", 60)
        assert h.evaluate(q, 49, False)[:2] == (True, "step 1")
        assert h.evaluate(q, 60, False)[:2] == (True, f"step {expected}")


@pytest.mark.parametrize("cascade", (False, True))
def test_83_automatic_successor_poster_evidence(tmp_path, cascade, monkeypatch):
    from scripts import replay_lineage_rule as reader

    h = reader.History(tmp_path, "main", 200, repo="repo")
    for i in range(3):
        tid = f"work{i}"
        h.add(dict(replay_record(tid, 10*i+1, result_commit="h"), automatic=cascade), True)
        h.deltas[tid] = ("a", "b")
    review = replay_record("refusal", 40, kind="review", reviewed_sha="h")
    h.add(dict(review, verdict="request_changes", findings='["cause"]'), True)
    q = dict(replay_record("auto", 50, prev_task_id="refusal", admission_head_sha="h"),
             automatic=True, admission_pr_open=True, branch="topic")
    result = h.evaluate(q, 50, True)
    if cascade:
        assert result[:2] == (False, "round_needs:coordinator")
    else:
        assert result[0] is None and "missing poster proof" in result[1] and "work2" in result[1]
        h.posters = {"work2"}
        assert h.evaluate(q, 50, True)[:2] == (True, "step 3")
        h.posters = set()
        monkeypatch.setattr(reader, "History", lambda *args, **kwargs: h)
        monkeypatch.setattr(reader, "read_rows", lambda *args: [q])
        report = reader.replay(tmp_path/"tasks.db", tmp_path, [], 200)
        assert report["not_available"] == 1 and report["rows"][0]["block"] == "work2"


def test_athena1538_missing_cancelled_attempt_end(tmp_path):
    from scripts.replay_lineage_rule import History

    h = History(tmp_path, "main", 200, repo="repo")
    tid = "fix-review-athena1538-part2-design-cl-r0-r1"
    h.add(dict(replay_record(tid, 10), status="cancelled", status_changed_at=0, result_posted_at=None), True)
    result = h.evaluate(replay_record("athena1538-3src-search-cx", 60), 60, True)
    assert result[0] is None and "status_changed_at" in result[1] and tid in result[1]
    assert h.block == tid


def test_replay_names_missing_facts_without_saved_payload_text(tmp_path, monkeypatch):
    from scripts import replay_lineage_rule as reader

    monkeypatch.setattr(reader, "read_rows", lambda *args: [])
    saved = []
    for fields in ({}, {"risk_tier": 2, "supersedes": [["private text"]]}):
        payload = {"task_id": "private id", "task_type": "implement", "context": {"repo": "repo", **fields}}
        saved.append({"at": "2026-12-30T00:00:00Z", "number": len(saved),
                      "answer": '{"error":"LINEAGE_HUMAN_GATE"}', "command": json.dumps(payload)})
    result = reader.replay(tmp_path/"tasks.db", tmp_path, saved, 1798640000)
    assert result["not_available"] == 2
    assert [r["reason"] for r in result["rows"]] == ["missing risk_tier", "missing or invalid supersedes"]
    assert "private" not in json.dumps(result)
