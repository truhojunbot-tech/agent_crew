"""#1368: the premerge gate reads crew verdicts posted as GitHub PR reviews too."""

import pytest

from scripts import premerge_gate as gate


HEAD = "a" * 40
OLD = "b" * 40


def _pr(number=7, sha=HEAD):
    return {"number": number, "head": {"sha": sha, "repo": {"full_name": gate.REPO}}}


def _comment(body, second, cid=None):
    return {"body": body, "id": cid or second, "created_at": f"2026-12-22T00:00:{second:02d}Z",
            "author_association": "OWNER", "user": {"login": "truhojunbot-tech"}}


def _comment_verdict(verdict, sha, second):
    label = "✅ approve" if verdict == "approve" else "🔄 request_changes"
    return _comment(f"[agent_crew review] verdict: {label}\n\n**Summary:** PR #7\n\n"
                    f"> reviewed head: {sha}\n> reviewer: codex | task: review-7", second)


def _review(body, second, commit_id=HEAD, association="OWNER", rid=None):
    return {"body": body, "id": rid or 6451327500 + second, "commit_id": commit_id,
            "submitted_at": f"2026-12-22T00:00:{second:02d}Z", "state": "COMMENTED",
            "author_association": association, "user": {"login": "truhojunbot-tech"}}


def _result_review(verdict, second, **kwargs):
    return _review(f"[agent_crew review] result\n**Verdict** `{verdict}`\n\n"
                   f"**Summary** PR #7 reviewed.\n\n**Evidence** 18 passed.", second, **kwargs)


def test_pr_review_approve_after_comment_request_changes_needs_gate():
    comments = [_comment_verdict("request_changes", OLD, 1)]
    reviews = [_result_review("approve", 2)]
    assert gate.needs_gate(_pr(), comments, reviews)
    assert not gate.unbound_approval(_pr(), comments, reviews)


def test_pr_review_current_format_with_head_line_needs_gate():
    body = (f"[agent_crew review] verdict: ✅ approve\n\n**Summary:** ok\n\n"
            f"> reviewed head: {HEAD}\n> reviewer: codex | task: review-7")
    assert gate.needs_gate(_pr(), [_comment_verdict("request_changes", OLD, 1)],
                           [_review(body, 2, commit_id=OLD)])


def test_pr_review_request_changes_after_comment_approve_is_false():
    comments = [_comment_verdict("approve", HEAD, 1)]
    reviews = [_result_review("request_changes", 2)]
    assert not gate.needs_gate(_pr(), comments, reviews)
    assert not gate.unbound_approval(_pr(), comments, reviews)
    assert str(gate.gate_decision(_pr(), comments, reviews)[1]).startswith(
        "latest verdict request_changes (PR review")


@pytest.mark.parametrize("review", [
    _result_review("approve", 2, commit_id=OLD),
    _review(f"[agent_crew review] result\n**Verdict** `approve`\n\n"
            f"> reviewed head: {OLD}\n> reviewer: codex | task: review-7", 2, commit_id=HEAD),
])
def test_approve_bound_to_other_head_is_false_and_unbound(review):
    assert not gate.needs_gate(_pr(), [], [review])
    assert gate.unbound_approval(_pr(), [], [review])


def test_untrusted_pr_review_is_ignored():
    comments = [_comment_verdict("request_changes", HEAD, 1)]
    forged = _result_review("approve", 2, association="NONE")
    assert not gate.needs_gate(_pr(), comments, [forged])
    assert gate.gate_decision(_pr(), [], [forged]) == (False, "only untrusted review verdicts")
    # An untrusted request_changes cannot suppress a trusted approval either.
    assert gate.needs_gate(_pr(), [_comment_verdict("approve", HEAD, 1)],
                           [_result_review("request_changes", 2, association="NONE")])


@pytest.mark.parametrize("body", [
    "I would approve this PR once tests pass.",
    "Looks good.\n**Verdict** `approve`",
    "[agent_crew review] result\nI would approve this.\n**Verdict** `approve`",
    "[agent_crew review] result\n**Verdict** `approve` if tests pass",
])
def test_prose_is_not_a_verdict(body):
    comments = [_comment_verdict("request_changes", OLD, 1)]
    assert not gate.needs_gate(_pr(), comments, [_review(body, 2)])
    assert gate.review_verdicts([], [_review(body, 2)]) == []


def test_latest_by_time_wins_across_sources():
    reviews = [_result_review("approve", 1)]
    comments = [_comment_verdict("request_changes", HEAD, 2)]
    assert not gate.needs_gate(_pr(), comments, reviews)
    assert gate.needs_gate(_pr(), comments, reviews + [_result_review("approve", 3)])


def _run_main(tmp_path, monkeypatch, comments, reviews):
    def api(endpoint):
        if "/pulls?" in endpoint:
            return [_pr()]
        if "/reviews?" in endpoint:
            return reviews
        return comments
    monkeypatch.setattr(gate, "_api_list", api)
    monkeypatch.setattr(gate, "checked", lambda *_a, **_k: pytest.fail("PR was selected"))
    return gate.main(["--lock-file", str(tmp_path / "lock")])


def test_skipped_pr_with_verdict_logs_one_reason_line(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    assert _run_main(tmp_path, monkeypatch, [_comment_verdict("approve", HEAD, 1)],
                     [_result_review("request_changes", 2, rid=6451327548)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("PR #7")]
    assert lines == ["PR #7: skipped: latest verdict request_changes (PR review 6451327548)"]


def test_skipped_pr_without_any_verdict_stays_quiet(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    assert _run_main(tmp_path, monkeypatch, [_comment("just a note", 1)], []) == 0
    assert "PR #7" not in capsys.readouterr().out


def test_main_selects_pr_review_approve_live_1366_shape(tmp_path, monkeypatch):
    """PR #1366: issue-comment request_changes, then a PR-review approve at the head."""
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    comments = [_comment_verdict("request_changes", OLD, 1)]
    reviews = [_result_review("approve", 2, rid=6451327548)]
    monkeypatch.setattr(gate, "_api_list", lambda endpoint: [_pr()] if "/pulls?" in endpoint
                        else reviews if "/reviews?" in endpoint else comments)
    fetched = []

    def checked(args, **_kwargs):
        fetched.append(args)
        return HEAD if args[:2] == ["git", "rev-parse"] else ""
    monkeypatch.setattr(gate, "checked", checked)
    tested = []
    monkeypatch.setattr(gate, "test_pr", lambda number, head, *_a:
                        tested.append((number, head)) or ("WAITING: receipt_missing", 75))
    assert gate.main(["--lock-file", str(tmp_path / "lock")]) == 0
    assert tested == [(7, HEAD)]


# --- fix round 1 (review-impl-1368-gate-prreview-cl-r0) ---------------------

def _state(review, state, submitted=True):
    review = dict(review, state=state)
    if not submitted:
        review.pop("submitted_at")
    return review


@pytest.mark.parametrize("state,submitted,selected", [
    ("COMMENTED", True, True),
    ("APPROVED", True, True),
    ("PENDING", False, False),
    ("PENDING", True, False),
    ("DISMISSED", True, False),
])
def test_only_submitted_standing_reviews_count(state, submitted, selected):
    review = _state(_result_review("approve", 2), state, submitted)
    assert gate.needs_gate(_pr(), [], [review]) is selected
    if not selected:
        assert not gate.unbound_approval(_pr(), [], [review])


def test_dismissed_request_changes_does_not_hide_later_state():
    comments = [_comment_verdict("approve", HEAD, 1)]
    dismissed = _state(_result_review("request_changes", 2), "DISMISSED")
    assert gate.needs_gate(_pr(), comments, [dismissed])


def _result_comment(verdict, second, trailer=None):
    body = f"[agent_crew review] result\n**Verdict** `{verdict}`\n\n**Summary** PR #7."
    if trailer:
        body += f"\n\n> reviewed head: {trailer}\n> reviewer: codex | task: review-7"
    return _comment(body, second)


def test_result_format_issue_comment_request_changes_after_pr_review_approve():
    reviews = [_result_review("approve", 1)]
    assert gate.needs_gate(_pr(), [], reviews)
    assert not gate.needs_gate(_pr(), [_result_comment("request_changes", 2)], reviews)


def test_result_format_issue_comment_approve_binds_only_to_trailer():
    rc = [_comment_verdict("request_changes", HEAD, 1)]
    assert gate.needs_gate(_pr(), rc + [_result_comment("approve", 2, trailer=HEAD)])
    unbound = rc + [_result_comment("approve", 2)]
    assert not gate.needs_gate(_pr(), unbound)
    assert gate.unbound_approval(_pr(), unbound)


def test_verdict_prefix_prose_is_not_a_verdict():
    approve = [_result_review("approve", 1)]
    prose = _comment("[agent_crew review] verdict: I would approve after the tests pass.", 2)
    assert gate.review_verdicts([prose]) == []
    assert gate.needs_gate(_pr(), [prose], approve)


def test_inline_head_marker_in_prose_keeps_commit_id_binding():
    body = ("[agent_crew review] result\n**Verdict** `approve`\n\n"
            "**Summary** the relay adds a `> reviewed head:` trailer; this one has none.")
    assert gate.needs_gate(_pr(), [], [_review(body, 2)])


@pytest.mark.parametrize("trailer", [
    f"> reviewed head: {HEAD}\n> reviewed head: {OLD}\n> reviewer: codex | task: r",
    "> reviewed head: not-a-sha\n> reviewer: codex | task: r",
    f"> reviewed head: {HEAD}\ntrailing prose",
])
def test_malformed_or_conflicting_trailer_is_unbound(trailer):
    body = f"[agent_crew review] result\n**Verdict** `approve`\n\n{trailer}"
    review = _review(body, 2, commit_id=HEAD)
    assert not gate.needs_gate(_pr(), [], [review])
    assert gate.unbound_approval(_pr(), [], [review])


def test_main_keeps_newer_change_request_that_quotes_gate_marker(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    quoting = _comment(
        "[agent_crew review] verdict: 🔄 request_changes\n\n**Findings:**\n"
        f"- HIGH the gate posts `{gate.MARKER}` with HEAD {HEAD} too early\n\n"
        f"> reviewed head: {HEAD}\n> reviewer: codex | task: review-7", 3)
    monkeypatch.setattr(gate, "test_pr", lambda *_a: pytest.fail("test_pr was called"))
    assert _run_main(tmp_path, monkeypatch, [quoting], [_result_review("approve", 2)]) == 0
    assert "PR #7: skipped: latest verdict request_changes (comment 3)" in capsys.readouterr().out


def test_real_gate_record_still_filtered_and_detected():
    record = _comment(f"{gate.MARKER}\nHEAD {HEAD}\nMAIN {OLD}\nEXIT 0", 3)
    assert gate.is_gate_record(record["body"])
    assert gate.gate_decision(_pr(), [record], [_result_review("approve", 2)]) == (
        False, "gate already posted for head")


# --- extra round xr1 (finding c7982072597) ----------------------------------

def _quoting_change_request(quote, second=1):
    return _comment("[agent_crew review] verdict: 🔄 request_changes\n\n**Findings:**\n"
                    f"- HIGH quoted: {quote}\n\n"
                    f"> reviewed head: {OLD}\n> reviewer: codex | task: review-7", second)


def _run_blocker_main(tmp_path, monkeypatch, comments, reviews):
    monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    monkeypatch.setattr(gate, "_api_list", lambda endpoint: [_pr()] if "/pulls?" in endpoint
                        else reviews if "/reviews?" in endpoint else comments)
    delivered = []
    monkeypatch.setattr(gate, "post_blackboard", lambda _c, payload: delivered.append(payload))

    def checked(args, **_kwargs):
        if args[:3] == ["gh", "pr", "comment"]:
            comments.append(_comment(args[args.index("--body") + 1], 50 + len(comments)))
        return ""
    monkeypatch.setattr(gate, "checked", checked)
    monkeypatch.setattr(gate, "test_pr", lambda *_a: pytest.fail("test_pr was called"))
    code = gate.main(["--lock-file", str(tmp_path / "lock"), "--blackboard-command", "bb post"])
    return code, delivered


@pytest.mark.parametrize("quote", [
    f"{gate.MARKER}\nHEAD {HEAD}",
    f"**Coordinator merge gate:** full suite green on PR head {HEAD}",
])
def test_quoted_gate_marker_does_not_suppress_unbound_blocker(tmp_path, monkeypatch, quote):
    comments = [_quoting_change_request(quote)]
    reviews = [_result_review("approve", 2, commit_id=OLD)]
    assert gate.gate_for_head(comments, HEAD) is None
    assert not gate.legacy_gate_for_head(comments, HEAD)
    code, delivered = _run_blocker_main(tmp_path, monkeypatch, comments, reviews)
    assert code == 1
    assert delivered == [{"repo": gate.REPO, "pr_number": 7,
                          "head_sha": HEAD, "reason": "approval_unbound"}]


@pytest.mark.parametrize("record", [
    f"{gate.MARKER}\nHEAD {HEAD}\nMAIN {OLD}\npytest: 1 passed\nEXIT 0\n",
    f"**Coordinator merge gate:** full suite green on PR head {HEAD}",
])
def test_real_gate_record_for_head_still_dedupes(tmp_path, monkeypatch, record):
    comments = [_comment(record, 3)]
    reviews = [_result_review("approve", 2, commit_id=OLD)]
    assert gate.gate_for_head(comments, HEAD) or gate.legacy_gate_for_head(comments, HEAD)
    assert not gate.unbound_approval(_pr(), comments, reviews)
    code, delivered = _run_blocker_main(tmp_path, monkeypatch, comments, reviews)
    assert (code, delivered) == (0, [])
    assert len(comments) == 1


def test_quoted_marker_for_different_head_is_not_a_gate_record():
    quoting = _quoting_change_request(f"{gate.MARKER}\nHEAD {OLD}")
    assert not gate.is_gate_record(quoting["body"])
    assert gate.gate_for_head([quoting], OLD) is None
    assert not gate.legacy_gate_for_head([_quoting_change_request(
        f"Coordinator merge gate: {OLD}")], OLD)


def test_pending_or_dismissed_only_has_its_own_reason():
    pending = _state(_result_review("approve", 2), "PENDING", submitted=False)
    assert gate.gate_decision(_pr(), [], [pending]) == (
        False, "only pending or dismissed review verdicts")


# --- extra round xr2 (finding c7982425534): one predicate for every record ----

LEGACY = "Coordinator merge gate:"
ALL_MARKERS = [gate.MARKER, LEGACY, gate.BLACKBOARD_MARKER, gate.BLOCKER_MARKER]


def _record(marker, sha, second=5, association="OWNER"):
    body = (f"**{LEGACY}** full suite green on PR head {sha}" if marker == LEGACY
            else f"{marker}\nHEAD {sha}\nposted\n")
    return dict(_comment(body, second), author_association=association)


def _quote(marker, sha):
    record = _record(marker, sha)["body"]
    return _quoting_change_request(record.replace("\n", "\n  "), second=1)


def _detector(marker):
    return {gate.MARKER: lambda c, h: gate.gate_for_head(c, h) is not None,
            LEGACY: gate.legacy_gate_for_head,
            gate.BLACKBOARD_MARKER: gate.blackboard_posted,
            gate.BLOCKER_MARKER: gate.blocker_posted}[marker]


def _scenario(tmp_path, monkeypatch, marker, extra):
    """Run main twice. Return (exit codes, blackboard payloads)."""
    reviews = [_result_review("approve", 2, commit_id=OLD)]
    comments = list(extra)
    if marker == gate.BLACKBOARD_MARKER:
        # Rollback runner: a prior gate exists, so main only owes the blackboard ack.
        monkeypatch.setenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", "1")
        comments.insert(0, _comment(f"{gate.MARKER}\nHEAD {HEAD}\nMAIN {OLD}\n"
                                    "pytest: 1 passed\nEXIT 0\n", 3))
    else:
        monkeypatch.delenv("AGENT_CREW_SUITE_RECEIPT_ROLLBACK", raising=False)
    monkeypatch.setattr(gate, "_api_list", lambda endpoint: [_pr()] if "/pulls?" in endpoint
                        else reviews if "/reviews?" in endpoint else comments)
    delivered = []
    monkeypatch.setattr(gate, "post_blackboard", lambda _c, payload: delivered.append(payload))

    def checked(args, **_kwargs):
        if args[:3] == ["gh", "pr", "comment"]:
            comments.append(_comment(args[args.index("--body") + 1], 50 + len(comments)))
        return ""
    monkeypatch.setattr(gate, "checked", checked)
    monkeypatch.setattr(gate, "test_pr", lambda *_a: pytest.fail("test_pr was called"))
    opts = ["--lock-file", str(tmp_path / "lock"), "--blackboard-command", "bb post"]
    return [gate.main(opts), gate.main(opts)], delivered


@pytest.mark.parametrize("marker", ALL_MARKERS)
def test_quoted_record_never_counts_and_post_happens_once(tmp_path, monkeypatch, marker):
    quoting = _quote(marker, HEAD)
    assert not _detector(marker)([quoting], HEAD)
    codes, delivered = _scenario(tmp_path, monkeypatch, marker, [quoting])
    if marker == gate.BLACKBOARD_MARKER:
        assert codes == [0, 0]
        assert [p["head_sha"] for p in delivered] == [HEAD]
        assert "reason" not in delivered[0]
    else:
        # The quoted gate/legacy/blocker record cannot suppress the blocker; the
        # genuine blocker posted by run 1 dedupes run 2.
        assert codes == [1, 1]
        assert delivered == [{"repo": gate.REPO, "pr_number": 7,
                              "head_sha": HEAD, "reason": "approval_unbound"}]


@pytest.mark.parametrize("marker", ALL_MARKERS)
def test_genuine_record_for_head_dedupes(tmp_path, monkeypatch, marker):
    record = _record(marker, HEAD)
    assert _detector(marker)([record], HEAD)
    codes, delivered = _scenario(tmp_path, monkeypatch, marker, [record])
    assert delivered == []
    # A gate (current or legacy) means no blocker is owed; a posted blocker or
    # blackboard ack is not re-sent.
    assert codes == ([1, 1] if marker == gate.BLOCKER_MARKER else [0, 0])


@pytest.mark.parametrize("marker", ALL_MARKERS)
def test_record_for_other_head_or_untrusted_author_does_not_count(marker):
    assert not _detector(marker)([_record(marker, OLD)], HEAD)
    assert not _detector(marker)([_record(marker, HEAD, association="NONE")], HEAD)
    assert not _detector(marker)([_record(marker, HEAD, association="CONTRIBUTOR")], HEAD)
    assert _detector(marker)([_record(marker, HEAD)], HEAD.upper())
