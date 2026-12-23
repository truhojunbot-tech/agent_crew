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
