from agent_crew.chatgpt_review import build_request_comment, evidence_problem, REVIEW_POLICY


def test_dispatch_controls_evidence(monkeypatch):
    def request():
        return build_request_comment(
            project="athena", task_id="t1", pr_number=1, pr_url="url",
            head_sha="a" * 40, base_sha="b" * 40, issue_link="#1",
            acceptance=REVIEW_POLICY, files=[], suite_counts=[])

    flag = "AGENT_CREW_REVIEW_EVIDENCE_V1"
    monkeypatch.delenv(flag, raising=False)
    old = request()
    monkeypatch.setenv(flag, "1")
    new = request()
    monkeypatch.delenv(flag)
    assert not evidence_problem(old, "")
    assert evidence_problem(new, "")
    assert evidence_problem(new, REVIEW_POLICY)
    valid = "Recall: #1\nScope: src/a.py\nChecks: pytest passed\nLesson: reject future dates"
    assert not evidence_problem(new, valid)
    assert evidence_problem(new, valid + "\nScope: second")
    assert evidence_problem(new, valid.replace("pytest passed", " "))
    assert evidence_problem(new, valid.split("\n", 1)[1])
