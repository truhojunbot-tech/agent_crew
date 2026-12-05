"""#1138: auto-rebase must use the PR base ref, never guess a default."""

import json
import logging
import sqlite3

import pytest

from agent_crew import script_tester
from tests.dispatch_provenance import record_dispatch_provenance
from tests.unit.test_issue_854_auto_rebase_on_conflict import (
    PR,
    _conflict,
    _rebase_rounds,
    harness,
)


def _set_lineage_base(queue, base):
    context = dict(queue.get_task("test-original").context)
    context.pop("base_branch", None)
    if base is not None:
        context["base_branch"] = base
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE tasks SET context=? WHERE task_id=?",
                     (json.dumps(context), "test-original"))


@pytest.mark.parametrize("lineage_base,pr_base", [
    (None, "master"),
    ("main", "master"),
    (None, "main"),
    ("main", "main"),
])
def test_rebase_uses_pr_base(harness, monkeypatch, caplog, lineage_base, pr_base):
    client, queue, _, _ = harness
    _set_lineage_base(queue, lineage_base)
    calls = []

    def lookup(pr_number, repo=""):
        calls.append((pr_number, repo))
        return pr_base

    monkeypatch.setattr(script_tester, "pr_base_branch", lookup)
    record_dispatch_provenance(queue, "test-original")
    with caplog.at_level(logging.INFO):
        response = _conflict(client)

    assert response.status_code == 200, response.text
    assert calls == [(PR, "owner/repo")]
    rounds = _rebase_rounds(queue)
    assert len(rounds) == 1
    assert rounds[0].context["rebase_onto"] == pr_base
    assert rounds[0].context["base_branch"] == pr_base
    assert f"onto origin/{pr_base}" in rounds[0].description
    if lineage_base and lineage_base != pr_base:
        assert "lineage base" in caplog.text
        assert lineage_base in caplog.text
        assert pr_base in caplog.text


@pytest.mark.parametrize("lineage_base", [None, "main"])
@pytest.mark.parametrize("failure", ["raises", "empty"])
def test_unavailable_pr_base_refuses_rebase(
    harness, monkeypatch, caplog, lineage_base, failure,
):
    client, queue, _, _ = harness
    _set_lineage_base(queue, lineage_base)

    def lookup(*args, **kwargs):
        if failure == "raises":
            raise RuntimeError("GitHub unreachable")
        return ""

    monkeypatch.setattr(script_tester, "pr_base_branch", lookup)
    record_dispatch_provenance(queue, "test-original")
    with caplog.at_level(logging.WARNING):
        response = _conflict(client)

    assert response.status_code == 200, response.text
    assert _rebase_rounds(queue) == []
    assert "auto rebase:" in caplog.text
    assert "cannot determine PR base" in caplog.text
