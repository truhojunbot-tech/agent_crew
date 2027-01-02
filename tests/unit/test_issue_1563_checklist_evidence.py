"""#1563: implementer checklist requires evidence per done criterion.

Replaces the single implementer checklist line ``- [ ] Tests pass locally``
with the evidence checklist line from issue #1563, adding no other line and
leaving every other checklist line across all roles unchanged.
"""

import pytest

from agent_crew import instructions

OLD_CHECKLIST_TEXT = "Tests pass locally"
NEW_CHECKLIST_TEXT = (
    "Each requirement and done criterion of the issue was run on recorded or "
    "realistic input, never by a live write; the PR body lists criterion, "
    "command, result; a new test fails without the change"
)
NEW_CHECKLIST_LINE = f"- [ ] {NEW_CHECKLIST_TEXT}"

DELIVERIES = ("dispatcher", "mcp", "push", "both")

EXPECTED_IMPLEMENTER_OTHER_LINES = [
    "- [ ] `git commit` done — you have a real commit hash",
    "- [ ] `git push` done if the branch needs to be reviewed",
    "- [ ] `summary` includes `branch: <name>` and `commit: <hash>`",
    (
        "- [ ] `pr_number` set — required for every completed implement "
        "result (the PR you opened with `gh pr create`, or `context.pr_number`)"
    ),
    "- [ ] `status` is `completed` (or `failed`/`needs_human` with honest reason)",
    "- [ ] `verdict: null`, `findings: []` (implementers don't fill these)",
]

EXPECTED_OTHER_ROLE_CHECKLISTS = {
    "reviewer": [
        "- [ ] GitHub PR comment posted (see above)",
        "- [ ] `status: completed` (the review itself completed, regardless of verdict)",
        "- [ ] `verdict` is `approve` or `request_changes` — never `null`",
        "- [ ] `findings: []` when verdict is `approve`; when verdict is",
        "  `request_changes`, `findings` lists only changes required to approve",
        "- [ ] `summary` names the PR reviewed and the headline judgement",
    ],
    "tester": [
        (
            '- [ ] `status: completed` only when the tests pass. For new '
            'failing tests on the PR head, POST `"status":"failed"` with '
            '`"error_info":{"kind":"test_failure"}` so the coordinator can '
            'enqueue a fix. Do not rely on summary or findings text to '
            'classify the failure.'
        ),
        (
            "- [ ] If tests cannot run because of a provider, setup, or "
            "timeout problem, POST `status: needs_human` with "
            "`error_info.kind` set to `agent_failed`, `config_error`, or "
            "`timeout`; do not label that as `test_failure`."
        ),
        (
            "- [ ] `summary` names the scope you ran and the commands, plus "
            "pass/fail counts and lint outcome"
        ),
        "- [ ] `findings` lists failing tests and any independent diff-review concerns",
        "- [ ] `verdict: null` (only reviewers set verdict)",
    ],
    "panel": [
        "- [ ] GitHub Discussion comment posted if `context.github_discussion` is set",
        "- [ ] `status: completed`",
        "- [ ] `summary` contains your perspective-grounded opinion (not a rehash of the topic)",
        "- [ ] `findings` carries the full answer text, not a pointer to a file",
        "- [ ] `verdict: null`, `pr_number: null`",
    ],
}


def _extract_checklist_block(protocol_text: str, role: str) -> list[str]:
    """Extract the role's Result checklist items (and wrapped continuations)."""
    heading = f"### Result checklist ({role})"
    lines = protocol_text.splitlines()
    assert lines.count(heading) == 1, f"expected heading {heading!r} once"
    heading_idx = lines.index(heading)

    start = None
    for idx in range(heading_idx + 1, len(lines)):
        if lines[idx].startswith("- [ ] "):
            start = idx
            break
    assert start is not None, f"no checklist items found under {heading!r}"

    block: list[str] = []
    for line in lines[start:]:
        if not line.strip():
            break
        block.append(line)

    all_checkboxes = [line for line in lines if line.lstrip().startswith("- [ ]")]
    block_checkboxes = [line for line in block if line.lstrip().startswith("- [ ]")]
    assert block_checkboxes == all_checkboxes
    return block


@pytest.mark.parametrize("delivery", DELIVERIES)
@pytest.mark.parametrize("agent", ["", "codex", "claude", "gemini"])
def test_case_a_implementer_protocol_has_new_line_once_and_old_text_nowhere(
    delivery, agent
):
    protocol = instructions.generate(
        "implementer", "agent_crew", 8105, agent=agent, delivery=delivery
    )
    assert protocol.splitlines().count(NEW_CHECKLIST_LINE) == 1
    assert protocol.count(NEW_CHECKLIST_LINE) == 1
    assert OLD_CHECKLIST_TEXT not in protocol
    assert OLD_CHECKLIST_TEXT.lower() not in protocol.lower()
    assert _extract_checklist_block(protocol, "implementer")[0] == NEW_CHECKLIST_LINE


@pytest.mark.parametrize("role", ["reviewer", "tester"])
@pytest.mark.parametrize("delivery", DELIVERIES)
def test_case_b_reviewer_and_tester_protocols_omit_new_line(role, delivery):
    protocol = instructions.generate(
        role, "agent_crew", 8105, delivery=delivery
    )
    assert NEW_CHECKLIST_LINE not in protocol
    assert NEW_CHECKLIST_TEXT not in protocol


@pytest.mark.parametrize("role", ["implementer", "reviewer", "tester", "panel"])
@pytest.mark.parametrize("delivery", DELIVERIES)
def test_case_c_every_other_checklist_line_is_unchanged(role, delivery):
    agent = "claude" if role == "panel" else ""
    protocol = instructions.generate(
        role, "agent_crew", 8105, agent=agent, delivery=delivery
    )
    block = _extract_checklist_block(protocol, role)
    if role == "implementer":
        assert len(block) == 1 + len(EXPECTED_IMPLEMENTER_OTHER_LINES)
        assert block[1:] == EXPECTED_IMPLEMENTER_OTHER_LINES
    else:
        assert block == EXPECTED_OTHER_ROLE_CHECKLISTS[role]
