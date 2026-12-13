"""Real GitHub records behind the #1216 rev3 acceptance tests.

The fixtures under ``tests/fixtures/issue_1216/`` are verbatim copies of the
GitHub issue-comment API responses (see each file's ``_meta``). Nothing here is
a synthetic stand-in: the approvals are the three ChatGPT design approvals that
govern this lineage, in their original threads, and the negatives are the two
real ``request_changes`` replies on the earlier design revisions.
"""
import hashlib
import json
import pathlib

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / 'fixtures' / 'issue_1216'

#: (fixture file, thread repo, thread issue, request artifact id, ChatGPT reply id)
REV3 = ('agent_crew_issue_1216_comments.json', 'truhojunbot-tech/agent_crew', 1216,
        7663125740, 7663413239)
AMENDMENT = ('agent_crew_issue_1126_comments.json', 'truhojunbot-tech/agent_crew', 1126,
             7652320559, 7653061147)
ORPHAN_DETECTOR = ('alfred_issue_405_design_c7652294503_comments.json', 'truhojunbot-tech/alfred',
                   405, 7652294503, 7653061477)
APPROVED = [REV3, AMENDMENT, ORPHAN_DETECTOR]
#: Real request_changes on design revisions 1 and 2 of the same lineage.
REV1_RC = (REV3[0], REV3[1], REV3[2], 7654145042, 7655277930)
REV2_RC = (REV3[0], REV3[1], REV3[2], 7655572285, 7656223814)


def thread(record):
    """The fixture thread a record lives on, as the GitHub API returned it."""
    with open(FIXTURES / record[0], encoding='utf-8') as fh:
        return json.load(fh)['comments']


def comment(rows, comment_id):
    return next(row for row in rows if row['id'] == comment_id)


def binding(rows, artifact_id):
    """The comment design binding for an artifact: its whole body and digest."""
    body = comment(rows, artifact_id)['body']
    return dict(kind='comment', comment_id=artifact_id, scope=body,
                revision=hashlib.sha256(body.encode()).hexdigest())


def design_state(record, rows=None, *, ref=None, bind=None):
    from agent_crew.lineage_human_gate import _review_state
    _, repo, issue, artifact_id, reply_id = record
    rows = thread(record) if rows is None else rows
    return _review_state([], ref or f'c{reply_id}', repo=repo, issue=issue,
                         binding=bind or binding(rows, artifact_id), comment_records=rows)


def with_reply_body(rows, reply_id, edit):
    """A copy of ``rows`` whose reply body is ``edit(body)``; the record stays unedited."""
    out = [dict(row) for row in rows]
    reply = comment(out, reply_id)
    reply['body'] = edit(reply['body'])
    return out


def api_artifact(record):
    """What ``GET repos/{repo}/issues/comments/{id}`` returns for the artifact."""
    _, repo, issue, artifact_id, _ = record
    return json.dumps({'id': artifact_id,
                       'issue_url': f'https://api.github.com/repos/{repo}/issues/{issue}'})
