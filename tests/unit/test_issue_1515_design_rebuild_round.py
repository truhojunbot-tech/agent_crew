"""#1515: one build of a revised, approved and merged design after code rounds ran out.

Rows go through the queue's own admission and refusal writers. GitHub is served
from a dict of API responses, so the reads themselves run too.
"""
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from agent_crew import chatgpt_review, github
from agent_crew.lineage_human_gate import (
    REVIEW_REPLY_ACCEPTED_EVENT,
    LineageHumanGateError,
    design_rebuild_stamp,
)
from agent_crew.pipeline import hold_mismatched_pr_result, lineage_fix_round_grant
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import GRANT, RCA, denied
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1216_supersede_rca_gate import (
    CORRECTIVE_RCA,
    _post,
    fix_after,
)

REPO = 'truhojunbot-tech/agent_crew'
ISSUE = 1081
DESIGN_PR, REFUSED_PR, NEW_PR = 1730, 1732, 1740
OLD_HEAD, NEW_HEAD, MERGE, TIP = 'a' * 40, 'b' * 40, 'c' * 40, 'd' * 40
PATH = 'docs/design/1634b-same-setup-outcomes.md'
OLD_BLOB, NEW_BLOB, BASE_BLOB = '1' * 40, '2' * 40, '3' * 40
REFUSED_BRANCH, NEW_BRANCH = 'agent/refused-build', 'agent/rebuild'
PRIOR, REFUSED, APPROVED = 'design-review-1', 'code-review', 'design-review-2'


def row(name, kind='implement', branch='agent/x', **context):
    return TaskRequest(task_id=name, task_type=kind, description='bounded queue fix',
                       project='agent_crew', branch=branch,
                       context={'repo': REPO, 'issue': ISSUE, 'risk_tier': 1,
                                'crew_run_branch': True, 'fix_round_grant': 0, **context})


def finish(q, name, pr, verdict=None):
    q.submit_result(name, TaskResult(
        task_id=name, status='completed', summary='result', pr_number=pr, verdict=verdict,
        findings=['HIGH queue.py:1 - finding'] if verdict == 'request_changes' else []))


def event(q, name, kind, at, **fields):
    with q._connect() as conn:
        conn.execute('INSERT INTO task_exec_events (task_id, event, at, fields) VALUES (?,?,?,?)',
                     (name, kind, at, json.dumps(fields)))


def design_review(q, name, parent, head, *, path=PATH, dispatched=None, accepted=None,
                  verdict='approve'):
    """An approved design review with the records the reply acceptance writes."""
    binding = {'kind': 'pr', 'pr_number': DESIGN_PR, 'head_sha': head, 'artifact_path': path}
    request = row(name, 'review', 'docs/design', prev_task_id=parent, pr_number=DESIGN_PR,
                  artifact_kind='design', design_binding=binding, artifact_path=path)
    q.enqueue(request)
    artifact = {**chatgpt_review._artifact_snapshot(q.get_task(name), head),
                'pr_number': DESIGN_PR}
    q.patch_context(name, {'chatgpt_request_artifact': artifact, 'reviewed_sha': head})
    finish(q, name, DESIGN_PR, verdict)
    event(q, name, 'dispatched', dispatched or time.time())
    event(q, name, REVIEW_REPLY_ACCEPTED_EVENT, accepted or time.time(),
          verdict=verdict, artifact=artifact, reply_comment_id=1)


def refused_at(q, name=REFUSED):
    return [e['at'] for e in q.get_exec_state(name)['events']
            if e['event'] == 'successor_refused'][-1]


def chain(q, *, design2=None, build=None, before=None):
    """Design v1 approved -> build refused at its cap -> design v2 approved."""
    q.enqueue(row('design-1', branch='docs/design', **({'prev_task_id': before} if before else {})))
    finish(q, 'design-1', DESIGN_PR)
    design_review(q, PRIOR, 'design-1', OLD_HEAD)
    q.enqueue(row('design-2', branch='docs/design', prev_task_id=PRIOR))
    finish(q, 'design-2', DESIGN_PR)
    q.enqueue(row('build', branch=REFUSED_BRANCH, prev_task_id=PRIOR, **(build or {})))
    finish(q, 'build', REFUSED_PR)
    q.enqueue(row(REFUSED, 'review', REFUSED_BRANCH, prev_task_id='build',
                  pr_number=REFUSED_PR))
    finish(q, REFUSED, REFUSED_PR, 'request_changes')
    q.patch_context(REFUSED, {'chatgpt_reply_comment_id': 8170083688})
    assert fix_after(q, REFUSED) is None
    times = design2(refused_at(q)) if design2 else {}
    design_review(q, APPROVED, 'design-2', NEW_HEAD, **times)


def rebuild(name='rebuild', branch=NEW_BRANCH, rca=None, grant=None, **context):
    rca = {**RCA, 'evidence_ref': REFUSED, 'superseded_pr': REFUSED_PR, **(rca or {})}
    rca.pop('finding')
    body = {k: v for k, v in GRANT.items() if k != 'finding'}
    context = {'prev_task_id': APPROVED, 'failure_rca': rca, **context}
    context['technical_extra_round'] = {
        **body, 'grant_kind': 'design_rebuild_round', 'failure_rca': rca, **(grant or {})}
    request = row(name, branch=branch, **context)
    del request.context['fix_round_grant']
    return request


def blob(sha, **fields):
    return {'type': 'file', 'path': PATH, 'sha': sha, 'size': 9, 'encoding': 'base64', **fields}


def pull(number, head, ref, *, merged):
    return {'number': number, 'state': 'closed' if merged else 'open', 'merged': merged,
            'merged_at': '2026-12-29T02:35:06Z' if merged else None,
            'merge_commit_sha': MERGE if merged else None,
            'head': {'sha': head, 'ref': ref},
            'base': {'ref': 'main', 'repo': {'full_name': REPO}}}


@pytest.fixture
def gh(monkeypatch):
    """GitHub as it stood for the live case: design squash-merged, build PR open."""
    root = f'repos/{REPO}'
    design = pull(DESIGN_PR, NEW_HEAD, 'docs/design', merged=True)
    api = {
        f'{root}/pulls/{DESIGN_PR}': design,
        f'{root}/pulls/{REFUSED_PR}': pull(REFUSED_PR, 'e' * 40, REFUSED_BRANCH, merged=False),
        f'{root}/branches/main': {'name': 'main', 'commit': {'sha': TIP}},
        f'{root}/commits/{MERGE}/pulls': [copy.deepcopy(design)],
        f'{root}/compare/{MERGE}...{TIP}?per_page=1': {
            'status': 'ahead', 'base_commit': {'sha': MERGE}, 'merge_base_commit': {'sha': MERGE}},
        f'{root}/compare/{OLD_HEAD}...{NEW_HEAD}': {'files': [
            {'filename': PATH, 'status': 'modified', 'additions': 31, 'deletions': 1,
             'sha': NEW_BLOB}]},
        f'{root}/contents/{PATH}?ref={OLD_HEAD}': blob(OLD_BLOB),
        f'{root}/contents/{PATH}?ref={NEW_HEAD}': blob(NEW_BLOB),
        'branch_has_pr': False, 'reads': 0,
    }

    def read(path, timeout):
        api['reads'] += 1
        return copy.deepcopy(api.get(path))

    def meta(number, repo=None, **_):
        data = read(f'{root}/pulls/{number}', 0)
        if not data:
            return {'state': 'unknown', 'head_sha': '', 'merged_at': None}
        state = 'merged' if data['merged'] else data['state']
        return {'state': state, 'head_sha': data['head']['sha'],
                'merged_at': data['merged_at'], 'pull': data}

    monkeypatch.setattr(github, '_landing_api', read)
    monkeypatch.setattr(github, 'pr_landing_metadata', meta)
    monkeypatch.setattr(github, 'branch_has_pr', lambda *a, **kw: api['branch_has_pr'])
    api['root'] = root
    return api


def admissions(q):
    with q._connect() as conn:
        return [json.loads(r['fields']) for r in conn.execute(
            "SELECT fields FROM task_exec_events WHERE event='lineage_extra_round_admitted' "
            "AND json_extract(fields, '$.grant_kind')='design_rebuild_round'")]


def refused(q, reason, request=None):
    error = denied(q, request or rebuild(), f'design_rebuild_round:{reason}')
    assert admissions(q) == []
    return error


# --- admitted once -----------------------------------------------------------

def test_live_shape_is_admitted_once_with_one_event(q, gh):
    chain(q)
    assert q.enqueue(rebuild()) == 'rebuild'
    (fields,) = admissions(q)
    assert fields['admitted_task_id'] == 'rebuild' and fields['review_task_id'] == APPROVED
    assert fields['issue'] == f'{REPO}#{ISSUE}'
    facts = fields['design_rebuild_facts']
    assert facts['landed'] is True and facts['text_changed'] is True
    assert facts['subject']['refused_review'] == REFUSED
    stamp = design_rebuild_stamp(q.get_task('rebuild').context)
    assert (stamp['fix_rounds'], stamp['extra_rounds'], stamp['corrective_rounds'],
            stamp['terminal_rounds']) == (0, 0, 1, 1)
    with q._connect() as conn:
        assert conn.execute('SELECT event FROM task_exec_events WHERE event_id=?',
                            (stamp['design_rebuild_event_id'],)).fetchone()[0] \
            == 'lineage_extra_round_admitted'
    denied(q, rebuild('second', 'agent/second'), 'design_rebuild_round:slot_spent')
    assert len(admissions(q)) == 1


def test_evidence_may_be_the_refusing_reviews_comment(q, gh):
    chain(q)
    assert q.enqueue(rebuild(rca={'evidence_ref': 'c8170083688'})) == 'rebuild'


def test_admitted_through_the_http_boundary(q, gh, tmp_db):
    chain(q)
    response = _post(tmp_db, rebuild().__dict__)
    assert response.status_code == 201, response.text
    response = _post(tmp_db, rebuild('second', 'agent/second').__dict__)
    assert response.status_code == 409, response.text
    assert 'slot_spent' in response.text
    assert len(admissions(q)) == 1


def test_a_client_cannot_write_the_stamp(q, gh, tmp_db):
    chain(q)
    response = _post(tmp_db, rebuild(cap_inherited_from={
        'design_rebuild_event_id': 1, 'root_task_ids': []}).__dict__)
    assert response.status_code == 422, response.text
    assert 'reserved_context_key:cap_inherited_from' in response.text
    assert q.get_task('rebuild') is None


def test_two_racing_rows_admit_exactly_one(q, gh):
    chain(q)

    def attempt(name):
        try:
            return q.enqueue(rebuild(name, f'agent/{name}'))
        except LineageHumanGateError as error:
            return error
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ['a', 'b']))
    assert len([r for r in results if isinstance(r, str)]) == 1, results
    (loser,) = [r for r in results if not isinstance(r, str)]
    assert 'design_rebuild_round:slot_spent' in str(loser)
    assert len(admissions(q)) == 1


# --- condition 1: the design is approved and merged -----------------------------

def test_design_approved_but_not_merged(q, gh):
    chain(q)
    gh[f'{gh["root"]}/pulls/{DESIGN_PR}'] = pull(DESIGN_PR, NEW_HEAD, 'docs/design', merged=False)
    refused(q, 'design_not_merged')


def test_merged_head_is_not_the_approved_head(q, gh):
    chain(q)
    gh[f'{gh["root"]}/pulls/{DESIGN_PR}']['head']['sha'] = 'f' * 40
    refused(q, 'merged_head_mismatch')


def test_merge_commit_not_on_the_base_branch(q, gh):
    chain(q)
    gh[f'{gh["root"]}/compare/{MERGE}...{TIP}?per_page=1']['status'] = 'diverged'
    refused(q, 'design_not_on_base')


@pytest.mark.parametrize('path, reason', [
    (f'pulls/{DESIGN_PR}', 'github_unreadable:design_pr'),
    ('branches/main', 'design_not_on_base'),
    (f'commits/{MERGE}/pulls', 'design_not_on_base'),
    (f'compare/{OLD_HEAD}...{NEW_HEAD}', 'github_unreadable:compare'),
    (f'contents/{PATH}?ref={OLD_HEAD}', 'github_unreadable:compare'),
    (f'contents/{PATH}?ref={NEW_HEAD}', 'github_unreadable:compare'),
    (f'pulls/{REFUSED_PR}', 'github_unreadable:refused_pr'),
])
def test_unreadable_github_refuses(q, gh, path, reason):
    chain(q)
    del gh[f'{gh["root"]}/{path}']
    refused(q, reason)


def test_facts_never_fetched_refuse(q, gh, monkeypatch):
    chain(q)
    monkeypatch.setattr('agent_crew.lineage_human_gate.read_design_rebuild_facts',
                        lambda *a, **kw: None)
    refused(q, 'github_facts_unavailable')


def test_github_is_read_before_the_write_lock(q, gh, monkeypatch):
    chain(q)
    real = github.design_rebuild_facts

    def probe(*args, **kwargs):
        # A second writer gets the lock at once: this one does not hold it.
        with q._connect() as conn:
            conn.execute('PRAGMA busy_timeout=0')
            conn.execute('BEGIN IMMEDIATE')
            conn.rollback()
        return real(*args, **kwargs)
    monkeypatch.setattr(github, 'design_rebuild_facts', probe)
    assert q.enqueue(rebuild()) == 'rebuild'


def test_prev_must_be_the_approved_design_review(q, gh):
    chain(q)
    refused(q, 'design_not_approved', rebuild(prev_task_id=REFUSED))
    refused(q, 'design_not_approved', rebuild(prev_task_id='design-2'))
    assert gh['reads'] == 0  # stored rows already refuse: no GitHub read


def test_approval_without_an_accepted_reply_is_not_an_approval(q, gh):
    chain(q)
    with q._connect() as conn:
        conn.execute('DELETE FROM task_exec_events WHERE task_id=? AND event=?',
                     (APPROVED, REVIEW_REPLY_ACCEPTED_EVENT))
    refused(q, 'design_not_approved')


# --- condition 2: newer than the last code refusal, with changed text ------------

@pytest.mark.parametrize('times', [
    lambda at: {'dispatched': at - 20, 'accepted': at - 10},
    lambda at: {'dispatched': at - 20, 'accepted': at + 10},
], ids=['approved_before', 'dispatched_before'])
def test_review_not_newer_than_the_last_code_refusal(q, gh, times):
    chain(q, design2=times)
    refused(q, 'design_review_not_newer')


def test_design_path_differs_from_the_refused_builds(q, gh):
    chain(q, design2=lambda at: {'path': 'docs/design/other.md'})
    refused(q, 'design_path_mismatch')


def compared(gh, *files, new=None):
    """Serve another comparison; ``new`` replaces the file at the approved head."""
    gh[f'{gh["root"]}/compare/{OLD_HEAD}...{NEW_HEAD}'] = {'files': list(files)}
    if new is not None:
        gh[f'{gh["root"]}/contents/{PATH}?ref={NEW_HEAD}'] = new


def entry(sha=NEW_BLOB, **fields):
    return {'filename': PATH, 'status': 'modified', 'additions': 3, 'deletions': 1,
            'sha': sha, **fields}


@pytest.mark.parametrize('listed, new', [
    (entry(filename='src/x.py'), None),
    (entry(additions=0, deletions=0), None),
    # After a rebase the comparison starts at the merge base and lists text the
    # old head already had: the two blobs are the same.
    (entry(OLD_BLOB), blob(OLD_BLOB)),
], ids=['not_listed', 'zero_lines', 'same_blob_rebase'])
def test_comparison_that_changes_no_design_text(q, gh, listed, new):
    chain(q)
    compared(gh, listed, new=new)
    refused(q, 'design_text_unchanged')


@pytest.mark.parametrize('status', ['modified', 'added'])
def test_diverged_history_with_a_new_text_is_admitted(q, gh, status):
    """A squash or rebase: both heads hold the file, with different blobs."""
    chain(q)
    compared(gh, entry(status=status))
    assert q.enqueue(rebuild()) == 'rebuild'


@pytest.mark.parametrize('listed, new', [
    # Diverged deletion: GitHub reports the merge base's blob for a removed file.
    (entry(BASE_BLOB, status='removed', additions=0, deletions=40), {}),
    (entry(BASE_BLOB, status='removed', additions=0, deletions=40), blob(NEW_BLOB)),
    (entry(filename='docs/design/moved.md', status='renamed', previous_filename=PATH), {}),
    (entry(), {}),
    (entry(), [blob(NEW_BLOB)]),
    (entry(), blob(NEW_BLOB, type='symlink')),
    (entry(), blob(NEW_BLOB, path='docs/design/other.md')),
    (entry(), blob('new-blob')),
    (entry(), blob(None)),
    (entry(BASE_BLOB), None),
    (entry(status=None), None),
], ids=['removed', 'removed_but_served', 'renamed_away', 'missing_file', 'directory',
        'not_a_file', 'other_path', 'malformed_sha', 'no_sha', 'entry_is_another_blob',
        'no_status'])
def test_design_file_not_proved_at_the_approved_head_refuses(q, gh, listed, new):
    chain(q)
    compared(gh, listed, new=new)
    refused(q, 'github_unreadable:compare')


# --- the refused build's design is the revision its reply accepted ----------------

def patch_binding(q, name, **fields):
    q.patch_context(name, {'design_binding': {
        **q.get_task(name).context['design_binding'], **fields}})


def test_old_design_head_substituted_after_approval(q, gh):
    chain(q)
    other = 'f' * 40
    patch_binding(q, PRIOR, head_sha=other)
    # Valid GitHub facts for the substitute: only the stored proof can refuse it.
    gh[f'{gh["root"]}/compare/{other}...{NEW_HEAD}'] = {'files': [entry()]}
    gh[f'{gh["root"]}/contents/{PATH}?ref={other}'] = blob(BASE_BLOB)
    refused(q, 'refused_design_unknown')


def test_old_design_path_substituted_after_approval(q, gh):
    other = 'docs/design/other.md'
    chain(q, design2=lambda at: {'path': other})
    patch_binding(q, PRIOR, artifact_path=other)
    gh[f'{gh["root"]}/compare/{OLD_HEAD}...{NEW_HEAD}'] = {'files': [entry(filename=other)]}
    for head, sha in ((OLD_HEAD, OLD_BLOB), (NEW_HEAD, NEW_BLOB)):
        gh[f'{gh["root"]}/contents/{other}?ref={head}'] = blob(sha, path=other)
    refused(q, 'refused_design_unknown')


def test_old_design_binding_removed_after_approval(q, gh):
    """The accepted design is not skipped for an older one further up the chain."""
    older = 'f' * 40
    q.enqueue(row('design-0', branch='docs/design'))
    finish(q, 'design-0', DESIGN_PR)
    design_review(q, 'design-review-0', 'design-0', older)
    chain(q, before='design-review-0')
    gh[f'{gh["root"]}/compare/{older}...{NEW_HEAD}'] = {'files': [entry()]}
    gh[f'{gh["root"]}/contents/{PATH}?ref={older}'] = blob(BASE_BLOB)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context, '$.design_binding') "
                     "WHERE task_id=?", (PRIOR,))
        conn.commit()
    refused(q, 'refused_design_unknown')


@pytest.mark.parametrize('change', [
    lambda f: None,
    lambda f: {**f, 'artifact': {**f['artifact'], 'sha': 'f' * 40}},
    lambda f: {**f, 'verdict': 'request_changes'},
    lambda f: {**f, 'artifact': None},
], ids=['absent', 'another_head', 'another_verdict', 'no_artifact'])
def test_old_design_acceptance_absent_or_conflicting(q, gh, change):
    chain(q)
    with q._connect() as conn:
        where = (PRIOR, REVIEW_REPLY_ACCEPTED_EVENT)
        fields = change(json.loads(conn.execute(
            'SELECT fields FROM task_exec_events WHERE task_id=? AND event=?',
            where).fetchone()[0]))
        if fields is None:
            conn.execute('DELETE FROM task_exec_events WHERE task_id=? AND event=?', where)
        else:
            conn.execute('UPDATE task_exec_events SET fields=? WHERE task_id=? AND event=?',
                         (json.dumps(fields), *where))
        conn.commit()
    refused(q, 'refused_design_unknown')


def test_build_that_names_its_design_review_is_judged_on_that_revision(q, gh):
    """A corrective build's RCA names the review; its binding must agree."""
    chain(q)
    binding = q.get_task(PRIOR).context['design_binding']
    rca = {**CORRECTIVE_RCA, 'design_review_ref': PRIOR, 'design_binding': binding}
    q.patch_context('build', {'failure_rca': {
        **rca, 'design_binding': {**binding, 'head_sha': 'f' * 40}}})
    refused(q, 'refused_design_unknown')
    q.patch_context('build', {'failure_rca': rca})
    assert q.enqueue(rebuild()) == 'rebuild'


def test_old_design_never_dispatched_with_an_artifact(q, gh):
    chain(q)
    with q._connect() as conn:  # the queue refuses this patch: a row that never had one
        conn.execute("UPDATE tasks SET context=json_remove(context, '$.chatgpt_request_artifact') "
                     'WHERE task_id=?', (PRIOR,))
        conn.commit()
    refused(q, 'refused_design_unknown')


def test_old_design_proof_survives_a_restart(q, gh, tmp_db):
    chain(q)
    assert TaskQueue(tmp_db).enqueue(rebuild()) == 'rebuild'
    (fields,) = admissions(q)
    assert fields['design_rebuild_facts']['subject']['bound_head'] == OLD_HEAD


def test_substituted_old_design_is_refused_after_a_restart(q, gh, tmp_db):
    chain(q)
    patch_binding(q, PRIOR, head_sha='f' * 40)
    denied(TaskQueue(tmp_db), rebuild(), 'design_rebuild_round:refused_design_unknown')
    assert admissions(q) == []


def test_truncated_comparison_is_unknown(q, gh):
    chain(q)
    gh[f'{gh["root"]}/compare/{OLD_HEAD}...{NEW_HEAD}'] = {'files': [
        {'filename': f'src/{n}.py', 'additions': 1, 'deletions': 0, 'sha': 's'}
        for n in range(300)]}
    refused(q, 'github_unreadable:compare')


# --- condition 3: a new PR that names the refused one ------------------------------

def test_row_must_not_carry_a_pr_or_the_refused_branch(q, gh):
    chain(q)
    refused(q, 'pr_number_set', rebuild(pr_number=NEW_PR))
    refused(q, 'refused_pr_branch', rebuild(branch=REFUSED_BRANCH))
    refused(q, 'branch_required', rebuild(branch=''))


@pytest.mark.parametrize('has_pr, reason', [(True, 'branch_has_pr'),
                                            (None, 'github_unreadable:branch')])
def test_branch_must_have_no_pr(q, gh, has_pr, reason):
    chain(q)
    gh['branch_has_pr'] = has_pr
    refused(q, reason)


def test_superseded_pr_and_evidence_must_match_stored_rows(q, gh):
    chain(q)
    for number in (9999, DESIGN_PR, None):
        refused(q, 'superseded_pr', rebuild(rca={'superseded_pr': number}))
    for ref in ('nope', PRIOR, 'c999'):
        refused(q, 'evidence_ref', rebuild(rca={'evidence_ref': ref}))
    request = rebuild()
    request.context['failure_rca'] = {**request.context['failure_rca'], 'superseded_pr': 5}
    refused(q, 'failure_rca_mismatch', request)


def test_result_on_a_lineage_pr_is_held(q, gh):
    chain(q)
    q.enqueue(rebuild())
    ctx = q.get_task('rebuild').context

    def report(pr):
        return hold_mismatched_pr_result('rebuild', TaskResult(
            task_id='rebuild', status='completed', summary='built', pr_number=pr), ctx, q)
    for pr in (REFUSED_PR, DESIGN_PR):
        held, mismatch = report(pr)
        assert held.status == 'needs_human' and mismatch == (None, pr)
    result, mismatch = report(NEW_PR)
    assert result.status == 'completed' and mismatch is None


def test_result_on_a_lineage_pr_is_held_through_the_server(q, gh, tmp_db):
    chain(q)
    q.enqueue(rebuild())
    assert q.dequeue(role='implementer').task_id == 'rebuild'
    q.record_dispatch('rebuild', agent='claude', channel='api', raise_on_error=True)
    app = create_app(tmp_db, project='agent_crew', pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post(
            '/tasks/rebuild/result', headers={'X-Agent-Crew-Project': 'agent_crew'},
            json={'task_id': 'rebuild', 'status': 'completed', 'summary': 'built the design',
                  'findings': [], 'pr_number': REFUSED_PR, 'branch': NEW_BRANCH,
                  'commit': '1' * 40})
    assert response.status_code == 200, response.text
    stored = q.get_result('rebuild')
    assert stored.status == 'needs_human' and '#1515' in stored.summary
    assert not q.has_successor('rebuild')


# --- condition 4: one per issue and per refused roots -------------------------------

def test_renumbered_issue_reusing_the_refused_roots_is_refused(q, gh):
    from agent_crew.lineage_human_gate import _design_rebuild_spent, _project_rows
    chain(q)
    q.enqueue(rebuild())
    with q._connect() as conn:
        parsed = _project_rows(conn, 'agent_crew')
        by_id = {r['task_id']: (r, ctx) for r, ctx, *_ in parsed}
        (fields,) = admissions(q)
        roots = set(fields['refused_root_task_ids'])
        other = {'repo': REPO, 'issue': 2002}
        assert _design_rebuild_spent(conn, by_id, roots, other) == 'rebuild'
        assert _design_rebuild_spent(conn, by_id, set(), other) is None
    request = rebuild('renumbered', 'agent/renumbered', issue=2002)
    request.context['technical_extra_round']['issue'] = f'{REPO}#2002'
    denied(q, request, 'design_rebuild_round:slot_spent')
    assert len(admissions(q)) == 1


# --- condition 5: owner holds keep refusing -------------------------------------------

@pytest.mark.parametrize('gate', ['HOLD', 'STOP', 'HUMAN_GATE'])
def test_owner_gate_in_the_chain_refuses(q, gh, gate):
    chain(q, build={'owner_gate': gate})
    denied(q, rebuild(), 'owner_gate')
    assert admissions(q) == []


def test_owner_gate_or_risk_tag_on_the_row_refuses(q, gh):
    chain(q)
    denied(q, rebuild(owner_gate='HOLD'), 'owner_gate')
    denied(q, rebuild(capability_tags=['orders']), 'excluded_or_unknown_capability:orders')
    assert admissions(q) == []


def test_grant_authority_fields_are_still_checked(q, gh):
    chain(q)
    for key in ('issue', 'source', 'authority_version', 'authorizer'):
        denied(q, rebuild(grant={key: 'invalid'}), f'invalid_technical_extra_round:{key}')
    assert admissions(q) == []


# --- the rounds after it ---------------------------------------------------------------

def review_new(q, parent, name):
    finish(q, parent, NEW_PR)
    q.enqueue(TaskRequest(
        task_id=name, task_type='review', description='review', project='agent_crew',
        branch=NEW_BRANCH, context={
            'repo': REPO, 'issue': ISSUE, 'risk_tier': 1, 'pr_number': NEW_PR,
            'prev_task_id': parent,
            'fix_round': q.get_task(parent).context.get('fix_round', 0)}))
    finish(q, name, NEW_PR, 'request_changes')


def later(name, parent, finding, kind='technical_extra_round', **context):
    base = CORRECTIVE_RCA if kind != 'technical_extra_round' else RCA
    return row(name, branch=NEW_BRANCH, prev_task_id=parent, pr_number=NEW_PR,
               technical_extra_round={
                   **GRANT, 'grant_kind': kind, 'finding': f'c{finding}', 'failure_rca': {
                       **base, 'finding': str(finding), 'evidence_ref': parent}}, **context)


def test_normal_rounds_after_the_build_then_nothing(q, gh):
    chain(q)
    q.enqueue(rebuild())
    review_new(q, 'rebuild', 'n1')
    fix = fix_after(q, 'n1')
    assert fix is not None and q.get_task(fix).context['fix_round'] == 1
    review_new(q, fix, 'n2')
    assert fix_after(q, 'n2') is None
    assert q.enqueue(later('x1', 'n2', 111)) == 'x1'
    review_new(q, 'x1', 'n3')
    assert fix_after(q, 'n3') is None
    assert q.enqueue(later('x2', 'n3', 222)) == 'x2'
    review_new(q, 'x2', 'n4')
    assert fix_after(q, 'n4') is None

    denied(q, later('x3', 'n4', 333), 'extra_rounds_exhausted')
    escalation = {'model_escalation': {'claude': 'claude-fable-5-1'},
                  'implementer_agent': 'claude', 'reviewer_agent': 'codex'}
    denied(q, later('corr', 'n4', 444, 'corrective_round', **escalation),
           'corrective_rounds_exhausted')
    last = later('last', 'n4', 555, 'terminal_cause_round', **escalation)
    last.context['technical_extra_round'].update(
        authorizer='agent-crew', reason='The corrective round is spent.')
    last.context['technical_extra_round']['failure_rca'].update(triager_family='gemini')
    denied(q, last, 'terminal_rounds_exhausted')
    replacement = row('again', branch='agent/again', supersedes=NEW_PR, failure_rca={
        **RCA, 'superseded_pr': NEW_PR, 'evidence_ref': 'n4'})
    denied(q, replacement, 'replacement_roots_exhausted:design_rebuild_spent')
    denied(q, rebuild('second', 'agent/second'), 'design_rebuild_round:slot_spent')
    assert len(admissions(q)) == 1


def test_grant_walk_stops_at_the_rebuild_row(q, gh):
    chain(q)
    q.enqueue(rebuild())
    tasks = {t.task_id: t for t in q.list_tasks()}
    assert lineage_fix_round_grant(tasks, tasks[REFUSED]) == 0
    assert lineage_fix_round_grant(tasks, tasks['rebuild']) is None


def test_released_admission_frees_the_slot(q, gh):
    chain(q)
    q.enqueue(rebuild())
    q.cancel('rebuild')
    assert q.enqueue(rebuild('retry', 'agent/retry')) == 'retry'
    assert len(admissions(q)) == 2
