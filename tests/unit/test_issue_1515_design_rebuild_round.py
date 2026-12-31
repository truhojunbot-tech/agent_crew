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
from agent_crew.pipeline import (
    auto_enqueue_fix,
    hold_mismatched_pr_result,
    lineage_fix_round_grant,
)
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app
from tests.unit.test_issue_1081cr_lineage_admission import GRANT as BASE_GRANT
from tests.unit.test_issue_1081cr_lineage_admission import RCA, denied
from tests.unit.test_issue_1081cr_lineage_admission import (
    q as q,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1216_supersede_rca_gate import CORRECTIVE_RCA

REPO = 'truhojunbot-tech/athena'
ISSUE = 1634
GRANT = {**BASE_GRANT, 'issue': f'{REPO}#{ISSUE}', 'authorizer': 'athena-ops'}
DESIGN_PR, REFUSED_PR, NEW_PR = 1730, 1732, 1740
OLD_HEAD, TIP = 'a' * 40, 'd' * 40
NEW_HEAD = '9a69639afa1b44b29d2eb115627adcd81789db90'
MERGE = 'cb83d477b7d44b83eb4a04e75b134aec840416be'
REFUSED_AT = 1798506823  # 2026-12-29T01:13:43Z
PATH = 'docs/design/1634b-same-setup-outcomes.md'
FILES = f'pulls/{DESIGN_PR}/files?per_page=100&page='
REFUSED_BRANCH, NEW_BRANCH = 'agent/athena1634p2-same-setup-join', 'agent/rebuild'
PRIOR, REFUSED = 'design-review-1', 'review-fix-1732-x4-cl-r0'
APPROVED = 'review-1730-1634-v314-line-rule-gpt-c'


def fix_after(q, review):
    return auto_enqueue_fix(q, review, repo=REPO, pr_state_fn=lambda _: 'open',
                            comment_fn=lambda *a: None, already_announced_fn=lambda *a: False,
                            coordinator_notify_fn=lambda *a: True)


def _post(db, payload):
    app = create_app(db, project='athena', pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        return client.post('/tasks', headers={'X-Agent-Crew-Project': 'athena'}, json=payload)


def row(name, kind='implement', branch='agent/x', **context):
    return TaskRequest(task_id=name, task_type=kind, description='bounded queue fix',
                       project='athena', branch=branch,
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
    with q._connect() as conn:
        conn.execute("UPDATE task_exec_events SET at=? WHERE task_id=? AND event='successor_refused'",
                     (REFUSED_AT, REFUSED))
    times = design2(REFUSED_AT) if design2 else {
        'dispatched': REFUSED_AT + 10, 'accepted': REFUSED_AT + 20}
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


def entry(**fields):
    return {'filename': PATH, 'status': 'modified', 'additions': 230, 'deletions': 3, **fields}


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
        f'{root}/{FILES}1': [entry()],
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
    assert facts['landed_at'] > facts['subject']['refused_at'] and facts['text_changed'] is True
    assert facts['subject']['refused_review'] == REFUSED
    ctx = q.get_task('rebuild').context
    assert 'prev_task_id' not in ctx
    assert ctx['lineage_root_task_id'] == 'rebuild'
    stamp = design_rebuild_stamp(ctx)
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
    (f'{FILES}1', 'github_unreadable:design_files'),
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


def test_design_merged_before_the_last_code_refusal(q, gh):
    chain(q)
    old = pull(DESIGN_PR, NEW_HEAD, 'docs/design', merged=True)
    old['merged_at'] = '2026-12-29T01:13:42Z'
    gh[f'{gh["root"]}/pulls/{DESIGN_PR}'] = old
    gh[f'{gh["root"]}/commits/{MERGE}/pulls'] = [old]
    refused(q, 'design_merge_not_newer')


@pytest.mark.parametrize('listed', [
    [], [entry(filename='src/x.py')], [entry(additions=0, deletions=0)],
    [entry(status='removed', additions=0)],
    [entry(filename='docs/design/moved.md', status='renamed', previous_filename=PATH)],
], ids=['no_files', 'other_file', 'zero_lines', 'removed', 'renamed_away'])
def test_design_pr_that_does_not_change_the_design(q, gh, listed):
    chain(q)
    gh[f'{gh["root"]}/{FILES}1'] = listed
    refused(q, 'design_text_unchanged')


@pytest.mark.parametrize('listed', [
    {'message': 'x'}, ['x'], [entry(additions=None)], [entry(deletions=-1)],
    [entry(status=None)], [entry(status='')], [entry(status='weird')],
])
def test_malformed_design_diff_is_unreadable(q, gh, listed):
    chain(q)
    gh[f'{gh["root"]}/{FILES}1'] = listed
    refused(q, 'github_unreadable:design_files')


@pytest.mark.parametrize('status', ['added', 'modified', 'renamed', 'copied', 'changed'])
def test_design_diff_is_read_past_its_first_page(q, gh, status):
    chain(q)
    page = f'{gh["root"]}/{FILES}'
    gh[f'{page}1'] = [entry(filename=f'src/{n}.py') for n in range(100)]
    refused(q, 'github_unreadable:design_files')
    gh[f'{page}2'] = [entry(status=status)]
    assert q.enqueue(rebuild()) == 'rebuild'


@pytest.mark.parametrize('changes', [True, False])
def test_rca_naming_another_approved_review_has_no_effect(q, gh, changes):
    """The review's repro: the build's stored RCA is patched to an older design."""
    q.enqueue(row('design-0', branch='docs/design'))
    finish(q, 'design-0', DESIGN_PR)
    design_review(q, 'design-review-0', 'design-0', 'f' * 40)
    chain(q, before='design-review-0')
    q.patch_context('build', {'failure_rca': {
        **CORRECTIVE_RCA, 'design_review_ref': 'design-review-0',
        'design_binding': q.get_task('design-review-0').context['design_binding']}})
    if changes:
        assert q.enqueue(rebuild()) == 'rebuild'
    else:
        gh[f'{gh["root"]}/{FILES}1'] = [entry(filename='src/x.py')]
        refused(q, 'design_text_unchanged')


def test_binding_patched_onto_a_code_review_does_not_hide_its_refusal(q, gh):
    chain(q, design2=lambda at: {'dispatched': at - 20, 'accepted': at - 10})
    q.patch_context(REFUSED, {'design_binding': q.get_task(PRIOR).context['design_binding']})
    refused(q, 'design_review_not_newer')


def test_new_root_replaces_incoming_links_and_survives_restart(q, gh, tmp_db):
    chain(q)
    request = rebuild(lineage_root_task_id='design-1', parent_task_id=APPROVED)
    assert TaskQueue(tmp_db).enqueue(request) == 'rebuild'
    stored = TaskQueue(tmp_db).get_task('rebuild').context
    assert stored['lineage_root_task_id'] == 'rebuild'
    assert 'prev_task_id' not in stored and 'parent_task_id' not in stored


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
    app = create_app(tmp_db, project='athena', pane_map={}, worktree_map={},
                     watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        response = client.post(
            '/tasks/rebuild/result', headers={'X-Agent-Crew-Project': 'athena'},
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
        parsed = _project_rows(conn, 'athena')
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

def review_new(q, parent, name, branch=NEW_BRANCH):
    finish(q, parent, NEW_PR)
    q.enqueue(TaskRequest(
        task_id=name, task_type='review', description='review', project='athena',
        branch=branch, context={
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
    events = q.get_exec_state('rebuild')['events']
    assert [e['admitted_task_id'] for e in events
            if e['event'] == 'lineage_extra_round_admitted'] == ['x1', 'x2']

    denied(q, later('x3', 'n4', 333), 'extra_rounds_exhausted')
    other = later('x3', 'n4', 333)
    other.branch = 'agent/other'
    denied(q, other, 'extra_rounds_exhausted')
    other.context['pr_number'] = 1799
    denied(q, other, 'extra_rounds_exhausted')
    escalation = {'model_escalation': {'claude': 'claude-fable-5-1'},
                  'implementer_agent': 'claude', 'reviewer_agent': 'codex'}
    denied(q, later('corr', 'n4', 444, 'corrective_round', **escalation),
           'corrective_rounds_exhausted')
    last = later('last', 'n4', 555, 'terminal_cause_round', **escalation)
    last.context['technical_extra_round'].update(
        authorizer='athena-ops', reason='The corrective round is spent.')
    last.context['technical_extra_round']['failure_rca'].update(triager_family='gemini')
    denied(q, last, 'terminal_rounds_exhausted')
    replacement = row('again', branch='agent/again', supersedes=NEW_PR, failure_rca={
        **RCA, 'superseded_pr': NEW_PR, 'evidence_ref': 'n4'})
    denied(q, replacement, 'replacement_roots_exhausted:design_rebuild_spent')
    denied(q, rebuild('second', 'agent/second'), 'design_rebuild_round:slot_spent')
    assert len(admissions(q)) == 1


# --- #1571: inherited rounds after the rebuild lands ----------------------------

ROOT_PR, BATCH_PR, OTHER_PR = 1756, 1759, 1760
ROOT_HEAD = 'b' * 40


def spent_build(q, gh, *, root_pr=ROOT_PR, siblings=()):
    chain(q)
    q.enqueue(rebuild(branch='agent/root'))
    finish(q, 'rebuild', root_pr)
    q.enqueue(row('root-review', 'review', prev_task_id='rebuild', pr_number=root_pr))
    finish(q, 'root-review', root_pr, 'request_changes')
    for name, number in siblings:
        q.enqueue(row(name, prev_task_id='rebuild'))
        finish(q, name, number)
    # Put the earlier builds before pull()'s fixed merge time.
    with q._connect() as conn:
        builds = ['rebuild'] + [name for name, _ in siblings]
        conn.executemany("UPDATE tasks SET created_at=? WHERE task_id=?",
                         [(REFUSED_AT + 100, name) for name in builds])

    # A closed leaf whose head was carried by a squash merge to main.
    api = gh['root']
    leaf = pull(ROOT_PR, ROOT_HEAD, 'agent/root', merged=False)
    leaf['state'] = 'closed'
    batch = pull(BATCH_PR, ROOT_HEAD, 'agent/integration', merged=True)
    batch.update(body=f'Integration-of: #{ROOT_PR}@{ROOT_HEAD}', merge_commit_sha=TIP)
    gh[f'{api}/pulls/{ROOT_PR}'] = leaf
    gh[f'{api}/commits/{ROOT_HEAD}/pulls'] = [batch]
    gh[f'{api}/pulls/{BATCH_PR}'] = batch
    gh[f'{api}/commits/{TIP}/pulls'] = [batch]
    gh[f'{api}/pulls/{OTHER_PR}'] = pull(OTHER_PR, 'c' * 40, 'agent/other', merged=False)

    q.enqueue(row('second', branch=NEW_BRANCH, prev_task_id='rebuild', pr_number=NEW_PR,
                  fix_round_grant=1))
    review_new(q, 'second', 'n1')
    fix = fix_after(q, 'n1')
    assert fix is not None
    review_new(q, fix, 'n2')
    assert fix_after(q, 'n2') is None
    for name, parent, review, finding in [('x1', 'n2', 'n3', 111), ('x2', 'n3', 'n4', 222)]:
        assert q.enqueue(later(name, parent, finding)) == name
        review_new(q, name, review)
        assert fix_after(q, review) is None


def correction(name='corr', parent='n4', finding=333, *, terminal=False):
    kind = 'terminal_cause_round' if terminal else 'corrective_round'
    request = later(name, parent, finding, kind, implementer_agent='claude',
                    reviewer_agent='codex', model_escalation={'claude': 'claude-fable-5-1'})
    if terminal:
        grant = request.context['technical_extra_round']
        grant['reason'] = 'The corrective round is spent.'
        grant['failure_rca']['triager_family'] = 'gemini'
    return request


def test_landed_rebuild_still_requires_correction_before_terminal(q, gh):
    spent_build(q, gh)
    denied(q, correction(terminal=True), 'terminal_cause_round:ladder_not_exhausted')
    denied(q, later('x3', 'n4', 444), 'extra_rounds_exhausted')


def test_landed_rebuild_allows_one_correction_and_cached_recheck(q, gh, monkeypatch):
    spent_build(q, gh)
    stamp = design_rebuild_stamp(q.get_task('rebuild').context)
    precheck = q._admission_precheck

    def recheck(conn, task, context, **kwargs):
        assert precheck(conn, task, context, **kwargs).grant
        reads = gh['reads']
        # #1404 normally refreshes outside the lock. Exercise the cache-only
        # snapshot under a real write lock as well.
        conn.execute('BEGIN IMMEDIATE')
        snapshot = q._read_admission_snapshot(conn, task, context, **kwargs)
        assert gh['reads'] == reads
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr(q, '_admission_precheck', recheck)
        assert q.enqueue(correction()) == 'corr'
    assert design_rebuild_stamp(q.get_task('rebuild').context) == stamp
    review_new(q, 'corr', 'n5')
    assert fix_after(q, 'n5') is None
    denied(q, correction('again', 'n5', 555), 'corrective_rounds_exhausted')


@pytest.mark.parametrize('terminal, reason', [
    (False, 'corrective_rounds_exhausted'), (True, 'terminal_rounds_exhausted'),
])
def test_root_pr_keeps_both_counts_even_with_a_landed_sibling(q, gh, terminal, reason):
    spent_build(q, gh, root_pr=NEW_PR, siblings=[('sibling', ROOT_PR)])
    denied(q, correction(terminal=terminal), reason)


@pytest.mark.parametrize('path', [
    f'pulls/{ROOT_PR}', 'branches/main', f'commits/{TIP}/pulls',
])
def test_unreadable_rebuild_landing_keeps_stamp(q, gh, path):
    spent_build(q, gh)
    del gh[f'{gh["root"]}/{path}']
    denied(q, correction(), 'corrective_rounds_exhausted')


def test_closed_rebuild_without_integration_keeps_stamp(q, gh):
    spent_build(q, gh)
    gh[f'{gh["root"]}/commits/{ROOT_HEAD}/pulls'] = []
    denied(q, correction(), 'corrective_rounds_exhausted')


@pytest.mark.parametrize('number', [OTHER_PR, None], ids=['unlanded', 'missing-pr'])
def test_unproven_sibling_keeps_stamp(q, gh, number):
    spent_build(q, gh, siblings=[('sibling', number)])
    denied(q, correction(), 'corrective_rounds_exhausted')


def test_conflicting_implement_pr_keeps_stamp(q, gh):
    spent_build(q, gh, siblings=[('sibling', ROOT_PR)])
    q.patch_context('sibling', {'pr_number': NEW_PR})
    denied(q, correction(), 'corrective_rounds_exhausted')


def test_unlanded_pr_named_only_in_stamp_keeps_counts(q, gh):
    spent_build(q, gh)
    stamp = design_rebuild_stamp(q.get_task('rebuild').context)
    q.patch_context('rebuild', {'cap_inherited_from': {**stamp, 'pr_numbers': [OTHER_PR]}})
    denied(q, correction(), 'corrective_rounds_exhausted')
    q.patch_context('rebuild', {'cap_inherited_from': {**stamp, 'pr_numbers': [DESIGN_PR]}})
    assert q.enqueue(correction()) == 'corr'


def test_newer_implement_on_landed_pr_keeps_stamp(q, gh):
    spent_build(q, gh, siblings=[('sibling', ROOT_PR)])
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=? WHERE task_id='sibling'", (REFUSED_AT + 7200,))
    denied(q, correction(), 'corrective_rounds_exhausted')


def test_zero_inherited_counts_skip_landing_reads(q, gh):
    spent_build(q, gh)
    stamp = design_rebuild_stamp(q.get_task('rebuild').context)
    q.patch_context('rebuild', {'cap_inherited_from': {
        **stamp, 'corrective_rounds': 0, 'terminal_rounds': 0}})
    reads = gh['reads']
    assert q.enqueue(correction()) == 'corr'
    assert gh['reads'] == reads


def follow_ups(q, db, moved_review):
    branch = 'agent/other' if moved_review else NEW_BRANCH
    review_new(q, 'rebuild', 'n1', branch)
    if not moved_review:
        fix = fix_after(q, 'n1')
        assert fix is not None
        finish(q, fix, NEW_PR)
    outcomes = []
    for i, target in enumerate((branch, NEW_BRANCH)):
        child = row(f'again-{i}', branch=target, prev_task_id='n1', pr_number=NEW_PR)
        response = _post(db, child.__dict__)
        outcomes.append(response.status_code)
        if response.status_code == 201:
            finish(q, child.task_id, NEW_PR)
    return outcomes


@pytest.mark.parametrize('moved_review', [True, False], ids=['moved-review', 'repeated-builds'])
def test_follow_ups_use_the_ordinary_root_rules(q, gh, tmp_path, tmp_db, moved_review):
    """#1515 x2: compare the r2 requests with an ordinary root, including manual rows."""
    db = str(tmp_path / 'ordinary.db')
    ordinary = TaskQueue(db)
    root = row('rebuild', branch=NEW_BRANCH, lineage_root_task_id='rebuild')
    del root.context['fix_round_grant']
    ordinary.enqueue(root)
    chain(q)
    q.enqueue(rebuild())
    expected = follow_ups(ordinary, db, moved_review)
    assert set(expected) <= {201, 409}
    assert follow_ups(q, tmp_db, moved_review) == expected
    assert len(admissions(q)) == 1
    assert 'prev_task_id' not in q.get_task('rebuild').context
    assert not any(e['event'] == 'lineage_extra_round_admitted'
                   for e in q.get_exec_state('rebuild')['events'])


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


# --- the work_intent it binds to (PR 1517 r3) -------------------------------------------

LINEAGE = ('design-1', PRIOR, 'design-2', 'build', REFUSED, APPROVED)


def intent(q, name, ids=()):
    """A ``work_intents`` row for the athena lineage, bound to ``ids``."""
    record = dict(external_operation_id=name, project='athena', repo=REPO, issue=ISSUE,
                  coordinator_identity='coordinator', coordinator_session='session',
                  priority=1, risk_tier=1, execution_slo_s=300)
    with q._connect() as conn:
        q._insert_work_intent_on(conn, record, None, 1)
        for node in ids:
            q._bind_work_intent_on(conn, name, node, 2, project='athena')


def events_of(q, name):
    with q._connect() as conn:
        return [r['event'] for r in conn.execute(
            'SELECT event FROM task_exec_events WHERE task_id=?', (name,))]


@pytest.mark.parametrize('bound', [LINEAGE, ('build',), (APPROVED,)],
                         ids=['whole-chain', 'refused-build', 'approved-review'])
def test_rebuild_may_not_join_an_intent_holding_another_root(q, gh, bound):
    """The reviewer's repro: op-1634 holds the refused lineage, the rebuild carries it."""
    chain(q)
    intent(q, 'op-1634', bound)
    before = q.get_work_intent('op-1634')
    refused(q, 'work_intent_bound_to_other_root', rebuild(external_operation_id='op-1634'))
    assert q.get_work_intent('op-1634') == before
    assert before['task_ids'] == list(bound)
    assert events_of(q, 'rebuild') == []
    # The slot is still free: the same request without the binding is admitted.
    assert q.enqueue(rebuild()) == 'rebuild'
    assert q.get_work_intent('op-1634') == before


def test_rebuild_may_not_join_an_intent_whose_binding_is_unreadable(q, gh):
    chain(q)
    intent(q, 'op-1634')
    with q._connect() as conn:
        conn.execute("UPDATE work_intents SET task_ids='{' WHERE external_operation_id='op-1634'")
    # _intent_lineage refuses the unreadable binding first; the gate's own
    # check fails closed on it as well, so no reading order admits the row.
    denied(q, rebuild(external_operation_id='op-1634'), 'UNKNOWN_LINEAGE:work_intent_binding')
    assert admissions(q) == []
    with q._connect() as conn:
        from agent_crew.lineage_human_gate import _rebuild_intent_holds_other_root
        assert _rebuild_intent_holds_other_root(conn, {'external_operation_id': 'op-1634'})
        assert not _rebuild_intent_holds_other_root(conn, {'external_operation_id': 'op-none'})
        assert not _rebuild_intent_holds_other_root(conn, {'external_operation_id': ''})


def test_rebuild_on_a_fresh_intent_binds_and_runs_its_rounds(q, gh):
    chain(q)
    intent(q, 'op-new')
    assert q.enqueue(rebuild(external_operation_id='op-new')) == 'rebuild'
    assert q.get_work_intent('op-new')['task_ids'] == ['rebuild']
    stored = q.get_task('rebuild').context
    assert stored['external_operation_id'] == 'op-new'
    assert stored['lineage_root_task_id'] == 'rebuild' and 'prev_task_id' not in stored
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
    assert len(admissions(q)) == 1
    assert q.get_work_intent('op-new')['task_ids'] == ['rebuild']


def test_rebuild_on_a_fresh_intent_can_be_cancelled_and_retried(q, gh):
    chain(q)
    intent(q, 'op-new')
    assert q.enqueue(rebuild(external_operation_id='op-new')) == 'rebuild'
    q.cancel('rebuild')
    assert q.enqueue(rebuild('retry', 'agent/retry')) == 'retry'
    assert len(admissions(q)) == 2
    assert q.get_work_intent('op-new')['task_ids'] == ['rebuild']
