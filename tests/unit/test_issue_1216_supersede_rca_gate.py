"""#1216: superseding roots need an RCA record and inherit cap history.

alfred#405 c7586574502 §3: cap exhaustion triggers a deeper RCA and a
correction, not another root. Both doors out of an exhausted lineage — an
extra round (#1188) and a fresh "supersedes #N" root — take the same typed
record; the superseding root's fix rounds count against the lineage it
replaced; a per-task model escalation is honoured for that dispatch only.
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew import server
from agent_crew.lineage_human_gate import LineageHumanGateError
from agent_crew.pipeline import auto_enqueue_fix
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue

from tests.unit.test_issue_1081cr_lineage_admission import (  # noqa: F401
    GRANT, RCA, REPO, bind_intent, denied, exhausted, extra, q, refuse, review, task,
)

OLD_PR, NEW_PR = 1090, 1091
ROOT_RCA = {
    'category': 'IMPLEMENTATION',
    'observed': 'Two fix rounds re-applied the rejected serialization path.',
    'expected': 'The fix addresses the reviewer finding at its root.',
    'root_cause': 'The implementer never reproduced the failing head before editing.',
    'corrective_strategy': 'Reproduce the gate head first; escalate to claude-fable-5-1.',
    'evidence_ref': 'review2',
    'acceptance': 'The reproduced failure passes and an independent review approves.',
    'superseded_pr': OLD_PR,
}
SUPERSEDING = f'Fresh superseding root for PR #{OLD_PR} (its fix budget is exhausted).'


def root(name, description='bounded queue fix', **context):
    """An implement root on its own (future) PR: no pr_number, no grant."""
    return TaskRequest(task_id=name, task_type='implement', description=description,
                       project='agent_crew', branch=f'agent/{name}',
                       context={'repo': REPO, 'issue': 1081, 'risk_tier': 1,
                                'crew_run_branch': True, **context})


def independent_root(q, name, description='independent work', **context):
    """A root the lineage gate can prove independent of the spent lineage
    (rev3.1 D1 (c)): both sides are admitted intents with disjoint recorded
    scopes. A plain ``root()`` against a failed correction is UNKNOWN_LINEAGE."""
    bind_intent(q, 'spent-lineage', ['root'])
    bind_intent(q, f'{name}-op')
    return root(name, description, external_operation_id=f'{name}-op',
                changed_paths=[f'src/agent_crew/{name}.py'], **context)


def finish(q, name, pr, verdict=None):
    q.submit_result(name, TaskResult(
        task_id=name, status='completed', summary='result', pr_number=pr, verdict=verdict,
        findings=['HIGH queue.py:1 - finding'] if verdict == 'request_changes' else []))


def review_of(q, parent, name, pr, verdict='request_changes'):
    finish(q, parent, pr)
    q.enqueue(TaskRequest(task_id=name, task_type='review', description='review',
                          project='agent_crew', branch=f'agent/{parent}',
                          context={'repo': REPO, 'issue': 1081, 'risk_tier': 1,
                                   'pr_number': pr, 'prev_task_id': parent,
                                   'fix_round': q.get_task(parent).context.get('fix_round', 0)}))
    finish(q, name, pr, verdict)
    return name


def fix_after(q, review_id, notices=None):
    def notify(message):
        if notices is not None:
            notices.append(message)
        return True
    return auto_enqueue_fix(q, review_id, repo=REPO, pr_state_fn=lambda _: 'open',
                            comment_fn=lambda *a: None,
                            already_announced_fn=lambda *a: False,
                            coordinator_notify_fn=notify)


def spend_fix_rounds(q):
    """root → review (fix r1 admitted, cap 1) → review2 refused: budget spent."""
    q.enqueue(root('root', changed_paths=['src/agent_crew/queue.py']))
    review_of(q, 'root', 'review', OLD_PR)
    fix_id = fix_after(q, 'review')
    assert fix_id is not None and q.get_task(fix_id).context['fix_round'] == 1
    review_of(q, fix_id, 'review2', OLD_PR)
    assert fix_after(q, 'review2') is None
    terminal = q.get_task('review2').context['lineage_terminal_reason']
    assert terminal == 'successor_refused: fix_rounds_exhausted'


# --- door 2: a superseding root without the RCA record is refused ------------

@pytest.mark.parametrize('declaration', [
    {'description': SUPERSEDING},
    {'description': f'#716 root A engine (supersedes #{OLD_PR})'},
    {'pr_title': f'[agent: codex] root A (supersedes #{OLD_PR}) (Refs #716)'},
    {'issue_body': f'Scope: same as before.\n\nSupersedes #{OLD_PR}.'},
    {'description': f'retry; supersedes https://github.com/{REPO}/pull/{OLD_PR}'},
    {'supersedes': OLD_PR},
    {'supersedes': f'#{OLD_PR}'},
    {'supersedes': {'pr_number': OLD_PR}},
], ids=['body', 'title-form', 'pr_title', 'issue_body', 'url', 'int', 'hash', 'dict'])
def test_superseding_root_without_rca_is_refused(q, declaration):
    spend_fix_rounds(q)
    description = declaration.pop('description', 'bounded queue fix')
    denied(q, root('super', description, **declaration), 'superseding_root_requires_rca')


def test_absent_links_without_admitted_scope_cannot_establish_independence(q):
    """Rev3 L1 (d): the spent lineage is an admitted intent; a root with no
    intent of its own cannot be resolved against it and is never silently new."""
    from tests.unit.test_issue_1216_rev3 import intent
    spend_fix_rounds(q)
    intent(q, 'spent-lineage', ['root'])
    denied(q, root('plain', 'same issue, independent work'),
           'UNKNOWN_LINEAGE:work_intent_unresolved')


def test_superseding_root_with_rca_inherits_the_spent_fix_rounds(q):
    spend_fix_rounds(q)
    assert q.enqueue(root('super', SUPERSEDING, failure_rca=ROOT_RCA)) == 'super'
    inherited = q.get_task('super').context['cap_inherited_from']
    assert inherited == {'pr_numbers': [OLD_PR], 'root_task_ids': ['root'],
                         'fix_rounds': 1, 'extra_rounds': 0, 'corrective_rounds': 0,
                         'terminal_rounds': 0, 'exhausted': True}
    # The cap does not restart at 0: with max 1 and 1 inherited, no fix round.
    review_of(q, 'super', 'review-super', NEW_PR)
    notices = []
    assert fix_after(q, 'review-super', notices) is None
    ctx = q.get_task('review-super').context
    assert ctx['lineage_terminal_reason'] == 'successor_refused: fix_rounds_exhausted'
    assert any('inherited_rounds=1' in message for message in notices), notices


def test_superseding_root_chain_accumulates_history(q, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '2')
    spend_fix_rounds_2 = None  # cap 2: root spends r1, r2; review3 refused
    q.enqueue(root('root'))
    review_of(q, 'root', 'review', OLD_PR)
    fix1 = fix_after(q, 'review')
    review_of(q, fix1, 'review2', OLD_PR)
    fix2 = fix_after(q, 'review2')
    review_of(q, fix2, 'review3', OLD_PR)
    assert fix_after(q, 'review3') is None
    rca = {**ROOT_RCA, 'evidence_ref': 'review3'}
    q.enqueue(root('super', SUPERSEDING, failure_rca=rca))
    assert q.get_task('super').context['cap_inherited_from']['fix_rounds'] == 2
    # A root superseding the superseding root sees both lineages' rounds.
    review_of(q, 'super', 'review-super', NEW_PR)
    assert fix_after(q, 'review-super') is None
    rca2 = {**ROOT_RCA, 'evidence_ref': 'review-super', 'superseded_pr': NEW_PR}
    q.enqueue(root('super2', f'fresh superseding root of PR #{NEW_PR}', failure_rca=rca2))
    assert q.get_task('super2').context['cap_inherited_from']['fix_rounds'] == 2
    assert q.get_task('super2').context['cap_inherited_from']['root_task_ids'] == ['super']
    assert spend_fix_rounds_2 is None


# --- the record must be real --------------------------------------------------

@pytest.mark.parametrize('patch, reason', [
    ({'evidence_ref': 'the review said so'}, 'invalid_failure_rca:evidence_ref_unresolved'),
    ({'evidence_ref': 'no-such-task'}, 'invalid_failure_rca:evidence_ref_unresolved'),
    ({'evidence_ref': 'f' * 40}, 'invalid_failure_rca:evidence_ref_unresolved'),
    ({'superseded_pr': None}, 'invalid_failure_rca:lineage'),
    ({'superseded_pr': '1090'}, 'invalid_failure_rca:lineage'),
    ({'superseded_pr': 999}, 'invalid_failure_rca:lineage_mismatch'),
    ({'lineage_root_task_id': 'ghost'}, 'invalid_failure_rca:lineage_unresolved'),
    ({'category': 'MODEL_WEAK'}, 'invalid_failure_rca:category'),
    ({'root_cause': ' '}, 'invalid_failure_rca:root_cause'),
    ({'category': 'UNKNOWN'}, 'invalid_failure_rca:next_proof'),
])
def test_shape_alone_is_not_a_record(q, patch, reason):
    spend_fix_rounds(q)
    denied(q, root('super', SUPERSEDING, failure_rca={**ROOT_RCA, **patch}), reason)


@pytest.mark.parametrize('evidence', [
    'review2',                                                   # the refused review
    'c7649494239',                                               # its recorded reply comment
    f'https://github.com/{REPO}/pull/{OLD_PR}#issuecomment-7649494239',
    'GATE_HEAD',                                                 # the head it reviewed
])
def test_evidence_ref_names_a_failed_review_its_comment_or_its_head(q, evidence):
    spend_fix_rounds(q)
    head = 'a' * 40
    # What the refused review recorded: the head it judged and the comment
    # the reconciler persisted for its verdict. Only these resolve.
    q.patch_context('review2', {'reviewed_sha': head, 'chatgpt_reply_comment_id': 7649494239})
    if evidence == 'GATE_HEAD':
        evidence = head.upper()
    rca = {**ROOT_RCA, 'evidence_ref': evidence}
    assert q.enqueue(root('super', SUPERSEDING, failure_rca=rca)) == 'super'


def test_lineage_link_by_root_task_id(q):
    spend_fix_rounds(q)
    rca = {k: v for k, v in ROOT_RCA.items() if k != 'superseded_pr'}
    rca['lineage_root_task_id'] = 'root'
    q.enqueue(root('super', 'fresh root, same scope', supersedes='root', failure_rca=rca))
    assert q.get_task('super').context['cap_inherited_from']['fix_rounds'] == 1



def test_fix_rounds_of_a_gated_root_are_not_gated_again(q):
    spend_fix_rounds(q)
    q.enqueue(root('super', SUPERSEDING, failure_rca=ROOT_RCA, issue_body=SUPERSEDING))
    # A successor copies issue_body; it is not a root and carries no RCA.
    q.enqueue(TaskRequest(task_id='fix-super', task_type='implement', description='fix',
                          project='agent_crew', branch='agent/super',
                          context={'repo': REPO, 'issue': 1081, 'risk_tier': 1,
                                   'prev_task_id': 'super', 'fix_round': 1,
                                   'issue_body': SUPERSEDING}))
    assert q.get_task('fix-super') is not None


# --- door 1: the extra round carries the same record (#1188) ------------------

def test_extra_round_without_rca_is_a_typed_hold(q):
    exhausted(q)
    request = extra('extra1')
    del request.context['technical_extra_round']['failure_rca']
    denied(q, request, 'missing_failure_rca')
    request = extra('extra1')
    request.context['technical_extra_round']['failure_rca'] = {**RCA, 'evidence_ref': ''}
    denied(q, request, 'invalid_failure_rca:evidence_ref')
    assert q.enqueue(extra('extra1')) == 'extra1'


def test_inherited_extra_rounds_count_against_the_superseding_root(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')
    rca = {**ROOT_RCA, 'evidence_ref': 'review3'}
    q.enqueue(root('super', SUPERSEDING, failure_rca=rca, fix_round_grant=0))
    assert q.get_task('super').context['cap_inherited_from']['extra_rounds'] == 2
    review_of(q, 'super', 'review-super', NEW_PR)
    refuse(q, 'review-super')
    request = extra('third', 'review-super', 'c333', pr_number=NEW_PR)
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'review-super'
    denied(q, request, 'extra_rounds_exhausted')


# --- §5: corrective admission on the same lineage -----------------------------

INDEPENDENT = {'implementer_agent': 'claude', 'agent_override': 'claude',
               'reviewer_agent': 'chatgpt'}
CORRECTIVE_RCA = {
    **RCA, 'finding': '333',
    'corrective_strategy': 'Escalate the implementation to claude-fable-5-1 and '
                           'reproduce the gate head before editing.',
}


def corrective(name='corr', parent='review3', finding='c333', rca=None, **context):
    from agent_crew.lineage_human_gate import _finding_id
    request = extra(name, parent, finding, **{**INDEPENDENT, **context})
    request.context['technical_extra_round'] = {
        **request.context['technical_extra_round'], 'grant_kind': 'corrective_round',
        'failure_rca': {**CORRECTIVE_RCA, 'finding': _finding_id(finding), **(rca or {})}}
    return request


def two_rounds_spent(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')
    denied(q, extra('third', 'review3', 'c333'), 'extra_rounds_exhausted')


def test_corrective_round_past_the_cap_keeps_the_history(q):
    two_rounds_spent(q)
    escalation = {'claude': 'claude-fable-5-1'}
    assert q.enqueue(corrective(model_escalation=escalation)) == 'corr'
    events = [e for e in q.get_exec_state('root')['events']
              if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 3 and events[-1]['grant_kind'] == 'corrective_round'
    # One corrective round per lineage: the next refusal is final.
    review(q, 'corr', 'review4')
    refuse(q, 'review4')
    denied(q, corrective('corr2', 'review4', 'c444', model_escalation=escalation),
           'corrective_rounds_exhausted')


@pytest.mark.parametrize('context, rca, reason', [
    ({}, {}, 'corrective_round:model_escalation_required'),
    ({'model_escalation': {'codex': 'gpt-5.3-codex'}},
     {'corrective_strategy': 'Escalate to gpt-5.3-codex.'},
     'corrective_round:model_escalation_required'),
    ({'model_escalation': {'claude': 'claude-fable-5-1'}, 'reviewer_agent': 'claude_cloud'},
     {}, 'corrective_round:reviewer_not_independent'),
    ({'model_escalation': {'claude': 'claude-fable-5-1'}, 'reviewer_agent': ''},
     {}, 'corrective_round:reviewer_independence_unknown'),
    ({'model_escalation': {'claude': 'claude-fable-5-1'}},
     {'category': 'DESIGN'}, 'corrective_round:design_review_required'),
    ({'model_escalation': {'claude': 'claude-opus-5-5'}}, {},
     'invalid_model_escalation:not_in_corrective_strategy'),
])
def test_corrective_round_contract(q, context, rca, reason):
    two_rounds_spent(q)
    denied(q, corrective(rca=rca, **context), reason)



# --- per-task model escalation --------------------------------------------------

def _post(tmp_db, payload):
    app = server.create_app(tmp_db, project='agent_crew', pane_map={}, worktree_map={},
                            watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app) as client:
        return client.post('/tasks', json=payload,
                           headers={'X-Agent-Crew-Project': 'agent_crew'})


def _payload(task_id, **context):
    return {'task_id': task_id, 'task_type': 'implement', 'description': 'work',
            'branch': 'agent/1216', 'context': {'risk_tier': 1, 'repo': REPO,
                                                'issue': 1081, **context}}


def test_http_boundary_refuses_escalation_without_a_record(tmp_db, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    bad = _post(tmp_db, _payload('e1', model_escalation={'claude': 'claude-fable-5-1'}))
    assert bad.status_code == 422 and bad.json()['detail'] == 'invalid_model_escalation:rca_required'
    bad = _post(tmp_db, _payload('e2', model_escalation='claude-fable-5-1',
                                 failure_rca=ROOT_RCA))
    assert bad.json()['detail'] == 'invalid_model_escalation:shape'
    bad = _post(tmp_db, _payload('e3', model_escalation={'chatgpt': 'gpt-5.3'},
                                 failure_rca=ROOT_RCA))
    assert bad.json()['detail'] == 'invalid_model_escalation:provider:chatgpt'
    bad = _post(tmp_db, _payload('e4', model_escalation={'claude': 'claude-opus-5-5'},
                                 failure_rca=ROOT_RCA))
    assert bad.json()['detail'] == 'invalid_model_escalation:not_in_corrective_strategy'
    reserved = _post(tmp_db, _payload('e5', cap_inherited_from={'fix_rounds': 0}))
    assert reserved.status_code == 422
    assert reserved.json()['detail'] == 'reserved_context_key:cap_inherited_from'
    good = _post(tmp_db, _payload('e6', model_escalation={'claude': 'claude-fable-5-1'},
                                  failure_rca=ROOT_RCA))
    assert good.status_code == 201, good.text


def test_successors_do_not_inherit_the_escalation(q):
    q.enqueue(root('root', failure_rca=ROOT_RCA,
                   model_escalation={'claude': 'claude-fable-5-1'}))
    review_of(q, 'root', 'review', NEW_PR)
    fix_id = fix_after(q, 'review')
    assert fix_id is not None
    assert 'model_escalation' not in q.get_task(fix_id).context
    assert 'failure_rca' not in q.get_task(fix_id).context


def _dispatch_models(tmp_path, monkeypatch, port, *, agent, tasks):
    """Dispatch ``tasks`` into one ``agent`` worktree; return each argv."""
    worktree = tmp_path / agent
    worktree.mkdir()
    (worktree / '.git').mkdir()
    state_path = tmp_path / 'state.json'
    state_path.write_text(json.dumps({
        'worktrees': {agent: str(worktree)},
        'role_agents': {'implementer': agent, 'reviewer': agent, 'tester': 'script'},
    }))
    db_path = str(tmp_path / 'tasks.db')
    spawned = []

    async def fake_exec(*cmd, **_kwargs):
        spawned.append(list(cmd))

        class Process:
            pid = 1
            returncode = 0

            async def communicate(self):
                return b'', b''

            async def wait(self):
                return 0

        return Process()

    for key in ('AGENT_CREW_CLAUDE_MODEL', 'AGENT_CREW_CODEX_MODEL'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('AGENT_CREW_DISPATCHER', '1')
    monkeypatch.setenv('AGENT_CREW_WORKTREE_SYNC_DISABLED', '1')
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', fake_exec)
    monkeypatch.setattr(server, '_resolve_pr_head_branch', lambda *_a, **_kw: 'agent/1216')
    monkeypatch.setattr(server, '_prepare_worktree_for_task', lambda *_a, **_kw: None)
    monkeypatch.setattr(server, '_stash_dirty_worktree', lambda *_a, **_kw: '')
    monkeypatch.setattr(server, 'codex_session_for_cwd', lambda *_a, **_kw: '')
    monkeypatch.setattr(server, 'codex_context_exceeds_cap',
                        lambda *_a, **_kw: (False, {'provider': 'codex', 'bytes': 0}))
    monkeypatch.setattr(server, 'claude_context_exceeds_cap',
                        lambda *_a, **_kw: (False, {'provider': 'claude', 'bytes': 0}))
    app = server.create_app(db_path=db_path, state_path=str(state_path), pane_map={},
                            port=port, project='p', watchdog_disabled=True,
                            anomaly_disabled=True)
    with TestClient(app):
        queue = TaskQueue(db_path)
        for request in tasks:
            queue.enqueue(request)
            asyncio.run(app.state.dispatch_task(queue.dequeue(role='implementer'),
                                                'implementer'))
    return spawned


def _impl(task_id, **context):
    return TaskRequest(task_id=task_id, task_type='implement', description='work',
                       branch='agent/1216', project='p',
                       context={'risk_tier': 1, 'repo': REPO, 'issue': 1216, **context})


def _model_of(cmd):
    return cmd[cmd.index('--model') + 1] if '--model' in cmd else None


def test_claude_escalation_applies_to_that_dispatch_only(tmp_path, monkeypatch,
                                                         unused_tcp_port):
    escalated = _impl('escalated', failure_rca=ROOT_RCA,
                      model_escalation={'claude': 'claude-fable-5-1'})
    cmds = _dispatch_models(tmp_path, monkeypatch, unused_tcp_port, agent='claude',
                            tasks=[_impl('before'), escalated, _impl('after')])
    assert [_model_of(cmd) for cmd in cmds] == [None, 'claude-fable-5-1', None]
    assert all(cmd[:2] == ['claude', '-p'] for cmd in cmds)


def test_codex_escalation_and_pin(tmp_path, monkeypatch, unused_tcp_port):
    rca = {**ROOT_RCA, 'corrective_strategy': 'Escalate codex to gpt-5.3-codex.'}
    escalated = _impl('escalated', failure_rca=rca,
                      model_escalation={'codex': 'gpt-5.3-codex'})
    cmds = _dispatch_models(tmp_path, monkeypatch, unused_tcp_port, agent='codex',
                            tasks=[_impl('before'), escalated, _impl('after')])
    assert [_model_of(cmd) for cmd in cmds] == [None, 'gpt-5.3-codex', None]
    assert all(cmd[:2] == ['codex', 'exec'] and cmd[-1] == '-' for cmd in cmds)
    monkeypatch.setenv('AGENT_CREW_CODEX_MODEL', 'gpt-5.2-codex')
    assert server._resolve_codex_model() == 'gpt-5.2-codex'


def test_escalation_on_a_root_without_marker_still_needs_the_record(q):
    denied(q, root('r', model_escalation={'claude': 'claude-fable-5-1'}),
           'invalid_model_escalation:rca_required')
    assert q.enqueue(root('r', failure_rca=ROOT_RCA,
                          model_escalation={'claude': 'claude-fable-5-1'})) == 'r'


# --- review c7650395450 of PR #1217: the record must resolve, not parse -------
#
# P1 RCA_EVIDENCE_SHAPE_ONLY: evidence_ref resolved by syntax alone (any comment
# suffix, any task id or head anywhere in the project). P1 CAP_HISTORY_UNKNOWN_AS_
# ZERO: an unknown superseded PR inherited a zero history, i.e. the cap reset.
# P1 CORRECTIVE_HISTORY_RESET: a superseding root could spend a second corrective
# round because only the new root's own admissions were consulted.

def test_fabricated_comment_reference_is_not_evidence(q):
    spend_fix_rounds(q)
    for evidence in ('c999999999999999999',
                     f'https://github.com/{REPO}/issues/405#issuecomment-999999999999',
                     f'https://github.com/{REPO}/pull/{OLD_PR}#discussion_r123'):
        denied(q, root('super', SUPERSEDING, failure_rca={**ROOT_RCA, 'evidence_ref': evidence}),
               'invalid_failure_rca:evidence_ref_unresolved')


def test_comment_reference_resolves_through_the_failed_review_that_recorded_it(q):
    spend_fix_rounds(q)
    q.patch_context('review2', {'chatgpt_reply_comment_id': 7649494239,
                                'chatgpt_reply_url': f'https://github.com/{REPO}/pull/'
                                                     f'{OLD_PR}#issuecomment-7649494239'})
    for index, evidence in enumerate(
            ('c7649494239', 'issuecomment-7649494239',
             f'https://github.com/{REPO}/pull/{OLD_PR}#issuecomment-7649494239')):
        name = f'super{index}'
        assert q.enqueue(root(name, SUPERSEDING, failure_rca={**ROOT_RCA, 'evidence_ref': evidence})) == name


def test_evidence_must_identify_a_failed_gate_of_the_superseded_lineage(q):
    spend_fix_rounds(q)
    # An unrelated lineage on another PR, with its own refused review and head.
    q.enqueue(independent_root(q, 'plain'))
    review_of(q, 'plain', 'review-plain', NEW_PR)
    q.patch_context('review-plain', {'reviewed_sha': 'b' * 40})
    for evidence in ('review-plain', 'plain', 'b' * 40,
                     'root',          # a member, but not a failed review / gate
                     'no-such-task'):
        denied(q, root('super', SUPERSEDING, failure_rca={**ROOT_RCA, 'evidence_ref': evidence}),
               'invalid_failure_rca:evidence_ref_unresolved')
    # The superseded lineage's own refused review, and the head it reviewed.
    q.patch_context('review2', {'reviewed_sha': 'a' * 40})
    assert q.enqueue(root('super', SUPERSEDING, failure_rca={**ROOT_RCA, 'evidence_ref': 'a' * 40})) == 'super'


def test_extra_round_evidence_must_identify_a_failed_review_of_this_lineage(q):
    exhausted(q)
    request = extra('extra1')
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'c7207904048'
    denied(q, request, 'invalid_failure_rca:evidence_ref_unresolved')
    request = extra('extra1')
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'root'
    denied(q, request, 'invalid_failure_rca:evidence_ref_unresolved')
    assert q.enqueue(extra('extra1')) == 'extra1'    # evidence_ref: the refused review


def test_unknown_superseded_pr_is_a_typed_unresolved_predecessor(q):
    denied(q, root('super', 'supersedes #4242'), 'superseding_root_requires_rca')
    rca = {**ROOT_RCA, 'superseded_pr': 4242, 'evidence_ref': 'c7649494239'}
    denied(q, root('super', 'supersedes #4242', failure_rca=rca),
           'invalid_failure_rca:lineage_unresolved:pr:4242')
    # Mixed known + unknown targets: the unknown one still refuses.
    spend_fix_rounds(q)
    rca = {**ROOT_RCA, 'evidence_ref': 'review2'}
    denied(q, root('super', f'supersedes #{OLD_PR} and supersedes #4242', failure_rca=rca),
           'invalid_failure_rca:lineage_unresolved:pr:4242')
    assert q.enqueue(root('super', SUPERSEDING, failure_rca=rca)) == 'super'


def test_rca_link_must_name_the_lineage_the_root_declares(q):
    spend_fix_rounds(q)
    q.enqueue(independent_root(q, 'plain'))
    review_of(q, 'plain', 'review-plain', NEW_PR)
    rca = {k: v for k, v in ROOT_RCA.items() if k != 'superseded_pr'}
    rca['lineage_root_task_id'] = 'plain'
    rca['evidence_ref'] = 'review-plain'
    denied(q, root('super', SUPERSEDING, failure_rca=rca), 'invalid_failure_rca:lineage_mismatch')


def test_successor_shortcut_needs_a_stored_predecessor(q):
    from agent_crew.lineage_human_gate import admit_superseding_root
    spend_fix_rounds(q)
    # A bare fix_round is a root claim: gated, and refused without the record.
    denied(q, root('super', SUPERSEDING, fix_round=1), 'superseding_root_requires_rca')
    # A predecessor nothing recorded is not a successor link. The lineage gate
    # refuses the dangling reference first; the superseding gate, asked
    # directly, still gates the root instead of trusting the marker.
    for marker in ({'prev_task_id': 'ghost'}, {'prev_task_id': 'ghost', 'fix_round': 1}):
        denied(q, root('super', SUPERSEDING, **marker), 'unresolved_lineage_reference')
        request = root('super', SUPERSEDING, **marker)
        with q._connect() as conn, pytest.raises(LineageHumanGateError,
                                                 match='superseding_root_requires_rca'):
            admit_superseding_root(conn, project='agent_crew', description=request.description,
                                   task_context=request.context, task_id='super')
    # A stored predecessor alone is not proof of a prior supersession admission.
    request = root('fix-super', SUPERSEDING, prev_task_id='review2', fix_round=1)
    with q._connect() as conn, pytest.raises(LineageHumanGateError,
                                            match='superseding_root_requires_rca'):
        admit_superseding_root(conn, project='agent_crew', description=request.description,
                               task_context=request.context, task_id='fix-super')


def test_inherited_corrective_round_is_spent_for_the_superseding_root(q):
    two_rounds_spent(q)
    escalation = {'claude': 'claude-fable-5-1'}
    assert q.enqueue(corrective(model_escalation=escalation)) == 'corr'
    review(q, 'corr', 'review4')
    refuse(q, 'review4')
    rca = {**ROOT_RCA, 'evidence_ref': 'review4'}
    q.enqueue(root('super', SUPERSEDING, failure_rca=rca, fix_round_grant=0))
    inherited = q.get_task('super').context['cap_inherited_from']
    assert inherited['extra_rounds'] == 3 and inherited['corrective_rounds'] == 1
    review_of(q, 'super', 'review-super', NEW_PR)
    refuse(q, 'review-super')
    denied(q, corrective('corr2', 'review-super', 'c444', rca={'evidence_ref': 'review-super'},
                         pr_number=NEW_PR, model_escalation=escalation),
           'corrective_rounds_exhausted')


def test_design_review_ref_must_resolve_to_an_approved_review(q, monkeypatch):
    """A DESIGN corrective round cites a real accepted design request.

    The positive control is the real rev3 design request c7663125740 and the
    real ChatGPT approval c7663413239 on agent_crew#1216 (verbatim fixture);
    the reader is pointed at that thread the way production reads it.
    """
    from agent_crew import chatgpt_review as chatgpt
    from tests.unit import issue_1216_records as rec
    two_rounds_spent(q)
    escalation = {'claude': 'claude-fable-5-1'}
    rows = rec.thread(rec.REV3)
    monkeypatch.setattr(chatgpt.GhClient, '_api', lambda *a: rec.api_artifact(rec.REV3))
    monkeypatch.setattr(chatgpt.GhClient, 'comments', lambda *a: rows)
    binding = rec.binding(rows, rec.REV3[3])
    bad = {
        'c7663413239000': 'design_review_unresolved',           # nothing recorded
        f'https://github.com/{REPO}/issues/1216#issuecomment-{rec.REV1_RC[4]}':
            'design_review_unresolved',                         # real request_changes, other artifact
        'review3': 'design_review_unresolved',                  # a stored PR review is not this comment
    }
    for ref, reason in bad.items():
        denied(q, corrective(rca={'category': 'DESIGN', 'design_binding': binding,
                                  'design_review_ref': ref},
                             model_escalation=escalation), f'corrective_round:{reason}')
    good = {'category': 'DESIGN', 'design_binding': binding,
            'design_review_ref': f'https://github.com/{REPO}/issues/1216#issuecomment-{rec.REV3[4]}'}
    assert q.enqueue(corrective(rca=good, model_escalation=escalation)) == 'corr'


def test_pr_review_patched_into_a_design_approval_is_refused(q):
    """The former positive control (c7666587583 #1): a generic approved PR
    review whose context is patched into the approved-design shape after the
    fact was never dispatched with, nor accepted for, a design artifact."""
    two_rounds_spent(q)
    escalation = {'claude': 'claude-fable-5-1'}
    q.enqueue(independent_root(q, 'design-root', pr_number=2000))
    review_of(q, 'design-root', 'design-review', 2000, verdict='approve')
    binding = {'kind': 'pr', 'pr_number': 2000, 'head_sha': 'a' * 40,
               'artifact_path': 'docs/design/1126-fix-chain-admission-on-a01.md'}
    q.patch_context('design-review', {'chatgpt_reply_comment_id': 7642563235,
        'artifact_kind': 'design', 'design_binding': binding, 'reviewed_sha': 'a' * 40})
    assert q.get_task('design-review').verdict == 'approve'
    for ref in ('design-review', 'a' * 40,
                f'https://github.com/{REPO}/issues/44#issuecomment-7642563235'):
        denied(q, corrective(rca={'category': 'DESIGN', 'design_binding': binding,
                                  'design_review_ref': ref}, model_escalation=escalation),
               'corrective_round:design_review_unresolved')
    denied(q, corrective(rca={'category': 'DESIGN', 'design_review_ref': 'review3'},
                         model_escalation=escalation),
           'corrective_round:design_review_not_approved')
