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
    GRANT, RCA, REPO, denied, exhausted, extra, q, refuse, review, task,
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
    q.enqueue(root('root'))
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


def test_legitimate_root_without_supersede_marker_is_admitted(q):
    spend_fix_rounds(q)
    assert q.enqueue(root('plain', 'same issue, independent work')) == 'plain'
    assert 'cap_inherited_from' not in q.get_task('plain').context
    # Its fix cap is the ordinary one: a fix round is still admitted.
    review_of(q, 'plain', 'review-plain', NEW_PR)
    assert fix_after(q, 'review-plain') is not None


def test_superseding_root_with_rca_inherits_the_spent_fix_rounds(q):
    spend_fix_rounds(q)
    assert q.enqueue(root('super', SUPERSEDING, failure_rca=ROOT_RCA)) == 'super'
    inherited = q.get_task('super').context['cap_inherited_from']
    assert inherited == {'pr_numbers': [OLD_PR], 'root_task_ids': ['root'],
                         'fix_rounds': 1, 'extra_rounds': 0, 'exhausted': True}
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
    'c7649494239',                                               # the RCA comment
    f'https://github.com/{REPO}/issues/405#issuecomment-7649494239',
    f'https://github.com/{REPO}/pull/{OLD_PR}#discussion_r123',
    'GATE_HEAD',                                                 # the reviewed head
])
def test_evidence_ref_names_a_task_comment_or_gate_head(q, evidence):
    spend_fix_rounds(q)
    head = 'a' * 40
    if evidence == 'GATE_HEAD':
        q.patch_context('review2', {'reviewed_sha': head})
        evidence = head.upper()
    rca = {**ROOT_RCA, 'evidence_ref': evidence}
    assert q.enqueue(root('super', SUPERSEDING, failure_rca=rca)) == 'super'


def test_lineage_link_by_root_task_id(q):
    spend_fix_rounds(q)
    rca = {k: v for k, v in ROOT_RCA.items() if k != 'superseded_pr'}
    rca['lineage_root_task_id'] = 'root'
    q.enqueue(root('super', 'fresh root, same scope', supersedes='root', failure_rca=rca))
    assert q.get_task('super').context['cap_inherited_from']['fix_rounds'] == 1


def test_unknown_superseded_pr_inherits_nothing_but_still_needs_the_record(q):
    denied(q, root('super', 'supersedes #4242'), 'superseding_root_requires_rca')
    rca = {**ROOT_RCA, 'superseded_pr': 4242, 'evidence_ref': 'c7649494239'}
    q.enqueue(root('super', 'supersedes #4242', failure_rca=rca))
    assert q.get_task('super').context['cap_inherited_from'] == {
        'pr_numbers': [4242], 'root_task_ids': [], 'fix_rounds': 0,
        'extra_rounds': 0, 'exhausted': False}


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
    denied(q, extra('third', 'review-super', 'c333', pr_number=NEW_PR),
           'extra_rounds_exhausted')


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


def test_design_corrective_round_needs_an_approved_design_review_ref(q):
    two_rounds_spent(q)
    rca = {'category': 'DESIGN',
           'design_review_ref': f'https://github.com/{REPO}/issues/44#issuecomment-7642563235'}
    assert q.enqueue(corrective(rca=rca, model_escalation={'claude': 'claude-fable-5-1'})) == 'corr'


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
