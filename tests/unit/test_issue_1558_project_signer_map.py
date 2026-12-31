"""#1558 / Alfred #717 site 4. Exercise the queue with real temporary governance files."""
import json

import pytest
from fastapi.testclient import TestClient

from agent_crew import lineage_human_gate as gate
from agent_crew import next_admissible as hints
from agent_crew import server
from agent_crew.cea import wiring
from agent_crew.protocol import TaskResult
from agent_crew.queue import TaskQueue
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    denied,
    design,
    exhausted,
    extra,
    signed_queue,
    task,
    two_plain,
)
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414 - shared fixture
from tests.unit.test_issue_1092_tier3_round import (
    RISK,
    SHA,
    admissions,
    refused_review,
    signed_request,
    wired_queue,
)
from tests.unit.test_issue_1194_lock_hold_r2 import _scenario
from tests.unit.test_issue_1216_supersede_rca_gate import corrective
from tests.unit.test_issue_1296_successor_identity import (
    BINDING,
    HEAD_B,
    failed_child,
    named,
)
from tests.unit.test_issue_1339_design_corrective import (
    complete_design,
    correction,
    dispatch_design,
)
from tests.unit.test_issue_1365_release_stale_receipts import (
    named_replacement,
    signed_for,
)
from tests.unit.test_issue_1459_timed_out_replacement import (
    _setup_xr1,
    _simulate_timeout,
)

CREW = 'agent_crew'
INVALID = 'invalid_technical_extra_round:authorizer'
MAP = 'project_coordinators.json'
INVENTORY = 'bot_inventory.json'
SIGNER = 'context.technical_extra_round.authorizer'


def _grant(q, path, patch, project, signer, refusal=None, claimed=None):
    exhausted(q)
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET project=?', (project,))
    request = extra('x')
    request.project = project
    request.context['technical_extra_round'].update(authorizer=signer, project=claimed or project)
    if refusal:
        denied(q, request, refusal)
        assert not admissions(q)
    else:
        assert q.enqueue(request) == 'x'
        event, = admissions(q)
        assert (event['project'], event['authorizer']) == (project, signer)


def _corrective(q, path, patch):
    two_plain(q)
    request = corrective(model_escalation={'claude': 'claude-fable-5-1'})
    request.context['technical_extra_round']['authorizer'] = CREW
    assert q.enqueue(request) == 'corr'


def _signed(q, path, patch, kind, projects=(CREW,), principals=(CREW,), refusal=None):
    if kind == 'tier3':
        q.enqueue(task('root', **RISK))
        refused_review(q, 'root', 'review', SHA)
        request = signed_request(path, patch, projects=projects, principals=principals)
        queue = wired_queue(q)
    else:
        two_plain(q)
        request = design('third', 'review3')
        queue = signed_queue(q, path, projects=projects, principals=principals)
    if refusal:
        denied(queue, request, f'{kind}_authority:{refusal}')
    else:
        request.context['technical_extra_round']['authorizer'] = CREW
        assert queue.enqueue(request) == request.task_id


def _maps(q, path, patch, fault, reason):
    inventory = path / INVENTORY
    mapping = path / MAP
    bots = json.loads(inventory.read_text())['bots']
    data = json.loads(mapping.read_text())
    overrides = data['coordinators']
    if fault == 'version':
        data['version'] = 2
    elif fault in ('claims', 'override', 'retired', 'repos'):
        bots.append({'name': 'other', 'repo': 'org/other' if fault == 'repos' else REPO,
                     'projects': [CREW], 'retained': fault != 'retired'})
        if fault == 'override':
            overrides[REPO] = {'bot': CREW, 'project': CREW}
    elif fault == 'null':
        overrides[REPO] = None
    elif fault in ('ghost', 'alfred'):
        overrides[REPO] = {'bot': fault, 'project': CREW}
    elif fault == 'multiple-projects':
        bots[0]['projects'].append('another')
    elif fault == 'duplicate-bot':
        bots.append({'name': CREW})
    elif fault == 'session':
        bots[0]['session'] = bots[1]['session'] = 'shared'
    elif fault == 'malformed':
        bots[-1]['retained'] = 1
    inventory.write_text(json.dumps({'bots': bots}))
    mapping.write_text(json.dumps(data))
    if fault == 'missing':
        mapping.unlink()
    elif fault == 'unset':
        patch.delenv('AGENT_CREW_CEA_SNAPSHOT_PATH')
    elif fault == 'json':
        inventory.write_text('{')
    elif fault == 'duplicate-key':
        mapping.write_text('{"version":1,"coordinators":{},"coordinators":{}}')
    _grant(q, path, patch, CREW, CREW, reason)


def _env(q, path, patch):
    patch.setenv('AGENT_CREW_PROJECT_COORDINATORS', '{"agent_crew":"trader"}')
    assert gate.lineage_authorizers(CREW) == {CREW}
    _grant(q, path, patch, CREW, 'trader', INVALID)


def _no_lookup(*args):
    pytest.fail('A request without a grant or a history read consulted the signer map')


def _history(q, path, patch, signer, missing):
    two_plain(q)
    signed_queue(q, path).enqueue(design('third', 'review3'))
    complete_design(q, dispatch_design(q, 'claude'))
    if missing:
        (path / MAP).unlink()
    with q._connect() as conn:
        conn.execute("UPDATE task_exec_events SET fields=json_set(fields,'$.authorizer',?) "
                     "WHERE event='lineage_extra_round_admitted'", (signer,))
    with patch.context() as guard:
        guard.setattr(gate, 'lineage_authorizers', _no_lookup)
        with q._connect() as conn:
            parsed = gate._project_rows(conn, CREW)
            by_id = {row['task_id']: (row, ctx) for row, ctx, *_ in parsed}
            history, _ = gate.superseded_cap_history(conn, parsed, by_id, {'root'})
            assert history['extra_rounds'] == 3
        denied(q, task('ordinary', prev_task_id='review4'), 'fix_budget_exhausted')
    denied(q, extra('fourth', 'review4', 'c444'),
           'MAP_UNAVAILABLE' if missing else 'extra_rounds_exhausted')


def _ordinary(q, path, patch):
    (path / MAP).unlink()
    patch.setattr(gate, 'lineage_authorizers', _no_lookup)
    exhausted(q)
    denied(q, task('ordinary', prev_task_id='review'), 'fix_budget_exhausted')


def _cap(q, path, patch):
    two_plain(q)
    request = extra('third', 'review3', 'c333')
    request.context['technical_extra_round']['authorizer'] = CREW
    denied(q, request, 'extra_rounds_exhausted')


def _hint(q, path, patch, rung):
    state = {'designs': 0}
    assert hints._rung_patch(CREW, rung, state, 'review')[SIGNER] == CREW
    (path / MAP).write_text(json.dumps({'version': 1, 'coordinators': {REPO: None}}))
    hint = hints._rung_patch(CREW, rung, state, 'review')
    assert SIGNER not in hint and hint['rung'] == rung and 'NO_COORDINATOR' in hint['reason']
    if rung == 'technical_extra_round':
        exhausted(q)
        with q._connect() as conn:
            assert hints.next_admissible_for_refusal(
                conn, project=CREW, reason='extra_rounds_exhausted', task_id='x',
                context=extra('x').context, dry_run=lambda _: pytest.fail('unsigned repost')) == hint


def _precheck(q, path, patch, cold):
    if cold:
        patch.setattr(TaskQueue, '_admission_precheck', lambda *a, **kw: None)
    assert 'extra1' in _scenario(q)
    event, = admissions(q)
    assert event['authorizer'] == CREW


def _post_design(q, path, patch, bound):
    two_plain(q)
    signed_queue(q, path).enqueue(design('third', 'review3'))
    complete_design(q, dispatch_design(q, 'claude'))
    request = correction()
    if bound:
        assert q.enqueue(request) == 'corr'
    else:
        request.context['technical_extra_round'].pop('task_id')
        denied(q, request, 'invalid_technical_extra_round:task_id')
        assert len(admissions(q)) == 3


def _replacement_evidence(q, patch, case):
    _setup_xr1(q, patch)
    failures = {
        'argv': ('config_error', 'prompt_too_large_for_argv', {}),
        '429': ('transient', 'transient_max_retries', {'provider_code': 'http_429'}),
        'failed': ('timeout', 'dispatcher_idle_timeout', {}),
    }
    if case in ('stopped', 'changed'):
        head = SHA if case == 'stopped' else HEAD_B
        q.patch_context('review', {'reviewed_sha': SHA})
        q.submit_result('xr1', TaskResult(task_id='xr1', status='needs_human', summary='Stopped', commit=head))
    elif case in failures:
        kind, reason, info = failures[case]
        _simulate_timeout(q, 'xr1', status='failed', dispatcher_failed=True,
                          kind=kind, reason=reason, extra_error_info=info)
    else:
        _simulate_timeout(q, 'xr1', final=case == 'final')
    if case in ('worker', 'legacy'):
        with q._connect() as conn:
            conn.execute("UPDATE task_exec_events SET fields=json_patch(fields, ?) "
                         "WHERE task_id='xr1' AND event='result'",
                         (json.dumps({'result_origin': 'worker' if case == 'worker' else None}),))
        assert q.claim_coordinator_notice('xr1', 'dispatcher_idle_timeout', detail=q.get_task('xr1').summary)
    elif case == 'commit':
        q.patch_context('xr1', {'commit': 'c' * 40})


def _provider_replacement(q, path, patch, case, refusal=None):
    failed_child(q, patch)
    _check_replacement(q, path, patch, case, refusal)


def _replacement(q, path, patch, case, refusal=None):
    _replacement_evidence(q, patch, case)
    _check_replacement(q, path, patch, case, refusal)


def _check_replacement(q, path, patch, case, refusal):
    """Check the signed scope even for evidence rejected before signature verification."""
    request = named()
    if case == 'evidence':
        request.context['technical_extra_round']['failure_rca'] = {
            **request.context['technical_extra_round']['failure_rca'], 'evidence_ref': 'xr1'}
    elif case == 'target':
        request.context['technical_extra_round']['replaces_task_id'] = 'other'
    elif case == 'moved':
        patch.setattr(TaskQueue, '_resolve_review_head', lambda *a: HEAD_B)
    elif case == 'identity':
        request.context['pr_number'] = 2222
    elif case == 'released':
        assert signed_for(q, path, 'old').enqueue(named_replacement('old')) == 'old'
        assert q.cancel_with_binding('old')[0]
    elif case == 'second':
        assert signed_queue(q, path, binding=BINDING).enqueue(named()) == 'rep'
        request.task_id = 'rep-2'
    binding = (*BINDING[:-1], request.task_id)
    if case == 'binding':
        binding = (*binding[:-1], 'other')
    signed = signed_queue(q, path, binding=binding)
    # Match the served CEA-off path. The lineage gate verifies the signed
    # decision itself, including when rejecting a second use.
    queue = TaskQueue(q.db_path, cea_providers=signed._cea_providers)
    snapshot = queue._round_snapshot(request, request.context, CREW)
    decision, = [d for d in snapshot.in_scope if d.decision_id.startswith('D-17983-DR-')]
    assert decision.projects == decision.principals == (CREW,)
    assert request.context['technical_extra_round']['authorizer'] == CREW
    if refusal:
        denied(queue, request, refusal)
        return
    if case == 'receipt':
        receipt = queue.authorize_task(request).receipt
        assert queue.enqueue_with_receipt(request, receipt) == request.task_id
    elif case == 'http':
        patch.setenv('AGENT_CREW_DISPATCHER', '0')
        patch.setattr(wiring, 'install_from_env', lambda **kw: wiring.Wiring(providers=queue._cea_providers))
        with TestClient(server.create_app(str(q.db_path), project=CREW)) as client:
            response = client.post('/tasks', json=request.__dict__, headers={'X-Agent-Crew-Project': CREW})
            assert response.status_code == 201, response.text
    else:
        assert queue.enqueue(request) == request.task_id
    assert admissions(q)[-1]['replacement_kind'] == 'named_post_spawn'
    if case == 'first':
        with pytest.raises(gate.LineageHumanGateError, match='replaces_task_id_already_used'):
            queue.enqueue(request)
        assert q.get_task('rep').status == 'pending'
        assert [a['admitted_task_id'] for a in admissions(q)] == ['xr1', 'rep']


@pytest.mark.parametrize('case,check,args', [
    (1, _grant, (CREW, CREW)), (1, _corrective, ()),
    (1, _signed, ('design',)), (1, _signed, ('tier3',)),
    *((2, _grant, (p, 'alfred', INVALID)) for p in (CREW, 'athena', 'alpha_engine')),
    (2, _grant, ('unmapped', 'alfred', 'NO_COORDINATOR')),
    (3, _grant, ('alfred', 'alfred')),
    *((4, _grant, (CREW, alias, INVALID)) for alias in ('agent-crew', 'coordinator')),
    (5, _grant, ('claude_autonomous_trader', 'trader')),
    (5, _grant, ('athena', 'athena-ops')), (5, _grant, ('athena', 'trader', INVALID)),
    *((6, _signed, (kind, projects, principals, reason))
      for kind in ('design', 'tier3') for projects, principals, reason in [
          ((CREW, 'alfred'), (CREW,), 'invalid_decision'),
          ((CREW,), (CREW, 'alfred'), 'invalid_principal'),
          ((CREW,), ('alfred',), 'invalid_principal'),
          ((CREW,), (), 'invalid_principal'),
      ]),
    *((7, _maps, (fault, reason)) for reason, faults in [
        ('MAP_UNAVAILABLE', ('unset', 'missing', 'json', 'version', 'malformed')),
        ('AMBIGUOUS', ('duplicate-key', 'claims', 'repos', 'duplicate-bot', 'session')),
        ('NO_COORDINATOR', ('null', 'multiple-projects')),
        ('UNKNOWN_BOT', ('ghost',)), ('NOT_OWN_REPO', ('alfred',)),
        (None, ('override', 'retired')),
    ] for fault in faults),
    (8, _env, ()),
    *((9, _history, (signer, missing)) for signer in ('alfred', 'agent-crew', 'coordinator', 'athena-ops')
      for missing in (True, False)),
    (10, _grant, (CREW, 'athena-ops', INVALID, 'athena')),
    (10, _grant, (CREW, CREW, None, 'athena')),
    (11, _ordinary, ()), (12, _cap, ()),
    *((13, _hint, (rung,)) for rung in ('technical_extra_round', 'design_round')),
    # PR 1559 review. Keep each replacement path on the same signed fixture.
    (1194, _precheck, (False,)), (1194, _precheck, (True,)),
    (1216, _post_design, (False,)), (1339, _post_design, (True,)),
    (1092, _replacement, ('stopped',)),
    (1092, _replacement, ('changed', 'commit_recorded')),
    (1282, _replacement, ('argv',)),
    (1296, _provider_replacement, ('identity', 'invalid_replaces_task_id')),
    (1296, _provider_replacement, ('binding', 'design_authority:missing_or_ambiguous')),
    (1296, _provider_replacement, ('receipt',)),
    (1296, _provider_replacement, ('first',)),
    (1296, _provider_replacement, ('http',)),
    (1296, _provider_replacement, ('moved', 'unknown_or_moved_pr_head')),
    (1296, _provider_replacement, ('target', 'replaces_task_id_mismatch')),
    (1365, _provider_replacement, ('released',)),
    (1403, _replacement, ('429',)),
    (1459, _replacement, ('nonfinal',)),
    (1459, _replacement, ('worker', 'worker_result_or_commit')),
    (1459, _replacement, ('legacy',)),
    (1459, _replacement, ('evidence',)),
    (1459, _replacement, ('final', 'final_timeout')),
    (1459, _replacement, ('failed',)),
    (1459, _replacement, ('commit', 'commit_recorded')),
    (1459, _replacement, ('first',)),
    (1459, _replacement, ('second', 'replaces_task_id_already_used')),
    (1459, _replacement, ('http',)),
], ids=lambda value: '-'.join(map(str, value)) if isinstance(value, tuple) else None)
def test_project_signer_map(q, tmp_path, monkeypatch, case, check, args):
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)
    check(q, tmp_path, monkeypatch, *args)
