"""#1558 / Alfred #717 site 4. Exercise the queue with real temporary governance files."""
import json

import pytest

from agent_crew import lineage_human_gate as gate
from agent_crew import next_admissible as hints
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
from tests.unit.test_issue_1216_supersede_rca_gate import corrective
from tests.unit.test_issue_1339_design_corrective import (
    complete_design,
    dispatch_design,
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
], ids=lambda value: '-'.join(map(str, value)) if isinstance(value, tuple) else None)
def test_project_signer_map(q, tmp_path, monkeypatch, case, check, args):
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)
    check(q, tmp_path, monkeypatch, *args)
