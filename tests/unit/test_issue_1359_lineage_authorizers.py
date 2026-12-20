"""#1359: a named coordinator's authority follows the stored lineage project."""
import pytest

from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import (
    denied,
    design,
    exhausted,
    extra,
    refuse,
    review,
    signed_queue,
    two_plain,
)
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414 - shared fixture
from tests.unit.test_issue_1216_supersede_rca_gate import corrective
from tests.unit.test_issue_1296_successor_identity import BINDING, failed_child, named
from tests.unit.test_issue_1339_design_corrective import (
    complete_design,
    correction,
    dispatch_design,
)

ENV = 'AGENT_CREW_PROJECT_COORDINATORS'
INVALID = 'invalid_technical_extra_round:authorizer'


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr('agent_crew.github.pr_has_comment_containing', lambda *a, **kw: False)


def test_project_overrides(monkeypatch):
    monkeypatch.setenv(ENV, '{"athena": "new-ops", "other": "other-ops"}')
    assert gate.lineage_authorizers('athena') == {'alfred', 'new-ops'}
    assert gate.lineage_authorizers('other') == {'alfred', 'other-ops'}
    assert gate.lineage_authorizers('agent_crew') == {'alfred', 'agent-crew'}
    assert gate.lineage_authorizers('unknown') == {'alfred'}


@pytest.mark.parametrize('raw', ['{', '[]', '{"athena": ["ops"]}', '{"athena": " "}'])
def test_bad_override_warns_and_uses_defaults(monkeypatch, caplog, raw):
    monkeypatch.setenv(ENV, raw)
    assert gate.lineage_authorizers('athena') == {'alfred', 'athena-ops'}
    assert ENV in caplog.text


@pytest.mark.parametrize('bad_override', [False, True])
@pytest.mark.parametrize('kind', ['plain', 'corrective'])
def test_unmapped_project_requires_alfred_before_design(q, monkeypatch, bad_override, kind):
    exhausted(q)
    repo = 'truhojunbot-tech/unmapped'
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET project='unmapped', context=json_set(context, '$.repo', ?)",
                     (repo,))
    if bad_override:
        monkeypatch.setenv(ENV, '{"unmapped":')
    if kind == 'plain':
        request = extra('x1')
    else:
        request = corrective(parent='review', model_escalation={'claude': 'claude-fable-5-1'})
    request.project = 'unmapped'
    request.context['repo'] = repo
    grant = request.context['technical_extra_round']
    grant.update(issue=f'{repo}#1081', project='agent_crew', authorizer='coordinator')

    def admitted_authorizers():
        return [e['authorizer'] for e in q.get_exec_state('root')['events']
                if e['event'] == 'lineage_extra_round_admitted']

    denied(q, request, INVALID)
    assert admitted_authorizers() == []
    grant['authorizer'] = 'alfred'
    assert q.enqueue(request) == request.task_id
    assert admitted_authorizers() == ['alfred']


@pytest.mark.parametrize('project,allowed,foreign', [
    ('athena', 'athena-ops', 'agent-crew'),
    ('agent_crew', 'agent-crew', 'athena-ops'),
    ('unknown', 'alfred', 'athena-ops'),
])
def test_design_authority_ignores_grant_project(q, tmp_path, project, allowed, foreign):
    two_plain(q)
    # Keep the fixture repo and digest constant while varying only the lineage project.
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET project=?', (project,))
    queue = signed_queue(q, tmp_path, project=project, principals=[allowed])
    request = design('third', 'review3', authorizer=foreign)
    request.project = project
    grant = request.context['technical_extra_round']
    grant['project'] = 'athena' if foreign == 'athena-ops' else 'agent_crew'
    denied(q, request, INVALID)
    grant['authorizer'] = allowed
    assert queue.enqueue(request) == 'third'


def test_coordinator_cannot_skip_or_extend_plain_rounds(q):
    exhausted(q)

    def plain(name, parent, finding):
        request = extra(name, parent, finding)
        request.context['technical_extra_round']['authorizer'] = 'agent-crew'
        return request

    q.enqueue(plain('x1', 'review', 'c111'))
    review(q, 'x1', 'review2')
    refuse(q, 'review2')
    denied(q, design('early', 'review2', authorizer='agent-crew'), 'extra_rounds_exhausted')
    q.enqueue(plain('x2', 'review2', 'c222'))
    review(q, 'x2', 'review3')
    refuse(q, 'review3')
    denied(q, plain('x3', 'review3', 'c333'), 'extra_rounds_exhausted')


@pytest.mark.parametrize('authorizer', ['agent-crew', 'alfred'])
def test_stored_design_and_correction(q, tmp_path, authorizer):
    two_plain(q)
    signed_queue(q, tmp_path, principals=[authorizer]).enqueue(
        design('third', 'review3', authorizer=authorizer))
    complete_design(q, dispatch_design(q, 'claude'))
    request = correction()
    grant = request.context['technical_extra_round']
    grant['authorizer'] = 'athena-ops'
    denied(q, request, INVALID)
    grant['authorizer'] = 'agent-crew'
    assert q.enqueue(request) == 'corr'


def test_stored_event_cannot_grant_foreign_authority(q, tmp_path):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'))
    complete_design(q, dispatch_design(q, 'claude'))
    with q._connect() as conn:
        conn.execute("UPDATE task_exec_events SET fields=json_set(fields, '$.project', 'athena', "
                     "'$.authorizer', 'athena-ops') WHERE event='lineage_extra_round_admitted' "
                     "AND json_extract(fields,'$.admitted_task_id')='third'")
    denied(q, correction(), 'UNKNOWN_LINEAGE:cap_history')


@pytest.mark.parametrize('principal', ['athena-ops', 'agent-crew'])
def test_named_replacement_requires_local_snapshot_principal(q, tmp_path, monkeypatch, principal):
    failed_child(q, monkeypatch)
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET project='athena'")
    request = named()
    request.project = 'athena'
    request.context['technical_extra_round'].update(authorizer='athena-ops', project='agent_crew')
    queue = signed_queue(q, tmp_path, project='athena', binding=BINDING, principals=[principal])
    if principal == 'athena-ops':
        assert queue.enqueue(request) == 'rep'
    else:
        denied(queue, request, 'design_authority:invalid_principal')
