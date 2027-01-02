"""#1391: one cause-routed admission on the exhausted lineage."""
import json

import pytest

from agent_crew import chatgpt_review
from agent_crew.protocol import TaskResult
from tests.unit import issue_1216_records as records
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    decision_id,
    denied,
    extra,
    refuse,
    review,
    signed_queue,
    task,
)
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414 - pytest fixture
from tests.unit.test_issue_1216_supersede_rca_gate import (
    NEW_PR,
    OLD_PR,
    ROOT_RCA,
    SUPERSEDING,
    corrective,
    fix_after,
    review_of,
    root,
)
from tests.unit.test_issue_1339_design_corrective import (
    correction,
)
from tests.unit.test_issue_1339_design_corrective import (
    design_queue as design_queue,  # noqa: PLC0414 - pytest fixture
)
from tests.unit.test_issue_1339_design_corrective import (
    offline_comments as offline_comments,  # noqa: PLC0414 - pytest fixture
)

RANKING = 'AGENT_CREW_TERMINAL_ESCALATION_MODELS'
REASON = 'The corrective round missed the concurrent admission path.'
BINDING = (REPO, '1081', 'root', 'review5', '555', 'last', str(records.REV3[3]))


@pytest.fixture
def corrected(design_queue, monkeypatch):
    q = design_queue
    monkeypatch.setenv(RANKING, json.dumps({
        'codex': ['strongest', 'strong', 'prior', 'weak'],
        'claude': ['new', 'claude-fable-5-1', 'old'],
    }))
    q.enqueue(correction())
    for node in ('root', 'extra1', 'extra2', 'third', 'corr'):
        agent = 'codex' if node == 'root' else 'agy-claude'
        q.record_attribution(node, agent=agent, task_type='implement',
                             model='prior' if agent == 'codex' else 'old')
    return q


@pytest.fixture
def spent(corrected):
    review(corrected, 'corr', 'review5')
    refuse(corrected, 'review5')
    return corrected


def terminal(name='last', parent='review5', finding='c555', category='IMPLEMENTATION',
             model='strong', family='codex', pr=OLD_PR, **rca):
    request = corrective(name, parent, finding, pr_number=pr, agent_override=family,
                         implementer_agent=family, reviewer_agent='chatgpt',
                         rca={'category': category, 'triager_family': 'gemini',
                              'evidence_ref': parent, 'corrective_strategy': f'Use {model}.', **rca})
    grant = request.context['technical_extra_round']
    grant.update(grant_kind='terminal_cause_round', authorizer='agent_crew', reason=REASON)
    if category in ('DESIGN', 'REQUIREMENT'):
        request.context['capability_id'] = 'lineage_design_round'
        grant['design_reconciliation'] = records.REV3[3]
    else:
        request.context['model_escalation'] = {family: model}
    return request


def last_event(q):
    return [e for e in q.get_exec_state('root')['events']
            if e['event'] == 'lineage_extra_round_admitted'][-1]


def supersede(q, predecessor):
    q.enqueue(root('super', SUPERSEDING, fix_round_grant=0,
                   failure_rca={**ROOT_RCA, 'evidence_ref': predecessor}))
    q.record_attribution('super', agent='claude', task_type='implement', model='old')
    review_of(q, 'super', 'review-super', NEW_PR)
    refuse(q, 'review-super')
    return q.get_task('super').context['cap_inherited_from']


def test_escalation_once_even_after_supersession(spent):
    q = spent
    assert q.enqueue(terminal()) == 'last'
    event = last_event(q)
    assert event['grant_kind'] == 'terminal_cause_round'
    assert event['reason'] == REASON and event['category'] == 'IMPLEMENTATION'
    assert event['route'] == 'escalation' and event['model_escalation'] == {'codex': 'strong'}
    denied(q, terminal('duplicate', finding='c666'), 'terminal_rounds_exhausted')
    review(q, 'last', 'review6')
    refuse(q, 'review6')
    denied(q, terminal('again', 'review6', 'c666', model='strongest'), 'terminal_rounds_exhausted')
    history = supersede(q, 'review6')
    assert history['terminal_rounds'] == 1 and history['extra_rounds'] == 5
    denied(q, terminal('again', 'review-super', 'c666', model='strongest', pr=NEW_PR),
           'terminal_rounds_exhausted')


def test_refused_test_and_different_implementer_family(corrected):
    q = corrected
    review(q, 'corr', 'approved', verdict='approve')
    q.enqueue(task('test', 'test', prev_task_id='approved'))
    q.submit_result('test', TaskResult(task_id='test', status='failed', summary='failed',
                    pr_number=OLD_PR, findings=['assertion failed'], error_info={
                        'kind': 'test_failure', 'script_test': {'new_failures': ['test_x']}}))
    assert fix_after(q, 'test') is None
    assert q.enqueue(terminal(parent='test', category='TEST_ENV')) == 'last'


def test_unspent_corrective_blocks_terminal_round(design_queue):
    denied(design_queue, terminal(parent='review4'), 'terminal_cause_round:ladder_not_exhausted')


def test_only_last_refusal_and_independent_rca(spent):
    q = spent
    denied(q, terminal(parent='sibling'), 'review_not_from_previous_round')
    denied(q, terminal(evidence_ref='review4'), 'invalid_failure_rca:evidence_ref')
    for family in ('codex', 'claude_cloud'):
        denied(q, terminal(triager_family=family), 'terminal_cause_round:triager_not_independent')
    denied(q, terminal(category='UNKNOWN', next_proof='inspect logs'), 'next_proof')
    denied(q, terminal(category='OTHER'), 'next_proof')
    request = terminal()
    del request.context['model_escalation']
    denied(q, request, 'model_escalation_required')
    request = terminal(category='REQUIREMENT')
    del request.context['technical_extra_round']['design_reconciliation']
    denied(q, request, 'design_reconciliation')
    request = terminal()
    request.context['technical_extra_round']['reason'] = ' '
    denied(q, request, 'reason')
    request = terminal()
    request.context['technical_extra_round']['authorizer'] = 'coordinator'
    denied(q, request, 'authorizer')
    request = terminal()
    request.context['reviewer_agent'] = 'codex'
    denied(q, request, 'reviewer_not_independent')


def test_missing_attribution_cannot_establish_independence(spent):
    with spent._connect() as conn:
        conn.execute("DELETE FROM task_attribution WHERE task_id='root'")
    denied(spent, terminal(), 'triager_independence_unknown')


def test_default_top_model_for_new_family(spent, monkeypatch):
    monkeypatch.delenv(RANKING)
    request = terminal(family='gemini', model='Gemini Neon (High)', triager_family='chatgpt')
    request.context['reviewer_agent'] = 'claude'
    assert spent.enqueue(request) == 'last'


def test_model_history_includes_reviews_and_earlier_grants(spent, monkeypatch):
    q = spent
    q.record_attribution('review4', agent='gemini', task_type='review', model='strongest')
    for model in ('prior', 'strongest'):
        denied(q, terminal(model=model), 'model_reused')
    denied(q, terminal(model='weak'), 'model_not_stronger')
    denied(q, terminal(model='unlisted'), 'model_not_allowed')
    # The corrective admission is the only record of this pin.
    denied(q, terminal(model='claude-fable-5-1', family='claude'), 'model_reused')
    # Before #1391 the pin was only present in the admitted task context.
    with q._connect() as conn:
        conn.execute("UPDATE task_exec_events SET fields=json_remove(fields,'$.model_escalation') "
                     "WHERE event='lineage_extra_round_admitted'")
    denied(q, terminal(model='claude-fable-5-1', family='claude'), 'model_reused')
    monkeypatch.setenv(RANKING, 'not JSON')
    denied(q, terminal(), 'model_not_allowed')


@pytest.mark.parametrize('stored, requested, reason', [
    ('Claude Opus 5.5 (High)', 'claude-fable-5-1', None),
    ('Claude Opus 5.5', 'claude-fable-5-1', None),
    ('Claude Opus 5.5 (High)', 'claude-opus-5-5', 'model_reused'),
    ('Claude Fable 5.1 (High)', 'claude-fable-5-1', 'model_reused'),
    ('Claude Fable 5.1 (High)', 'claude-opus-5-5', 'model_not_stronger'),
    ('Claude Opus 9 (High)', 'claude-fable-5-1', 'model_not_stronger'),
    ('Claude Opus 5.5 ()', 'claude-fable-5-1', 'model_not_stronger'),
    ('Claude Opus 5.5 (archived)', 'claude-fable-5-1', 'model_not_stronger'),
    ('Claude Opus 5.5 (High) (High)', 'claude-fable-5-1', 'model_not_stronger'),
    (b'Claude Opus 5.5 (High)', 'claude-fable-5-1', 'model_not_stronger'),
    ('Claude Opus 5.5 (High)', 'Claude Fable 5.1 (High)', 'model_not_allowed'),
    ('Claude Opus 5.5 (H\u0131gh)', 'claude-fable-5-1', 'model_not_stronger'),
    ('claude opus 5.5 (high)', 'claude-fable-5-1', 'model_not_stronger'),
    ('Claude Opus 5.5 (High)\n', 'claude-fable-5-1', 'model_not_stronger'),
    ('gpt-6.3-astra (xhigh)', 'gpt-6.3-astra', 'model_not_stronger'),
    ('Gemini Neon (High)', 'Gemini Neon (XHigh)', None),
    ('Gemini Neon (XHigh)', 'Gemini Neon (XHigh)', 'model_reused'),
    ('Gemini Neon (XHigh)', 'Gemini Neon (High)', 'model_not_stronger'),
    ('Gemini Neon (High) (XHigh)', 'Gemini Neon (XHigh)', 'model_not_stronger'),
    ('Gemini Neon (High) (High)', 'Gemini Neon (XHigh)', 'model_not_stronger'),
])
def test_display_name_has_the_rank_of_its_listed_model(monkeypatch, stored, requested, reason):
    from agent_crew.lineage_human_gate import _terminal_model_refusal

    order = {'claude': ['claude-fable-5-1', 'claude-opus-5-5'],
             'codex': ['gpt-6.3-astra'], 'gemini': ['Gemini Neon (XHigh)', 'Gemini Neon (High)']}
    monkeypatch.setenv(RANKING, json.dumps(order))
    family = {'c': 'claude', 'C': 'claude', 'g': 'codex', 'G': 'gemini'}[requested[0]]
    expected = reason and f'terminal_cause_round:{reason}'
    assert _terminal_model_refusal(family, requested, {(family, stored)}) == expected


def test_terminal_round_after_a_review_stored_with_a_display_name(spent, monkeypatch):
    monkeypatch.setenv(RANKING, json.dumps(
        {'claude': ['new', 'claude-fable-5-1', 'claude-opus-5-5', 'old']}))
    request = terminal(family='claude', model='new', triager_family='chatgpt')
    for unknown in ('Claude Opus 5.5 ()', 'Claude Opus 5.5 (archived)', b'Claude Opus 5.5 (High)'):
        spent.record_attribution('review4', agent='agy-claude', task_type='review', model=unknown)
        denied(spent, request, 'model_not_stronger')
    spent.record_attribution('review4', agent='agy-claude', task_type='review',
                             model='Claude Opus 5.5 (High)')
    assert spent.enqueue(request) == 'last'


def test_inherited_corrective_retains_implementers_and_models(spent):
    supersede(spent, 'review5')
    request = terminal(parent='review-super', pr=NEW_PR)
    rca = request.context['technical_extra_round']['failure_rca']
    rca['triager_family'] = 'codex'
    denied(spent, request, 'triager_not_independent')
    denied(spent, terminal(parent='review-super', model='prior', pr=NEW_PR), 'model_reused')
    rca['triager_family'] = 'gemini'
    assert spent.enqueue(request) == 'last'
    # The original root predates this admission. Its snapshot alone cannot
    # show the terminal slot consumed on the superseding root.
    denied(spent, terminal('again', finding='c666', model='strongest'), 'terminal_rounds_exhausted')


@pytest.mark.parametrize('category', ['DESIGN', 'REQUIREMENT'])
def test_new_signed_reconciliation_and_approved_design(spent, tmp_path, monkeypatch, category):
    q = spent
    rows = records.thread(records.REV3)
    monkeypatch.setattr(chatgpt_review.GhClient, '_api', lambda *a: records.api_artifact(records.REV3))
    monkeypatch.setattr(chatgpt_review.GhClient, 'comments', lambda *a: rows)
    request = terminal(category=category, design_review_ref=f'c{records.REV3[4]}',
                       design_binding=records.binding(rows, records.REV3[3]))
    grant = request.context['technical_extra_round']
    signed = signed_queue(q, tmp_path, binding=BINDING)
    grant['design_reconciliation'] = 7671297929
    denied(q, request, 'design_reconciliation_reused')
    grant['design_reconciliation'] = records.REV3[3]
    grant['failure_rca']['design_review_ref'] = 'review5'
    grant['failure_rca'].pop('design_binding')
    denied(q, request, 'design_review_not_approved')
    grant['failure_rca'].update(design_review_ref=f'c{records.REV3[4]}',
                                design_binding=records.binding(rows, records.REV3[3]))
    denied(q, request, 'design_authority:unverified')
    request.branch = 'agent/1391-reconciled-design'
    assert signed.enqueue(request) == 'last'
    event = last_event(q)
    assert event['route'] == 'design' and event['category'] == category
    assert event['design_decision_id'] == decision_id(*BINDING)
    review(q, 'last', 'review6')
    refuse(q, 'review6')
    denied(q, terminal('again', 'review6', 'c666'), 'terminal_rounds_exhausted')


def test_cancellation_releases_only_one_slot(spent):
    q = spent
    q.enqueue(terminal())
    assert q.cancel_with_binding('last')[0]
    assert not q.cancel_with_binding('last')[0]
    assert q.enqueue(terminal('replacement', model='strongest')) == 'replacement'
    review(q, 'replacement', 'review6')
    refuse(q, 'review6')
    denied(q, terminal('again', 'review6', 'c666'), 'terminal_rounds_exhausted')
    assert supersede(q, 'review6')['terminal_rounds'] == 1


def test_legacy_inherited_history_still_allows_plain_grant(q):
    q.enqueue(task('root'))
    review(q, 'root')
    refuse(q, 'review')
    supersede(q, 'review')
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET context=json_remove(context,'$.cap_inherited_from.terminal_rounds') "
                     "WHERE task_id='super'")
    request = extra('plain', 'review-super', pr_number=NEW_PR)
    request.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'review-super'
    assert q.enqueue(request) == 'plain'


def test_terminal_reconciliation_precedes_capability_mismatch(spent):
    """#1383 x #1391: the RCA category picks the route before the capability check."""
    q = spent
    # Design category on the design capability, no reconciliation: the
    # reconciliation is what is missing.
    request = terminal(category='DESIGN')
    del request.context['technical_extra_round']['design_reconciliation']
    denied(q, request, 'invalid_technical_extra_round:design_reconciliation;')
    # Plain category with a reconciliation is refused the same way.
    request = terminal()
    request.context['technical_extra_round']['design_reconciliation'] = records.REV3[3]
    denied(q, request, 'invalid_technical_extra_round:design_reconciliation;')
    # Plain category on the design capability is still the #1383 mismatch.
    request = terminal()
    request.context['capability_id'] = 'lineage_design_round'
    denied(q, request, 'design_capability_mismatch')
