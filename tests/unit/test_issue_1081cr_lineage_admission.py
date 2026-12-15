"""Admission uses real result/cascade refusal, never result disposition guesses."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_crew.pipeline import auto_enqueue_fix, auto_enqueue_test
from agent_crew.protocol import TaskRequest, TaskResult
from agent_crew.queue import TaskQueue
from agent_crew.server import create_app

ALFRED_ROOT = Path(os.environ.get('ALFRED_ROOT', Path.home() / 'alfred'))
REPO = 'truhojunbot-tech/agent_crew'
BASE = {'repo': REPO, 'issue': 1081, 'pr_number': 1090, 'risk_tier': 1,
        'crew_run_branch': True, 'fix_round_grant': 0}
GRANT = {'grant_kind': 'technical_extra_round', 'authority_version': '405-v1.1',
         'issue': f'{REPO}#1081', 'finding': 'c7207904048',
         'authorizer': 'coordinator', 'source': 'owner:17253'}


@pytest.fixture
def q(tmp_db, monkeypatch):
    monkeypatch.setenv('AGENT_CREW_REVIEW_FIX_MAX_ROUNDS', '1')
    monkeypatch.setenv('AGENT_CREW_CEA_MODE', 'off')
    monkeypatch.setattr(TaskQueue, '_resolve_review_head', lambda *a: '')
    return TaskQueue(tmp_db)


def task(name, kind='implement', **context):
    return TaskRequest(task_id=name, task_type=kind, description='bounded queue fix',
                       project='agent_crew', branch='agent/1081cr-test',
                       context={**BASE, **context})


def finish(q, name, verdict=None):
    q.submit_result(name, TaskResult(task_id=name, status='completed', summary='result',
                                    pr_number=1090, verdict=verdict,
                                    findings=['HIGH queue.py:1 - finding'] if verdict == 'request_changes' else []))


def review(q, parent, name='review', verdict='request_changes', **context):
    finish(q, parent)
    q.enqueue(task(name, 'review', prev_task_id=parent, **context))
    finish(q, name, verdict)
    return name


def refuse(q, name):
    assert auto_enqueue_fix(q, name, repo=REPO, pr_state_fn=lambda _: 'open',
                            comment_fn=lambda *a: None,
                            coordinator_notify_fn=lambda _: True) is None
    assert q.get_task(name).context['lineage_terminal_reason'].startswith('successor_refused: fix_')


def extra(name, parent='review', finding='c7207904048', **context):
    return task(name, prev_task_id=parent,
                technical_extra_round={**GRANT, 'finding': finding}, **context)


def exhausted(q, **context):
    q.enqueue(task('root', **context))
    review(q, 'root')
    refuse(q, 'review')


def denied(q, request, reason=None):
    from agent_crew.lineage_human_gate import LineageHumanGateError
    with pytest.raises(LineageHumanGateError, match=reason or 'LINEAGE_HUMAN_GATE') as e:
        q.enqueue(request)
    assert q.get_task(request.task_id) is None
    return e.value


def test_committed_review_waits_for_cascade_refusal(q):
    q.enqueue(task('root'))
    review(q, 'root')
    denied(q, extra('too-early'), 'durable_refusal_required')
    refuse(q, 'review')
    assert q.enqueue(extra('extra1')) == 'extra1'
    error = denied(q, extra('duplicate', finding='c222'), 'review_already_used')
    assert error.admitted_task_id == 'extra1'


def test_two_rounds_require_their_own_refused_review(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    denied(q, extra('early2', 'review2', 'c222'), 'durable_refusal_required')
    refuse(q, 'review2')
    error = denied(q, extra('same', 'review2', 'issuecomment-7207904048'), 'finding_reused')
    assert error.admitted_task_id == 'extra1'
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')
    denied(q, extra('third', 'review3', 'c333'), 'extra_rounds_exhausted')
    events = [e for e in q.get_exec_state('root')['events'] if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 2


def test_approve_result_and_tester_never_authorize_extra(q):
    exhausted(q)
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'approved', verdict='approve')
    denied(q, extra('race', 'approved', 'c222'), 'durable_refusal_required')
    tester = auto_enqueue_test(q, 'approved', repo=REPO, pr_state_fn=lambda _: 'open')
    assert tester is not None
    denied(q, extra('after-test', 'approved', 'c222'), 'durable_refusal_required')


@pytest.mark.parametrize('context', [
    {'capability_tags': ['orders']}, {'capability_tags': ['risk']},
    {'capability_tags': ['caps']}, {'capability_tags': ['credentials']},
    {'capability_tags': ['payments']}, {'capability_tags': ['external_publishing']},
    {'capability_tags': ['irreversible_removal']}, {'capability_tags': ['unknown']},
    {'risk_tier': None}, {'owner_gate': 'HUMAN_GATE'}, {'owner_gate': 'HOLD'},
    {'owner_gate': 'STOP'}, {'owner_gate': 'PARK'},
])
def test_excluded_unknown_and_owner_gated_lineages(q, context):
    exhausted(q, **context)
    denied(q, extra('blocked'))


@pytest.mark.parametrize('field', list(GRANT))
def test_missing_and_malformed_authority(q, field):
    exhausted(q)
    grant = dict(GRANT)
    del grant[field]
    denied(q, task('missing', prev_task_id='review', technical_extra_round=grant))
    grant[field] = 'invalid'
    denied(q, task('malformed', prev_task_id='review', technical_extra_round=grant))


def test_same_pr_exhaustion_blocks_but_other_pr_is_independent(q):
    exhausted(q)
    denied(q, task('fresh'))
    assert q.enqueue(task('new-pr', pr_number=2222)) == 'new-pr'
    assert q.enqueue(task('unrelated', issue=2222, pr_number=3333)) == 'unrelated'


def test_caller_marker_is_not_cascade_authority(q):
    q.enqueue(task('root'))
    review(q, 'root', lineage_terminal_reason='successor_refused: fix_grant_exhausted')
    denied(q, extra('forged'), 'durable_refusal_required')


def test_normal_unexhausted_lineage_unchanged(q):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1)
    assert auto_enqueue_fix(q, 'review', repo=REPO, pr_state_fn=lambda _: 'open') is not None


def test_concurrent_admission_serializes_and_reports_survivor(q):
    exhausted(q)
    def attempt(name):
        try:
            return q.enqueue(extra(name, finding='c111' if name == 'a' else 'c222'))
        except Exception as e:
            return e
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ['a', 'b']))
    winner = next(x for x in results if isinstance(x, str))
    error = next(x for x in results if not isinstance(x, str))
    assert error.code == 'LINEAGE_HUMAN_GATE'
    assert error.admitted_task_id == winner


def test_http_grant_schema_and_typed_conflict(q):
    exhausted(q)
    with TestClient(create_app(str(q.db_path), project='agent_crew')) as client:
        request = extra('http-extra')
        response = client.post('/tasks', json=request.__dict__,
                               headers={'X-Agent-Crew-Project': 'agent_crew'})
        assert response.status_code == 201, response.text
        request = extra('http-second')
        response = client.post('/tasks', json=request.__dict__,
                               headers={'X-Agent-Crew-Project': 'agent_crew'})
        assert response.status_code == 409, response.text
        assert response.json()['detail']['error'] == 'LINEAGE_HUMAN_GATE'
        assert response.json()['detail']['admitted_task_id'] == 'http-extra'


def test_port_cap_also_produces_durable_admission_authority(q):
    q.enqueue(task('root', fix_round_grant=10))
    review(q, 'root', fix_round_grant=10, fix_round=1)
    refuse(q, 'review')
    assert q.get_task('review').context['lineage_terminal_reason'] == 'successor_refused: fix_rounds_exhausted'
    q.enqueue(extra('extra'))


def test_sibling_refusal_cannot_start_parallel_second_round(q):
    q.enqueue(task('root'))
    review(q, 'root')
    refuse(q, 'review')
    q.enqueue(task('sibling', 'review', prev_task_id='root'))
    finish(q, 'sibling', 'request_changes')
    refuse(q, 'sibling')
    q.enqueue(extra('extra1'))
    denied(q, extra('parallel', 'sibling', 'c222'), 'review_not_from_previous_round')


def test_preexisting_child_blocks_grant_even_without_admission_event(q):
    q.enqueue(task('root'))
    review(q, 'root')
    q.enqueue(task('existing-child', prev_task_id='review'))
    refuse(q, 'review')
    error = denied(q, extra('duplicate'), 'review_already_used')
    assert error.admitted_task_id == 'existing-child'


def test_admission_event_rolls_back_if_task_insert_fails(q):
    from agent_crew.queue import TaskAlreadyExistsError
    exhausted(q)
    request = extra('root')
    receipt = q.authorize_task(request).receipt
    with pytest.raises(TaskAlreadyExistsError):
        q.enqueue_with_receipt(request, receipt)
    assert not any(e['event'] == 'lineage_extra_round_admitted'
                   for e in q.get_exec_state('root')['events'])
    q.enqueue(extra('valid'))


def test_old_root_is_not_retroactively_authorized(q, monkeypatch):
    from agent_crew.lineage_human_gate import _TECHNICAL_AUTHORITY_START
    with monkeypatch.context() as patch:
        patch.setattr('agent_crew.queue.time.time', lambda: _TECHNICAL_AUTHORITY_START - 1)
        q.enqueue(task('root'))
    review(q, 'root')
    refuse(q, 'review')
    denied(q, extra('retroactive'), 'nonretroactive_lineage')


def test_unsigned_owner_claim_cannot_bypass_lineage_gate(q):
    from agent_crew.lineage_human_gate import LineageHumanGateError
    exhausted(q)
    request = task('unsigned-owner')
    receipt = q.authorize_task(request).receipt
    receipt['decision'] = 'ALLOW'
    receipt['reuse'] = {'approved_by': 'owner', 'approver_identity_verified': True}
    with pytest.raises(LineageHumanGateError):
        q.enqueue_with_receipt(request, receipt)


def test_unexhausted_legacy_reference_does_not_add_new_policy(q):
    assert q.enqueue(task('legacy', prev_task_id='missing-legacy-parent')) == 'legacy'


@pytest.mark.parametrize("mode", ["test", "shadow", "off"])
def test_verified_scoped_owner_receipt_can_admit(q, tmp_path, monkeypatch, mode):
    from agent_crew.cea.engine import EngineConfig
    from agent_crew.cea.receipt import DecisionRev, MatchedCapability
    from tests.unit.test_sev0_cea_engine import (
        DECISION, FakeSnapshot, FakeRegistry, FakeRuntime, FakeBudget, FakeGate,
    )
    exhausted(q)
    key = tmp_path / 'receipt.key'
    key.write_bytes(b'lineage-test-signing-key')
    capability = MatchedCapability(id='technical.queue', owner='owner', repo=REPO)
    approval = DecisionRev('OWNER-1081', 'c' * 32,
                           capabilities=('reuse:technical.queue',), projects=('agent_crew',))
    providers = {
        'snapshots': FakeSnapshot(decisions=(DECISION, approval), in_scope=(DECISION, approval)),
        'capabilities': FakeRegistry(matches=(capability,)),
        'runtime': FakeRuntime(), 'budgets': FakeBudget(), 'gates': FakeGate(),
    }
    owner_queue = TaskQueue(q.db_path, cea_config=EngineConfig(mode='test', key_path=str(key)),
                            cea_providers=providers)
    request = task('owner-approved', capability_id='technical.queue')
    auth = owner_queue.authorize_task(request)
    assert auth.receipt['decision'] in ('ALLOW', 'REVIEW'), auth.receipt['reason']
    assert auth.receipt['reuse']['approver_identity_verified'] is True
    assert owner_queue.cea_engine('agent_crew').verify(auth.receipt)
    from agent_crew.cea import callsites
    from unittest.mock import patch
    monkeypatch.setattr(owner_queue, '_cea_config_override',
                        EngineConfig(mode=mode, key_path=str(key)))
    with patch.object(callsites, 'gate_enqueue', wraps=callsites.gate_enqueue) as gate:
        assert owner_queue.enqueue_with_receipt(request, auth.receipt) == 'owner-approved'
    assert gate.call_count == 1
    if mode == 'off':
        assert owner_queue.get_task('owner-approved').context['cea_enqueue']['reason'].startswith(
            'CEA_MODE_OFF:')


def test_cap_refusal_survives_default_branch_replay(q, monkeypatch):
    exhausted(q)
    monkeypatch.setattr('agent_crew.pipeline._default_branches', lambda *a, **kw: None)
    assert auto_enqueue_fix(q, 'review', repo=REPO, pr_state_fn=lambda _: 'open',
                            coordinator_notify_fn=lambda _: True) is None
    events = q.get_exec_state('review')['events']
    assert any(e['event'] == 'successor_refused'
               and e.get('terminal_reason') == 'successor_refused: default_branch_unverified'
               for e in events)
    denied(q, task('fresh-after-replay'), 'fix_budget_exhausted')
    assert q.get_task('review').context['lineage_terminal_reason'] == (
        'successor_refused: fix_grant_exhausted')
    q.enqueue(extra('authorized-after-replay'))


def test_context_overwrite_cannot_hide_durable_cap_refusal(q):
    exhausted(q)
    q.merge_task_context('review', {'lineage_terminal_reason': 'successor_refused: default_branch_unverified'})
    denied(q, task('fresh-after-overwrite'), 'fix_budget_exhausted')
    # Both matching predecessor facts are still required for an extra round.
    denied(q, extra('extra-after-overwrite'), 'durable_refusal_required')


@pytest.mark.parametrize('legacy_context', [
    {}, {'repo': None}, {'risk_tier': None}, {'capability_tags': ['payments']},
])
def test_fresh_chain_ignores_unrelated_legacy_capabilities(q, monkeypatch, legacy_context):
    from agent_crew.lineage_human_gate import _TECHNICAL_AUTHORITY_START
    with monkeypatch.context() as patch:
        patch.setattr('agent_crew.queue.time.time', lambda: _TECHNICAL_AUTHORITY_START - 1)
        q.enqueue(task('legacy', pr_number=999, **legacy_context))
    exhausted(q)
    assert q.enqueue(extra('fresh-extra')) == 'fresh-extra'


@pytest.mark.parametrize('receipt_update', [
    "decision='HUMAN_GATE'", "runtime_state='HOLD'", "runtime_state='STOP'",
    "runtime_state='PARK'", """human_gate_state='{"state":"PENDING"}'""",
    """human_gate_state='{"state":"DENIED"}'""",
])
@pytest.mark.parametrize('fresh_root', [False, True])
def test_unrelated_issue_receipt_still_blocks_extra_round(q, receipt_update, fresh_root):
    q.enqueue(task('unrelated', pr_number=999))
    exhausted(q)
    with q._connect() as conn:
        # Receipts are append-only. Preserve the stored receipt and append
        # the historical owner-gate state at the next sequence.
        field, value = receipt_update.split('=', 1)
        columns = [row['name'] for row in conn.execute(
            "PRAGMA table_info(authorization_receipts)") if row['name'] != 'row_id']
        expressions = [
            'seq + 1' if column == 'seq' else value if column == field else column
            for column in columns
        ]
        conn.execute(
            f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
            f"SELECT {', '.join(expressions)} FROM authorization_receipts "
            "WHERE receipt_id=(SELECT receipt_id FROM tasks WHERE task_id='unrelated') "
            "ORDER BY seq DESC LIMIT 1"
        )
    request = (task('blocked-by-receipt', pr_number=None,
                    lineage_root_task_id='blocked-by-receipt')
               if fresh_root else extra('blocked-by-receipt'))
    denied(q, request, 'owner_gate:receipt')


@pytest.mark.parametrize('root_context', [
    {}, {'lineage_root_task_id': 'fresh-root'}, {'lineage_root_id': 'fresh-root'},
    {'root_task_id': 'fresh-root'},
])
def test_fresh_root_on_exhausted_issue_is_admitted(q, root_context):
    exhausted(q)
    # Old issue history can also contain unresolved legacy references.
    q.merge_task_context('root', {'lineage_root_task_id': 'missing-legacy-root'})
    assert q.enqueue(task('fresh-root', pr_number=None, **root_context)) == 'fresh-root'


@pytest.mark.parametrize('canary_applied, receipt_id, held', [
    (0, 'held', False),
    (1, 'held', True),
    (1, None, False),
])
@pytest.mark.parametrize('fresh_root', [False, True])
def test_unrelated_issue_canary_hold_still_blocks_extra_round(
        q, fresh_root, canary_applied, receipt_id, held):
    q.enqueue(task('unrelated', pr_number=999))
    exhausted(q)
    with q._connect() as conn:
        conn.execute(
            "UPDATE tokenomics_shadow_receipts SET canary_applied=?, canary_cea_receipt_id=? "
            "WHERE task_id='unrelated'", (canary_applied, receipt_id),
        )
    request = (task('blocked-by-canary', pr_number=None)
               if fresh_root else extra('blocked-by-canary'))
    if held:
        denied(q, request, 'owner_gate:canary_HELD')
    else:
        assert q.enqueue(request) == request.task_id


def test_same_pr_conflicting_issue_still_blocks_extra_round(q):
    q.enqueue(task('unrelated'))
    finish(q, 'unrelated')
    exhausted(q)
    # Admission normalizes issue aliases; model conflicting legacy storage.
    with q._connect() as conn:
        conn.execute(
            "UPDATE tasks SET context=json_set(context, '$.issue_number', 2222) "
            "WHERE task_id='unrelated'"
        )
    denied(q, extra('blocked-by-issue'), 'conflicting_lineage_issue')


def test_missing_chain_repo_still_blocks_extra_round(q):
    exhausted(q, repo=None)
    denied(q, extra('blocked-by-repo'), 'unknown_capability:repo')


def test_linked_implement_without_pr_still_requires_grant(q):
    exhausted(q)
    denied(q, task('continuation', pr_number=None, prev_task_id='review'),
           'fix_budget_exhausted')


@pytest.mark.parametrize('marker', ['lineage_root_task_id', 'parent_task_id', 'root_task_id'])
def test_no_pr_marker_inherits_exhaustion(q, marker):
    exhausted(q)
    denied(q, task('legacy-continuation', pr_number=None, **{marker: 'root'}),
           'fix_budget_exhausted')


def test_unrelated_missing_root_does_not_poison_second_chain(q):
    exhausted(q)
    q.merge_task_context('root', {'lineage_root_task_id': 'absent'})
    q.enqueue(task('b', pr_number=None, lineage_root_task_id='b', fix_round_grant=1))
    review(q, 'b', 'b-review', fix_round_grant=1, pr_number=2222)
    child = auto_enqueue_fix(q, 'b-review', repo=REPO, pr_state_fn=lambda _: 'open')
    assert child is not None
    review(q, child, 'b-refused', pr_number=2222)
    refuse(q, 'b-refused')
    assert q.enqueue(extra('b-extra', 'b-refused', 'c333', pr_number=2222)) == 'b-extra'
    denied(q, extra('a-extra'), 'unresolved_lineage_reference')


@pytest.mark.parametrize('with_grant', [False, True])
def test_cycle_denied_without_cap_refusal(q, with_grant):
    q.enqueue(task('root'))
    q.merge_task_context('root', {'prev_task_id': 'root'})
    request = extra('cycle', 'root') if with_grant else task('cycle', prev_task_id='root')
    denied(q, request, 'cyclic_lineage')


def test_missing_reference_in_own_exhausted_chain_denied(q):
    exhausted(q)
    q.merge_task_context('root', {'prev_task_id': 'genuinely-absent'})
    denied(q, extra('missing'), 'unresolved_lineage_reference')


def test_persisted_cross_anchor_parent_is_resolved(q):
    q.enqueue(task('ancestor', issue=2222, pr_number=3333))
    q.enqueue(task('root', prev_task_id='ancestor'))
    finish(q, 'root')
    assert q.enqueue(task('ordinary', prev_task_id='root')) == 'ordinary'


@pytest.mark.parametrize('parent', ['absent', None, 42, ' whitespace '])
def test_ordinary_truncated_legacy_chain_preserves_main(q, parent):
    q.enqueue(task('root', prev_task_id=parent))
    finish(q, 'root')
    assert q.enqueue(task('ordinary', prev_task_id='root')) == 'ordinary'


def test_malformed_link_cannot_hide_exhausted_root_marker(q):
    exhausted(q)
    denied(q, task('bad-link', pr_number=None, prev_task_id=42,
                   lineage_root_task_id='root'), 'invalid_lineage_reference')


def test_two_node_cycle_denied(q):
    q.enqueue(task('root'))
    review(q, 'root')
    q.merge_task_context('root', {'parent_task_id': 'review'})
    denied(q, task('cycle', prev_task_id='review'), 'cyclic_lineage')


def test_extra_round_resolves_parent_without_shared_anchors(q):
    q.enqueue(task('ancestor', issue=None, pr_number=3333))
    # Keep this row genuinely persisted and outside the issue/PR anchor set.
    q.enqueue(task('root', prev_task_id='ancestor'))
    review(q, 'root')
    refuse(q, 'review')
    assert q.enqueue(extra('cross-anchor')) == 'cross-anchor'


@pytest.mark.parametrize('marker', ['lineage_root_id', 'lineage_root_task_id', 'root_task_id'])
def test_pr_self_root_marker_cannot_reset_exhaustion(q, marker):
    exhausted(q)
    denied(q, task('fresh', **{marker: 'fresh'}), 'fix_budget_exhausted')


@pytest.mark.parametrize('marker', [None, 'lineage_root_id', 'lineage_root_task_id', 'root_task_id'])
def test_missing_direct_predecessor_cannot_reset_exhausted_pr(q, marker):
    exhausted(q)
    context = {marker: 'fresh'} if marker else {}
    denied(q, task('fresh', prev_task_id='genuinely-absent', **context),
           'unresolved_lineage_reference')


@pytest.mark.parametrize('missing_ancestor', [False, True])
def test_resolved_chain_remains_independent_of_exhausted_pr(q, missing_ancestor):
    exhausted(q)
    q.enqueue(task('b', pr_number=None, lineage_root_task_id='b'))
    # A genuinely persisted B row establishes its own chain, even when its
    # older ancestor is missing. A missing direct incoming parent cannot.
    if missing_ancestor:
        q.merge_task_context('b', {'prev_task_id': 'missing-b-ancestor'})
    q.submit_result('b', TaskResult(task_id='b', status='completed',
                                    summary='result', pr_number=2222))
    assert q.enqueue(task('b-fix', prev_task_id='b', pr_number=2222,
                          lineage_root_task_id='b-fix')) == 'b-fix'


@pytest.mark.parametrize('marker', ['prev_task_id', 'lineage_root_task_id', 'lineage_root_id', 'root_task_id'])
def test_no_pr_unresolved_identity_cannot_reset_exhausted_issue(q, marker):
    exhausted(q)
    denied(q, task('unresolved', pr_number=None, **{marker: 'absent'}),
           'unresolved_lineage_reference')


def independent_review(q):
    q.enqueue(task('b-root', pr_number=None, lineage_root_task_id='b-root',
                   fix_round_grant=1))
    q.submit_result('b-root', TaskResult(task_id='b-root', status='completed',
                                        summary='result', pr_number=2222))
    q.enqueue(task('b-review', 'review', prev_task_id='b-root', pr_number=2222,
                   fix_round_grant=1))
    q.submit_result('b-review', TaskResult(
        task_id='b-review', status='completed', summary='result', pr_number=2222,
        verdict='request_changes', findings=['HIGH queue.py:1 - finding']))


def test_resolved_other_chain_cannot_authorize_exhausted_destination_pr(q):
    exhausted(q)
    independent_review(q)
    denied(q, task('wrong-pr', prev_task_id='b-review', pr_number=1090),
           'conflicting_lineage_pr')
    assert q.enqueue(task('right-pr', prev_task_id='b-review', pr_number=2222)) == 'right-pr'


@pytest.mark.parametrize('hold', [None, 'HOLD', 'HUMAN_GATE', 'canary_HELD'])
def test_ordinary_independent_fix_preserves_shared_authority(q, hold, caplog):
    exhausted(q)
    independent_review(q)
    if hold:
        with q._connect() as conn:
            if hold == 'canary_HELD':
                conn.execute("UPDATE tokenomics_shadow_receipts SET canary_applied=1, canary_cea_receipt_id='held' "
                             "WHERE task_id='root'")
            else:
                field = 'runtime_state' if hold == 'HOLD' else 'decision'
                columns = [row['name'] for row in conn.execute(
                    'PRAGMA table_info(authorization_receipts)') if row['name'] != 'row_id']
                expressions = ['seq + 1' if col == 'seq' else '?' if col == field else col
                               for col in columns]
                conn.execute(
                    f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
                    f"SELECT {', '.join(expressions)} FROM authorization_receipts "
                    "WHERE receipt_id=(SELECT receipt_id FROM tasks WHERE task_id='root') "
                    "ORDER BY seq DESC LIMIT 1", (hold,))
    fix = auto_enqueue_fix(q, 'b-review', repo=REPO, pr_state_fn=lambda _: 'open')
    if hold:
        assert fix is None
        assert ('owner_gate:canary_HELD' if hold == 'canary_HELD'
                else 'owner_gate:receipt') in caplog.text
    else:
        assert fix is not None


@pytest.mark.parametrize('actual_predecessor', [False, True])
def test_legacy_admission_cycle_validation_is_component_local(q, actual_predecessor):
    q.enqueue(task('other-root'))
    finish(q, 'other-root')
    q.merge_task_context('other-root', {'prev_task_id': 'other-root'})
    context = {'prev_task_id': 'other-root'} if actual_predecessor else {}
    request = task('legacy', pr_number=2222, **context)
    if actual_predecessor:
        denied(q, request, 'cyclic_lineage')
    else:
        assert q.enqueue(request) == 'legacy'


@pytest.mark.parametrize('hold', [None, 'HOLD', 'HUMAN_GATE', 'canary_HELD'])
def test_legacy_cycle_fallback_preserves_exhaustion_and_shared_authority(q, hold):
    exhausted(q)
    q.merge_task_context('root', {'prev_task_id': 'root'})
    if hold:
        with q._connect() as conn:
            if hold == 'canary_HELD':
                conn.execute("UPDATE tokenomics_shadow_receipts SET canary_applied=1, canary_cea_receipt_id='held' "
                             "WHERE task_id='root'")
            else:
                field = 'runtime_state' if hold == 'HOLD' else 'decision'
                columns = [row['name'] for row in conn.execute(
                    'PRAGMA table_info(authorization_receipts)') if row['name'] != 'row_id']
                expressions = ['seq + 1' if col == 'seq' else '?' if col == field else col
                               for col in columns]
                conn.execute(
                    f"INSERT INTO authorization_receipts ({', '.join(columns)}) "
                    f"SELECT {', '.join(expressions)} FROM authorization_receipts "
                    "WHERE receipt_id=(SELECT receipt_id FROM tasks WHERE task_id='root') "
                    "ORDER BY seq DESC LIMIT 1", (hold,))
    reason = ('owner_gate:canary_HELD' if hold == 'canary_HELD' else
              'owner_gate:receipt' if hold else 'fix_budget_exhausted')
    denied(q, task('legacy', pr_number=1090), reason)


@pytest.mark.parametrize('terminal', [
    'successor_refused: fix_rounds_exhausted',
    'successor_refused: fix_grant_exhausted',
])
@pytest.mark.parametrize('proof, stored_reason, admitted', [
    ('legacy', True, True),
    ('none', True, False),
    ('other-task', True, False),
    ('legacy', False, False),
    ('at-cutoff', True, False),
    ('after-cutoff', True, False),
    ('wrong-kind', True, False),
    ('new', True, True),
    ('mismatched-new', True, False),
])
def test_1103_durable_refusal_proof(q, terminal, proof, stored_reason, admitted):
    # Historical notices must predate the first ebdb54e serve, not test time.
    cutoff = 1795850659
    q.enqueue(task('root'))
    review(q, 'root')
    if stored_reason:
        q.merge_task_context('review', {'lineage_terminal_reason': terminal})
    if proof in ('new', 'mismatched-new'):
        q.record_exec_event(
            'review', 'successor_refused', at=cutoff,
            terminal_reason=terminal if proof == 'new' else 'successor_refused: default_branch')
    elif proof != 'none':
        q.record_exec_event(
            'root' if proof == 'other-task' else 'review', 'coordinator_notice',
            at=cutoff if proof == 'at-cutoff' else cutoff + 1 if proof == 'after-cutoff' else cutoff - 1,
            kind='other' if proof == 'wrong-kind' else 'successor_refused')
    # The caller's claim cannot substitute for the stored predecessor reason.
    request = extra('extra', lineage_terminal_reason=terminal)
    if admitted:
        assert q.enqueue(request) == 'extra'
    else:
        denied(q, request, 'durable_refusal_required')

@pytest.mark.parametrize('review_id', ['review-succ3-270', 'review-succ-pr809-athena1-packet-ta-deadline-codex-r0'])
@pytest.mark.parametrize('before,spent', [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize('provenance', [True, False])
def test_legacy_lineage_end_budget_proof(q, review_id, before, spent, provenance):
    cutoff = 1795891200
    exhausted(q)
    q.enqueue(extra('extra1', fix_round_grant=1))
    review(q, 'extra1', review_id, fix_round_grant=1, fix_round=1 if spent else 0)
    # No refusal marker/event: the historical review only emitted lineage_end.
    # Remove the root's zero grant to model a lineage with a one-round budget.
    with q._connect() as conn:
        conn.execute("UPDATE tasks SET created_at=?, context=json_set(context, '$.fix_round_grant', 1)", (cutoff-60,))
    q.record_exec_event(review_id, 'coordinator_notice', at=cutoff-1 if before else cutoff,
                        kind='lineage_end', **({'terminal_reason': 'successor_refused: fix_rounds_exhausted',
                        'fix_round_cap': 1, 'fix_round': 1 if spent else 0} if provenance else {}))
    request = extra('extra2', review_id, 'c222')
    if before and spent and provenance:
        assert q.enqueue(request) == 'extra2'
        review(q, 'extra2', 'review3')
        refuse(q, 'review3')
        denied(q, extra('extra3', 'review3', 'c333'), 'extra_rounds_exhausted')
    else:
        denied(q, request, 'legacy_cap_provenance_required:explicit_owner_authorized_disposition'
               if before else 'durable_refusal_required')


def test_legacy_leaf_admission_does_not_reset_budget(q):
    q.enqueue(task('root', fix_round_grant=1))
    review(q, 'root', fix_round_grant=1, fix_round=1)
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET created_at=?', (1795891100,))
    q.record_exec_event('review', 'coordinator_notice', at=1795891199, kind='lineage_end',
                        terminal_reason='successor_refused: fix_rounds_exhausted',
                        fix_round_cap=1, fix_round=1)
    assert q.enqueue(extra('extra1')) == 'extra1'
    denied(q, task('ordinary', prev_task_id='extra1'), 'fix_budget_exhausted')


@pytest.mark.parametrize("cause", ["cascade_enqueue_failed", "successor_refused: default_branch",
                                  "successor_refused: fix_rounds_exhausted"])
def test_legacy_notice_does_not_infer_current_cap(q, monkeypatch, cause):
    monkeypatch.setenv("AGENT_CREW_REVIEW_FIX_MAX_ROUNDS", "1")
    q.enqueue(task('root', fix_round_grant=3))
    review(q, 'root', fix_round_grant=3, fix_round=1)
    with q._connect() as conn:
        conn.execute('UPDATE tasks SET created_at=?', (1795891100,))
    q.record_exec_event('review', 'coordinator_notice', at=1795891199,
                        kind='lineage_end', terminal_reason=cause, fix_round_cap=3, fix_round=1)
    denied(q, extra('extra1'),
           'legacy_cap_provenance_required:explicit_owner_authorized_disposition')


def design(name, parent, comment=7671297929, authorizer='alfred', finding='c333'):
    return task(name, capability_id='lineage_design_round',
                **({'prev_task_id': parent} if parent else {}), technical_extra_round={
        **GRANT, 'finding': finding, 'authorizer': authorizer,
        'design_reconciliation': comment,
    })


def test_design_requires_two_plain_admissions(q):
    denied(q, design('fresh', None), 'durable_refusal_required')
    exhausted(q)
    denied(q, design('early', 'review'), 'extra_rounds_exhausted')
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    denied(q, design('early2', 'review2'), 'extra_rounds_exhausted')


def two_plain(q):
    exhausted(q)
    q.enqueue(task('sibling', 'review', prev_task_id='root'))
    finish(q, 'sibling', 'request_changes')
    refuse(q, 'sibling')
    q.enqueue(extra('extra1'))
    review(q, 'extra1', 'review2')
    refuse(q, 'review2')
    q.enqueue(extra('extra2', 'review2', 'c222'))
    review(q, 'extra2', 'review3')
    refuse(q, 'review3')


def decision_id(*parts):
    return 'D-17983-DR-' + hashlib.sha256('|'.join(parts).encode()).hexdigest()[:16]


BINDING = (REPO, '1081', 'root', 'review3', '333', 'third', '7671297929')


def signed_queue(q, tmp_path, *, binding=BINDING, fault=None, competing=False):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from agent_crew.cea.engine import EngineConfig
    from agent_crew.cea.input_providers.snapshot import CanonicalPolicySnapshotReader, ed25519_verifier
    from agent_crew.cea.receipt import MatchedCapability
    from tests.unit.test_sev0_cea_engine import FakeRegistry, FakeRuntime, FakeBudget, FakeGate

    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    cap = 'lineage_design_round'
    record = dict(decision_id=decision_id(*binding), body_hash='c' * 64,
                  authority_kind='technical_self_approval', expires_at=time.time() + 3600,
                  scope=dict(projects=['agent_crew'], capabilities=[cap],
                             project='agent_crew', capability_id=cap))
    # Unrelated ordinary authority keeps J2 satisfied even without a design decision.
    ordinary = dict(decision_id='T0-1234', body_hash='b' * 64)
    doc = dict(generation=7, produced_at=time.time(), tier='T0', decisions=[ordinary, record])
    if competing:
        doc['decisions'].append(dict(record, decision_id=decision_id(*BINDING[:-2], 'other', '1234')))
    if fault == 'missing':
        doc['decisions'].pop()
    elif fault == 'bad_expiry':
        record['expires_at'] = 'unknown'
    elif fault == 'ambiguous':
        doc['decisions'].append(record)
    elif fault == 'expired':
        record['expires_at'] = 1
    elif fault == 'superseded':
        ordinary['supersedes'] = [record['decision_id']]
    elif fault == 'kind':
        record['authority_kind'] = 'owner'
    elif fault == 'project':
        record['scope']['projects'] = ['other']
    elif fault == 'capability':
        record['scope']['capabilities'] = ['other']
    elif fault == 'owner':
        ordinary['scope'] = dict(projects=['agent_crew'], capabilities=['reuse:' + cap])
        doc['decisions'].pop()
    body = json.dumps(doc, sort_keys=True, separators=(',', ':')).encode()
    if fault != 'unsigned':
        doc['signature'] = dict(ed25519=dict(key_id=hashlib.sha256(public).hexdigest()[:16],
                                             value=base64.b64encode(key.sign(body)).decode()))
    path = tmp_path / 'snapshot.json'
    path.write_text(json.dumps(doc) if fault != 'unreadable' else '{')
    receipt_key = tmp_path / 'receipt.key'
    receipt_key.write_bytes(b'lineage-test-signing-key')
    providers = dict(snapshots=CanonicalPolicySnapshotReader(str(path), verifier=ed25519_verifier(public)),
                     capabilities=FakeRegistry(matches=(MatchedCapability(id=cap, owner='owner', repo=REPO),)
                                               if fault == 'owner' else ()),
                     runtime=FakeRuntime(), budgets=FakeBudget(), gates=FakeGate())
    return TaskQueue(q.db_path, cea_config=EngineConfig(mode='test', key_path=str(receipt_key)),
                     cea_providers=providers)


def test_design_caller_only(q):
    two_plain(q)
    denied(q, design('third', 'review3'), 'design_authority:unverified')


@pytest.mark.parametrize('index', range(7))
def test_design_wrong_binding(q, tmp_path, index):
    two_plain(q)
    parts = list(BINDING)
    parts[index] += '9'
    denied(signed_queue(q, tmp_path, binding=parts), design('third', 'review3'), 'design_authority')


@pytest.mark.parametrize('fault', ['missing', 'expired', 'superseded', 'kind', 'project',
                                   'capability', 'owner', 'bad_expiry', 'ambiguous'])
def test_design_invalid_decision(q, tmp_path, fault):
    two_plain(q)
    queue = signed_queue(q, tmp_path, fault=fault)
    reason = {'bad_expiry': 'missing_or_ambiguous', 'ambiguous': 'missing_or_ambiguous',
              'expired': 'expired', 'missing': 'missing_or_ambiguous',
              'superseded': 'superseded', 'owner': 'missing_or_ambiguous',
              'project': 'missing_or_ambiguous'}.get(fault, 'invalid_decision')
    denied(queue, design('third', 'review3'), 'design_authority:' + reason)


@pytest.mark.parametrize('fault', ['unsigned', 'unreadable'])
def test_design_invalid_snapshot(q, tmp_path, fault):
    from agent_crew.queue import AdmissionRefused
    two_plain(q)
    queue = signed_queue(q, tmp_path, fault=fault)
    with pytest.raises(AdmissionRefused):
        queue.enqueue(design('third', 'review3'))
    assert q.get_task('third') is None


def test_design_rechecks_snapshot_after_precheck(q, tmp_path, monkeypatch):
    two_plain(q)
    queue = signed_queue(q, tmp_path)
    precheck = queue._admission_precheck

    def replace_policy(*args, **kwargs):
        result = precheck(*args, **kwargs)
        (tmp_path / 'snapshot.json').unlink()
        return result

    monkeypatch.setattr(queue, '_admission_precheck', replace_policy)
    denied(queue, design('third', 'review3'), 'design_authority:unverified')
    assert sum(e['event'] == 'lineage_extra_round_admitted'
               for e in q.get_exec_state('root')['events']) == 2


def test_design_decision_replay_with_different_comment(q, tmp_path):
    two_plain(q)
    q.record_exec_event('sibling', 'lineage_extra_round_admitted',
                        design_decision_id=decision_id(*BINDING), design_reconciliation=123,
                        admitted_task_id='prior')
    error = denied(signed_queue(q, tmp_path), design('third', 'review3'), 'design_authority:decision_reused')
    assert error.admitted_task_id == 'prior'


def test_one_alfred_design_round_after_two_plain_admissions(q, tmp_path):
    two_plain(q)
    denied(q, design('parallel', 'sibling'), 'review_not_from_previous_round')
    denied(q, design('wrong', 'review3', authorizer='coordinator'), 'invalid_technical_extra_round:authorizer')
    for i, invalid in enumerate([None, True, 0, -1, 1.0, '123']):
        denied(q, design(f'invalid{i}', 'review3', invalid), 'invalid_technical_extra_round:design_reconciliation')
    wrong = design('third', 'review3')
    wrong.context.pop('capability_id')
    denied(q, wrong, 'design_authority:invalid_capability')
    assert signed_queue(q, tmp_path).enqueue(design('third', 'review3'), ingress='http.tasks') == 'third'
    events = [e for e in q.get_exec_state('root')['events'] if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 3
    assert events[-1]['design_reconciliation'] == 7671297929
    assert events[-1]['design_decision_id'] == decision_id(*BINDING)
    review(q, 'third', 'review4')
    refuse(q, 'review4')
    denied(q, design('reuse', 'review4', finding='c444'), 'design_reconciliation_reused')
    denied(q, design('fourth', 'review4', 7671297930, finding='c444'), 'extra_rounds_exhausted')
    denied(q, extra('plain4', 'review4', 'c444'), 'extra_rounds_exhausted')


def test_design_cli(q, tmp_path, capsys):
    from agent_crew.design_decision_id import main
    two_plain(q)
    request = design('third', 'review3', finding='issuecomment-333')
    path = tmp_path / 'task.json'
    path.write_text(json.dumps(asdict(request)))
    main([str(q.db_path), str(path)])
    assert capsys.readouterr().out.strip() == decision_id(*BINDING)
    assert len([e for e in q.get_exec_state('root')['events']
                if e['event'] == 'lineage_extra_round_admitted']) == 2


@pytest.mark.parametrize('socket', ['endpoint', 'broker_socket'])
def test_design_remote(q, tmp_path, socket):
    from agent_crew.cea.engine import EngineConfig
    two_plain(q)
    queue = TaskQueue(q.db_path, cea_config=EngineConfig(**{socket: str(tmp_path / 'missing.sock')}))
    with q._connect() as conn:
        count = conn.execute('SELECT COUNT(*) FROM authorization_receipts').fetchone()[0]
        denied(queue, design('third', 'review3'), 'design_authority:unverified')
        assert conn.execute('SELECT COUNT(*) FROM authorization_receipts').fetchone()[0] == count


@pytest.fixture
def producer_env(q, tmp_path, monkeypatch, capsys):
    """Use Alfred's actual dry-run and producer with the unchanged registry. Only GitHub I/O is replayed."""
    from agent_crew.design_decision_id import main
    root = ALFRED_ROOT
    if not (root / 'tools/policy_producer.py').is_file():
        pytest.skip('requires Alfred checkout')
    monkeypatch.syspath_prepend(str(root / 'tools'))
    import policy_producer as pp
    oc = pp.owner_channel
    boundary = os.environ.get('ALFRED_AUTHORITY_BOUNDARY', root / 'governance/authority_boundary.json')
    registry = pp.authority_boundary(boundary)
    cap = 'lineage_design_round'
    if not os.getenv('ALFRED_AUTHORITY_BOUNDARY') and pp.classify_capability(cap, registry) != 'EVIDENCE_GATE':
        pytest.skip('requires Alfred #695 authority boundary')
    assert pp.classify_capability(cap, registry) == 'EVIDENCE_GATE'
    monkeypatch.setattr(oc, 'AUTHORITY_BOUNDARY', boundary)
    monkeypatch.setattr(pp, 'authority_boundary', lambda: registry)
    merge = '1c32f06b9c27cb48eed31d4865f89d327060cf22'

    def pulls(endpoint):
        assert endpoint == f'repos/{REPO}/commits/{merge}/pulls'
        return [dict(number=1223, merged_at='2026-12-13T09:57:45Z', merge_commit_sha=merge)]

    monkeypatch.setattr(oc, '_gh_json', pulls)
    expiry = datetime.now(timezone.utc) + timedelta(hours=1)
    two_plain(q)
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(asdict(design('third', 'review3'))))
    capsys.readouterr()
    main([str(q.db_path), str(path)])
    derived_id = capsys.readouterr().out.strip()
    assert derived_id == decision_id(*BINDING)
    oc.main(['record-technical', '--dry-run', '--decision-id', derived_id,
             '--tier', 'T0', '--projects', 'agent_crew', '--capabilities', cap,
             '--build-commits', merge, '--expires-at', expiry.strftime('%Y-%m-%dT%H:%M:%SZ'),
             '--evidence-merge', merge, '--evidence-test', 'PR #1223'])
    body = capsys.readouterr().out
    private, public, secret, snapshot = [str(tmp_path / f) for f in ('seed', 'pub', 'secret', 'policy')]
    pp.keygen(private, public)
    Path(secret).write_bytes(os.urandom(32).hex().encode())
    e4 = root / 'governance/capability_registry.json'
    result = pp.produce(registry=lambda: pp.registry_ref(str(e4)),
                        sources=['truhojunbot-tech/alfred#51'],
                        fetch=lambda _: [dict(id=1, body=body, author='truhojunbot-tech')],
                        snapshot_path=snapshot, history_path=str(tmp_path / 'history'),
                        ledger_path=str(tmp_path / 'ledger'), owner_inventory={'bots': []},
                        key_path=secret, ed25519_key_path=private, ed25519_public_path=public)
    assert result['ok'], result
    doc = result['snapshot']
    assert not doc['triage'], doc['triage']
    assert doc['capability_registry']['status'] == 'OK'
    record, = doc['decisions']
    assert record['authority_status'] == 'TECHNICAL_SELF_APPROVAL'
    assert record['scope'] == dict(projects=['agent_crew'], project='agent_crew',
                                   capabilities=[cap], capability_id=cap)
    return {'AGENT_CREW_CEA_SNAPSHOT_PATH': snapshot, 'AGENT_CREW_CEA_SNAPSHOT_KEY_FILE': secret,
            'AGENT_CREW_CEA_SNAPSHOT_PUBKEY_FILE': public, 'AGENT_CREW_CEA_MODE': 'off'}


@pytest.mark.parametrize('mode', ['installed', 'both', 'hmac', 'unkeyed', 'invalid', 'tampered',
                                  'rollback', 'stale', 'unsigned', 'unreadable', 'enforce'])
def test_design_producer_enqueue(q, producer_env, mode):
    from agent_crew.cea.wiring import build_wiring
    from agent_crew.cea.engine import EngineConfig
    path = Path(producer_env['AGENT_CREW_CEA_SNAPSHOT_PATH'])
    policy = json.loads(path.read_text())
    if mode in ('installed', 'unkeyed'):
        producer_env.pop('AGENT_CREW_CEA_SNAPSHOT_KEY_FILE')
    if mode in ('hmac', 'unkeyed'):
        producer_env.pop('AGENT_CREW_CEA_SNAPSHOT_PUBKEY_FILE')
    if mode == 'invalid':
        Path(producer_env['AGENT_CREW_CEA_SNAPSHOT_PUBKEY_FILE']).write_bytes(b'bad')
    if mode == 'tampered':
        path.write_text(json.dumps(dict(policy, generation=policy['generation'] + 1)))
    if mode == 'enforce':
        producer_env['AGENT_CREW_CEA_MODE'] = mode
        producer_env['AGENT_CREW_CEA_SNAPSHOT_HWM_FILE'] = str(path) + '.hwm'
    wiring = build_wiring(producer_env, db_path=q.db_path, project='agent_crew')
    queue = TaskQueue(q.db_path, cea_config=EngineConfig.from_env(producer_env),
                      cea_providers=wiring.providers)
    request = design('third', 'review3')
    if mode == 'enforce':
        # The independent queue-wide ENFORCE gate still applies.
        from agent_crew.queue import AdmissionRefused
        with pytest.raises(AdmissionRefused):
            queue.enqueue(request, ingress='http.tasks')
        assert q.get_task('third') is None
        return
    if mode == 'unsigned':
        policy.pop('signature')
        path.write_text(json.dumps(policy))
    if mode == 'unreadable':
        path.unlink()
    if mode == 'stale':
        wiring.providers['snapshots'].max_age_seconds = 0
    if mode == 'rollback':
        from agent_crew.cea.input_providers.snapshot import check_high_water_mark
        assert not check_high_water_mark(str(path) + '.hwm', policy['generation'] + 1,
                                         'sha256:' + 'a' * 64, bootstrap=True)
    if mode not in ('installed', 'both'):
        denied(queue, request, 'design_authority:unverified')
        return
    assert wiring.providers['snapshots'].verifier.algorithm == 'ed25519'
    assert queue.enqueue(request, ingress='http.tasks') == 'third'
    stored = queue.get_task('third').context
    assert stored['capability_id'] == 'lineage_design_round'
    assert stored['cea_enqueue']['reason'].startswith('CEA_MODE_OFF')
    events = [e for e in q.get_exec_state('root')['events'] if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 3
    assert events[-1]['design_decision_id'] == decision_id(*BINDING)
    assert events[-1]['design_policy_generation'] == policy['generation']
    policy.pop('signature')
    body = json.dumps(policy, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    assert events[-1]['design_policy_hash'] == 'sha256:' + hashlib.sha256(body).hexdigest()


@pytest.mark.parametrize('distinct', [False, True])
def test_design_race(q, tmp_path, distinct):
    from threading import Barrier
    from agent_crew.lineage_human_gate import LineageHumanGateError
    from agent_crew.queue import AdmissionRefused, TaskAlreadyExistsError
    two_plain(q)
    queue = signed_queue(q, tmp_path, competing=distinct)
    start = Barrier(2)

    def attempt(request):
        start.wait(timeout=10)
        try:
            return queue.enqueue(request, ingress='http.tasks')
        except (LineageHumanGateError, TaskAlreadyExistsError, AdmissionRefused):
            return None

    requests = [design('third', 'review3'),
                design('other', 'review3', 1234) if distinct else design('third', 'review3')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [result for result in pool.map(attempt, requests) if result]
    assert len(winners) == 1
    events = [e for e in q.get_exec_state('root')['events'] if e['event'] == 'lineage_extra_round_admitted']
    assert len(events) == 3
    assert events[-1]['admitted_task_id'] == winners[0]
    assert [name for name in ('third', 'other') if q.get_task(name)] == winners


def test_design_rollback(q, tmp_path):
    import sqlite3
    two_plain(q)
    queue = signed_queue(q, tmp_path)
    with q._connect() as conn:
        conn.execute("""CREATE TRIGGER abort_third BEFORE INSERT ON tasks WHEN NEW.task_id='third'
                        BEGIN SELECT RAISE(ABORT, 'rollback design'); END""")
    with pytest.raises(sqlite3.IntegrityError, match='rollback design'):
        queue.enqueue(design('third', 'review3'))
    assert q.get_task('third') is None
    assert sum(e['event'] == 'lineage_extra_round_admitted' for e in q.get_exec_state('root')['events']) == 2


def test_design_stop(q, tmp_path):
    from agent_crew.queue import PausedError
    two_plain(q)
    queue = signed_queue(q, tmp_path)
    q.set_stop_epoch(True)
    with pytest.raises(PausedError):
        queue.enqueue(design('third', 'review3'))
    assert q.get_task('third') is None


def test_design_unrelated_reconciliation(q, tmp_path):
    two_plain(q)
    denied(signed_queue(q, tmp_path), design('third', 'review3', 123), 'design_authority:missing_or_ambiguous')
    assert sum(e['event'] == 'lineage_extra_round_admitted' for e in q.get_exec_state('root')['events']) == 2


QUOTA = {'kind': 'provider_limit', 'reason': 'quota_exhausted'}


def test_missing_quota_history_blocks_replacement(q):
    exhausted(q)
    q.enqueue(extra('gemini', agent_override='gemini'))
    assert q.dequeue(agent='gemini').task_id == 'gemini'
    q.submit_result('gemini', TaskResult(task_id='gemini', status='failed',
                    summary='provider_limit', error_info=QUOTA),
                    expected_status='in_progress', dispatcher_failed=True)
    assert q.get_exec_state('gemini')['result_posted_at'] is None
    denied(q, extra('retry', replaces_task_id='gemini'), 'review_already_used')


def test_predispatch_replacement_requires_own_void_child_and_preserves_budget(q):
    exhausted(q)
    q.enqueue(extra('gemini', agent_override='gemini'))
    assert q.force_fail_pending('gemini', 'failed', {'reason': 'no_artifact'})
    denied(q, extra('missing'), 'replaces_task_id_required')
    denied(q, extra('wrong', replaces_task_id='unknown'), 'invalid_replaces_task_id')
    assert q.enqueue(extra('retry', agent_override='codex', replaces_task_id='gemini')) == 'retry'
    denied(q, extra('duplicate', replaces_task_id='gemini'), 'review_already_used')
    review(q, 'retry', 'review2')
    refuse(q, 'review2')
    denied(q, extra('foreign', 'review2', 'c222', replaces_task_id='gemini'),
           'invalid_replaces_task_id')
    assert q.enqueue(extra('second', 'review2', 'c222')) == 'second'


@pytest.mark.parametrize('evidence', [
    'in_progress', 'completed', 'summary', 'commit_event', 'result_commit',
    'result', 'late_result', 'timestamp', 'dispatched', 'other_failure', 'worker_post',
    'dispatcher_commit', 'commit_field',
])
def test_nonvoid_child_keeps_review(q, evidence):
    exhausted(q)
    q.enqueue(extra('first'))
    if evidence == 'in_progress':
        assert q.dequeue(role='implementer').task_id == 'first'
    elif evidence in ('worker_post', 'dispatcher_commit'):
        assert q.dequeue(role='implementer').task_id == 'first'
        dispatcher = evidence == 'dispatcher_commit'
        q.submit_result('first', TaskResult(task_id='first', status='failed',
                        summary='provider_limit', error_info=QUOTA,
                        commit='a' * 40 if dispatcher else ''), dispatcher_failed=dispatcher)
        assert q.get_exec_state('first')['result_posted_at'] is not None
    elif evidence == 'completed':
        finish(q, 'first')
    else:
        error = {'kind': 'timeout'} if evidence == 'other_failure' else {'reason': 'no_artifact'}
        summary = 'pushed abc1234' if evidence == 'summary' else 'failed'
        assert q.force_fail_pending('first', summary, error)
        if evidence == 'commit_event':
            q.record_exec_event('first', 'commit', sha='a' * 40)
        elif evidence == 'commit_field':
            q.record_exec_event('first', 'worker_progress', commit='a' * 40)
        elif evidence == 'result_commit':
            q.patch_context('first', {'result_commit': 'a' * 40})
        elif evidence in ('result', 'late_result', 'dispatched'):
            q.record_exec_event('first', evidence)
        elif evidence == 'timestamp':
            with q._connect() as conn:
                conn.execute("UPDATE tasks SET result_posted_at=1 WHERE task_id='first'")
    denied(q, extra('retry', replaces_task_id='first', error_info=QUOTA),
           'review_already_used')


def test_void_child_without_admission_still_requires_citation(q):
    exhausted(q)
    q.enqueue(extra('first'))
    assert q.force_fail_pending('first', 'failed', {'reason': 'no_artifact'})
    with q._connect() as conn:
        conn.execute("DELETE FROM task_exec_events WHERE event='lineage_extra_round_admitted'")
    denied(q, extra('missing'), 'replaces_task_id_required')
    assert q.enqueue(extra('retry', replaces_task_id='first')) == 'retry'


def test_void_design_round_preserves_plain_cap_and_reconciliation_ledger(q, tmp_path):
    two_plain(q)
    signed_queue(q, tmp_path).enqueue(design('third', 'review3'), ingress='http.tasks')
    assert q.force_fail_pending('third', 'failed', {'reason': 'no_artifact'})
    denied(q, extra('fourth', 'review3', 'c333', replaces_task_id='third'),
           'extra_rounds_exhausted')
    replay = design('replay', 'review3')
    replay.context['replaces_task_id'] = 'third'
    denied(q, replay, 'design_reconciliation_reused')


@pytest.mark.parametrize('work', [
    'commit', 'push', 'reset', 'dirty', 'unknown', 'clean', 'late', 'missing', 'stale', 'cleanup_error',
    'remote_only', 'no_reflog',
])
def test_quota_dispatch_requires_verified_clean_attempt(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port, work):
    import asyncio
    from agent_crew import server
    from agent_crew.lineage_human_gate import _void_successor
    from tests.unit.test_issue_482_preserve_dirty_worktree import _repo, _git

    wt = _repo(tmp_path / 'gemini')
    branch = 'agent/1081cr-test'
    _git(wt, 'push', 'origin', f'HEAD:refs/heads/{branch}')
    state = tmp_path / 'state.json'
    state.write_text(json.dumps({
        'role_agents': {'implementer': 'gemini', 'reviewer': 'codex', 'tester': 'script'},
        'worktrees': {'gemini': str(wt)}}))
    monkeypatch.setenv('AGENT_CREW_DISPATCHER', '0')
    monkeypatch.setenv('AGENT_CREW_MAIN_BRANCH', 'main')
    monkeypatch.setattr(server, '_WORKTREE_SYNC_DISABLED', False)
    spawn = asyncio.create_subprocess_exec
    ran = []

    async def worker(*args, **kwargs):
        ran.append(True)
        # Exercise the provider parser and real Git in the child process.
        script = ['set -e']
        if work in ('commit', 'push', 'reset', 'dirty'):
            script.append('echo x=2 > app.py')
            if work != 'dirty':
                script.append('git commit -qam output')
            if work == 'push':
                script.append(f'git push origin HEAD:refs/heads/{branch}')
            if work in ('reset', 'push'):
                script.append('git reset --hard HEAD^')
        if work == 'remote_only':
            script.append('sha=$(git commit-tree HEAD^{tree} -p HEAD -m output)')
            script.append(f'git push origin "$sha:refs/heads/{branch}"')
        if work == 'unknown':
            script.append('git remote remove origin')
        if work == 'no_reflog':
            script.append('rm .git/logs/HEAD')
        script.extend(["""echo '{"status":"ERROR","error":"Individual quota reached"}'""",
                       'exit 1'])
        return await spawn('/bin/sh', '-c', '\n'.join(script), **kwargs)

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    stash = server._stash_dirty_worktree
    during_cleanup = []

    def inspect_cleanup(path, task_id):
        with q._connect() as conn:
            during_cleanup.append(_void_successor(conn, task_id))
        if work == 'late':
            from agent_crew.queue import LateResultRejected
            with pytest.raises(LateResultRejected):
                q.submit_result(task_id, TaskResult(task_id=task_id, status='completed',
                                                   summary='late', commit='a' * 40))
        if work == 'cleanup_error':
            return None
        return stash(path, task_id)

    monkeypatch.setattr(server, '_stash_dirty_worktree', inspect_cleanup)
    exhausted(q)
    q.enqueue(extra('first'))
    task = q.dequeue(role='implementer')
    app = create_app(db_path=tmp_db, pane_map={}, port=unused_tcp_port, state_path=str(state),
                     project='agent_crew', watchdog_disabled=True, anomaly_disabled=True)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, 'implementer'))
    assert ran and q.get_task('first').error_info['kind'] == 'provider_limit'
    assert q.get_exec_state('first')['dispatch_agent'] == 'gemini'
    if work in ('stale', 'missing'):
        with q._connect() as conn:
            assert _void_successor(conn, 'first')
            if work == 'missing':
                conn.execute("DELETE FROM task_exec_events WHERE event='dispatched' AND task_id='first'")
            else:
                conn.execute("UPDATE tasks SET dispatched_at=dispatched_at+1 WHERE task_id='first'")
    retry = extra('retry', replaces_task_id='first', agent_override='codex')
    if work == 'clean':
        denied(q, extra('missing'), 'replaces_task_id_required')
        assert q.enqueue(retry) == 'retry'
    else:
        denied(q, retry, 'review_already_used')
    assert during_cleanup == [False]


def _setup_real_quota_dispatcher(tmp_db, tmp_path, monkeypatch, unused_tcp_port, q):
    from agent_crew import server
    from tests.unit.test_issue_482_preserve_dirty_worktree import _repo, _git

    wt = _repo(tmp_path / 'gemini')
    branch = 'agent/1081cr-test'
    _git(wt, 'push', 'origin', f'HEAD:refs/heads/{branch}')
    base = _git(wt, 'rev-parse', 'HEAD').strip()
    state = tmp_path / 'state.json'
    state.write_text(json.dumps({
        'role_agents': {'implementer': 'gemini', 'reviewer': 'codex', 'tester': 'script'},
        'worktrees': {'gemini': str(wt)}}))
    monkeypatch.setenv('AGENT_CREW_DISPATCHER', '0')
    monkeypatch.setenv('AGENT_CREW_MAIN_BRANCH', 'main')
    monkeypatch.setattr(server, '_WORKTREE_SYNC_DISABLED', False)
    exhausted(q)
    q.enqueue(extra('first'))
    task = q.dequeue(role='implementer')
    app = create_app(db_path=tmp_db, pane_map={}, port=unused_tcp_port, state_path=str(state),
                     project='agent_crew', watchdog_disabled=True, anomaly_disabled=True)
    return server, wt, branch, base, task, app, _git


@pytest.mark.parametrize('spawn_mode', ['same_pgrp', 'changed_pgrp', 'setsid_marker'])
def test_quota_dispatch_fences_background_descendant_before_proof(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port, spawn_mode):
    import asyncio
    import shlex
    import signal
    import sys
    from agent_crew.lineage_human_gate import _void_successor

    if sys.platform != 'linux':
        pytest.skip('Linux /proc session fencing')

    server, wt, branch, base, task, app, _git = _setup_real_quota_dispatcher(
        tmp_db, tmp_path, monkeypatch, unused_tcp_port, q)
    sentinel = tmp_path / 'release.sentinel'
    pid_file = tmp_path / 'helper.pid'
    spawn = asyncio.create_subprocess_exec

    helper_script = (
        f"echo $$ > {shlex.quote(str(pid_file))}; "
        f"while [ ! -f {shlex.quote(str(sentinel))} ]; do sleep 0.02; done; "
        f"echo x=99 > app.py && git commit -qam delayed && "
        f"git push origin HEAD:refs/heads/{branch}"
    )

    async def worker(*args, **kwargs):
        if spawn_mode == 'same_pgrp':
            bg = f"sh -c {shlex.quote(helper_script)} </dev/null >/dev/null 2>&1 &"
        elif spawn_mode == 'changed_pgrp':
            bg = f"timeout 60 sh -c {shlex.quote(helper_script)} </dev/null >/dev/null 2>&1 &"
        else:
            bg = f"setsid sh -c {shlex.quote(helper_script)} </dev/null >/dev/null 2>&1 &"
        script = '\n'.join([
            bg,
            f"for _ in $(seq 1 150); do [ -s {shlex.quote(str(pid_file))} ] && break; sleep 0.02; done",
            """echo '{"status":"ERROR","error":"Individual quota reached"}'""",
            'exit 1',
        ])
        return await spawn('/bin/sh', '-c', script, **kwargs)

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    real_quiesce = server.quiesce_session
    observations = {}

    def spy_quiesce(sid, **kwargs):
        helper_pid = int(pid_file.read_text().strip())
        observations['helper_pid'] = helper_pid
        # Before fencing completes, helper is still alive and slot MUST stay held.
        os.kill(helper_pid, 0)
        observations['active_before_quiesce'] = 'first' in app.state.active_dispatch_processes
        with q._connect() as conn:
            observations['void_while_alive'] = _void_successor(conn, 'first')
        denied(q, extra('early', replaces_task_id='first', agent_override='codex'),
               'review_already_used')
        result = real_quiesce(sid, **kwargs)
        observations['quiesce_result'] = result
        return result

    monkeypatch.setattr(server, 'quiesce_session', spy_quiesce)
    try:
        with TestClient(app):
            asyncio.run(app.state.dispatch_task(task, 'implementer'))
        helper_pid = observations['helper_pid']
        assert observations['active_before_quiesce'] is True
        assert observations['void_while_alive'] is False
        assert observations['quiesce_result']['quiescent'] is True
        assert observations['quiesce_result']['surviving_pids'] == []
        assert helper_pid in observations['quiesce_result']['killed_pids']

        events = q.get_exec_state('first')['events']
        verified = [e for e in events if e['event'] == 'lineage_cleanup_verified']
        assert len(verified) == 1
        assert verified[0]['quiescence_verified'] is True
        assert verified[0]['leader_reaped'] is True
        assert verified[0]['quiescence_surviving_pids'] == []
        assert helper_pid in verified[0]['quiescence_killed_pids']

        # Replacement is now safely admitted.
        assert q.enqueue(extra('retry', replaces_task_id='first', agent_override='codex')) == 'retry'

        # Releasing the sentinel AFTER proof and admission must produce NO commit/push.
        sentinel.write_text('go')
        time.sleep(0.2)
        stat_path = Path(f'/proc/{helper_pid}/stat')
        if stat_path.exists():
            assert stat_path.read_text().rsplit(')', 1)[1].split()[0] in ('Z', 'X')
        assert _git(wt, 'rev-parse', 'HEAD').strip() == base
        assert _git(wt, 'status', '--porcelain', '--', '.', *server._WIP_STASH_EXCLUDES).strip() == ''
        assert (wt / 'app.py').read_text() == 'x = 1\n'
        assert _git(wt, 'ls-remote', '--refs', 'origin', f'refs/heads/{branch}').strip() == (
            f'{base}\trefs/heads/{branch}'
        )
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


@pytest.mark.parametrize('failure_mode', [
    'session_not_quiescent', 'session_signal_denied', 'session_inspection_unavailable',
])
def test_quota_dispatch_unverified_quiescence_records_typed_refusal(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port, failure_mode):
    import asyncio
    from agent_crew.lineage_human_gate import _void_successor

    server, wt, branch, base, task, app, _ = _setup_real_quota_dispatcher(
        tmp_db, tmp_path, monkeypatch, unused_tcp_port, q)
    spawn = asyncio.create_subprocess_exec

    async def worker(*args, **kwargs):
        return await spawn(
            '/bin/sh', '-c',
            """echo '{"status":"ERROR","error":"Individual quota reached"}'; exit 1""",
            **kwargs,
        )

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    monkeypatch.setattr(server, 'quiesce_session', lambda sid, **kwargs: {
        'quiescent': False,
        'reason': failure_mode,
        'sid': sid,
        'killed_pids': [],
        'surviving_pids': [] if failure_mode == 'session_inspection_unavailable' else [sid + 1],
    })
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, 'implementer'))
    events = q.get_exec_state('first')['events']
    assert not [e for e in events if e['event'] == 'lineage_cleanup_verified']
    refused = [e for e in events if e['event'] == 'lineage_cleanup_refused']
    assert len(refused) == 1
    assert refused[0]['state'] == 'UNKNOWN'
    assert refused[0]['reason'] == f'quiescence_unverified:{failure_mode}'
    assert any(e['event'] == 'worker_orphaned' for e in events)
    with q._connect() as conn:
        assert _void_successor(conn, 'first') is False
    denied(
        q,
        extra('retry', replaces_task_id='first', agent_override='codex'),
        f'review_already_used:unknown:cleanup_refused:quiescence_unverified:{failure_mode}',
    )


@pytest.mark.parametrize('mode', ['worktree_force_push_back', 'external_clone_force_push_back'])
def test_quota_dispatch_rejects_push_and_force_push_back(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port, mode):
    import asyncio
    import shlex
    from agent_crew.lineage_human_gate import _void_successor

    server, wt, branch, base, task, app, _git = _setup_real_quota_dispatcher(
        tmp_db, tmp_path, monkeypatch, unused_tcp_port, q)
    origin = tmp_path / 'gemini-origin.git'
    spawn = asyncio.create_subprocess_exec

    async def worker(*args, **kwargs):
        if mode == 'worktree_force_push_back':
            script = '\n'.join([
                'set -e',
                'sha=$(git commit-tree HEAD^{tree} -p HEAD -m transient)',
                f'git push -q origin "$sha:refs/heads/{branch}"',
                f'git push -q --force origin "HEAD:refs/heads/{branch}"',
                """echo '{"status":"ERROR","error":"Individual quota reached"}'""",
                'exit 1',
            ])
        else:
            ext = tmp_path / 'external-clone'
            script = '\n'.join([
                'set -e',
                f'git clone -q {shlex.quote(str(origin))} {shlex.quote(str(ext))}',
                f'git -C {shlex.quote(str(ext))} config user.email t@example.com',
                f'git -C {shlex.quote(str(ext))} config user.name t',
                f'git -C {shlex.quote(str(ext))} checkout -q {shlex.quote(branch)}',
                f'sha=$(git -C {shlex.quote(str(ext))} commit-tree HEAD^{{tree}} -p HEAD -m ext)',
                f'git -C {shlex.quote(str(ext))} push -q origin "$sha:refs/heads/{branch}"',
                f'git -C {shlex.quote(str(ext))} push -q --force origin "{base}:refs/heads/{branch}"',
                """echo '{"status":"ERROR","error":"Individual quota reached"}'""",
                'exit 1',
            ])
        return await spawn('/bin/sh', '-c', script, **kwargs)

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, 'implementer'))
    # Remote head is back at base, yet commit-window evidence MUST catch the push+reset.
    assert _git(wt, 'ls-remote', '--refs', 'origin', f'refs/heads/{branch}').strip() == (
        f'{base}\trefs/heads/{branch}'
    )
    events = q.get_exec_state('first')['events']
    assert not [e for e in events if e['event'] == 'lineage_cleanup_verified']
    refused = [e for e in events if e['event'] == 'lineage_cleanup_refused']
    assert len(refused) == 1
    assert refused[0]['reason'] == 'commit_window_changed'
    with q._connect() as conn:
        assert _void_successor(conn, 'first') is False
    denied(
        q,
        extra('retry', replaces_task_id='first', agent_override='codex'),
        'review_already_used:unknown:cleanup_refused:commit_window_changed',
    )


@pytest.mark.parametrize('defect,expected_reason', [
    ('legacy_no_quiescence', 'review_already_used:unknown:quiescence_unverified'),
    ('quiescence_false', 'review_already_used:unknown:quiescence_unverified'),
    ('surviving_pids', 'review_already_used:unknown:quiescence_unverified'),
    ('leader_not_reaped', 'review_already_used:unknown:quiescence_unverified'),
    ('missing_window_closed', 'review_already_used:unknown:commit_window_unverified'),
    ('nonmonotonic_window', 'review_already_used:unknown:commit_window_unverified'),
    ('missing_exclusive_writer', 'review_already_used:unknown:commit_window_unverified'),
    ('concurrent_writer_task', 'review_already_used:unknown:commit_window_concurrent_writer'),
    ('push_at_recorded', 'review_already_used'),
    ('pushed_event', 'review_already_used'),
    ('worker_orphaned_event', 'review_already_used:unknown:worker_orphaned'),
    ('historical_8114_no_proof', 'review_already_used:unknown:missing_cleanup_proof'),
])
def test_stored_cleanup_proof_requires_quiescence_and_commit_window(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port, defect, expected_reason):
    import asyncio
    from agent_crew.lineage_human_gate import _void_successor

    server, wt, branch, base, task, app, _ = _setup_real_quota_dispatcher(
        tmp_db, tmp_path, monkeypatch, unused_tcp_port, q)
    spawn = asyncio.create_subprocess_exec

    async def worker(*args, **kwargs):
        return await spawn(
            '/bin/sh', '-c',
            """echo '{"status":"ERROR","error":"Individual quota reached"}'; exit 1""",
            **kwargs,
        )

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, 'implementer'))

    with q._connect() as conn:
        assert _void_successor(conn, 'first') is True
        row = conn.execute(
            "SELECT event_id, at, fields FROM task_exec_events "
            "WHERE task_id='first' AND event='lineage_cleanup_verified'"
        ).fetchone()
        fields = json.loads(row['fields'])
        if defect == 'legacy_no_quiescence':
            for k in list(fields):
                if k.startswith(('quiescence_', 'window_')) or k in ('leader_reaped', 'exclusive_writer'):
                    fields.pop(k)
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'quiescence_false':
            fields['quiescence_verified'] = False
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'surviving_pids':
            fields['quiescence_surviving_pids'] = [99999]
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'leader_not_reaped':
            fields['leader_reaped'] = False
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'missing_window_closed':
            fields.pop('window_closed_at')
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'nonmonotonic_window':
            fields['window_closed_at'] = fields['window_opened_at'] - 1.0
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'missing_exclusive_writer':
            fields['exclusive_writer'] = False
            conn.execute("UPDATE task_exec_events SET fields=? WHERE event_id=?",
                         (json.dumps(fields), row['event_id']))
        elif defect == 'concurrent_writer_task':
            receipt = conn.execute(
                "SELECT receipt_id FROM tasks WHERE task_id='first'"
            ).fetchone()['receipt_id']
            conn.execute(
                "INSERT INTO tasks (task_id, task_type, status, description, project, branch, "
                "pr_number, context, created_at, dispatched_at, receipt_id) "
                "VALUES ('concurrent-writer', 'implement', 'in_progress', 'other', 'agent_crew', "
                "?, 1090, ?, ?, ?, ?)",
                (branch, json.dumps({'pr_number': 1090}),
                 fields['dispatched_at'] - 0.5, fields['dispatched_at'], receipt),
            )
        elif defect == 'push_at_recorded':
            conn.execute("UPDATE tasks SET push_at=? WHERE task_id='first'", (row['at'],))
        elif defect == 'pushed_event':
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES ('first', 'pushed', ?, '{}')",
                (row['at'],),
            )
        elif defect == 'worker_orphaned_event':
            conn.execute(
                "INSERT INTO task_exec_events (task_id, event, at, fields) "
                "VALUES ('first', 'worker_orphaned', ?, '{\"reason\":\"test\"}')",
                (row['at'],),
            )
        elif defect == 'historical_8114_no_proof':
            conn.execute(
                "DELETE FROM task_exec_events "
                "WHERE task_id='first' AND event IN ('lineage_prepared', 'lineage_cleanup_verified')"
            )
        assert _void_successor(conn, 'first') is False

    denied(q, extra('retry', replaces_task_id='first', agent_override='codex'), expected_reason)


def test_quota_clean_replacement_allows_later_round_even_after_retry_pushes(
        q, tmp_db, tmp_path, monkeypatch, unused_tcp_port):
    import asyncio
    from agent_crew.lineage_human_gate import _void_successor

    server, wt, branch, base, task, app, _ = _setup_real_quota_dispatcher(
        tmp_db, tmp_path, monkeypatch, unused_tcp_port, q)
    spawn = asyncio.create_subprocess_exec

    async def worker(*args, **kwargs):
        return await spawn(
            '/bin/sh', '-c',
            """echo '{"status":"ERROR","error":"Individual quota reached"}'; exit 1""",
            **kwargs,
        )

    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', worker)
    with TestClient(app):
        asyncio.run(app.state.dispatch_task(task, 'implementer'))
    assert q.enqueue(extra('retry', replaces_task_id='first', agent_override='codex')) == 'retry'
    # Simulate retry dispatching and pushing AFTER first's closed commit window.
    later = time.time() + 10.0
    with q._connect() as conn:
        conn.execute(
            "UPDATE tasks SET dispatched_at=?, push_at=? WHERE task_id='retry'",
            (later, later + 1.0),
        )
    review(q, 'retry', 'review2')
    refuse(q, 'review2')
    with q._connect() as conn:
        assert _void_successor(conn, 'first') is True
    assert q.enqueue(extra('second', 'review2', 'c222')) == 'second'
