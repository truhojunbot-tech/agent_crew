"""#1510: classify the stored root's own PR anew for each budget decision."""
import pytest

from agent_crew import github
from agent_crew import lineage_human_gate as gate
from tests.unit.test_issue_1081cr_lineage_admission import (
    REPO,
    denied,
    exhausted,
    refuse,
)
from tests.unit.test_issue_1081cr_lineage_admission import q as q  # noqa: PLC0414
from tests.unit.test_issue_1216_supersede_rca_gate import (
    OLD_PR,
    ROOT_RCA,
    fix_after,
    review_of,
    root,
    spend_fix_rounds,
)
from tests.unit.test_issue_1339_design_corrective import (
    design_queue as design_queue,  # noqa: PLC0414
)
from tests.unit.test_issue_1339_design_corrective import (
    offline_comments as offline_comments,  # noqa: PLC0414
)
from tests.unit.test_issue_1391_terminal_cause_round import corrected as corrected  # noqa: PLC0414
from tests.unit.test_issue_1391_terminal_cause_round import spent as spent  # noqa: PLC0414
from tests.unit.test_issue_1420_root_fresh_cap import EXHAUSTED, plain, replacement

DOC = {'filename': 'docs/design/topic/plan.md', 'status': 'modified'}
CODE = {'filename': 'src/example.py', 'status': 'modified'}


@pytest.fixture(autouse=True)
def pulls(monkeypatch):
    files = {}
    monkeypatch.setattr(github, 'pr_landing_metadata', lambda *a, **kw: {'state': 'unknown'})

    def api(path, timeout):
        prefix = f'repos/{REPO}/pulls/'
        if not path.startswith(prefix):
            return None
        number, _, page = path[len(prefix):].partition('/files?per_page=100&page=')
        number = int(number)
        entries = files.get(number)
        if entries is None:
            return None
        if not page:
            return {'number': number, 'base': {'repo': {'full_name': REPO}},
                    'changed_files': len(entries), 'head': {'sha': 'a' * 40}}
        offset = (int(page) - 1) * 100
        return entries[offset:offset + 100]

    monkeypatch.setattr(github, '_landing_api', api)
    return files


def test_athena_first_code_replacement(q, pulls):
    q.enqueue(root('original'))
    q.enqueue(root('build'))
    review_of(q, 'original', 'old-rc', 1468)
    for number in (1714, 1715):
        pulls[number] = [DOC]
        name = f'r{number}'
        q.enqueue(replacement(name, 1468, 'old-rc'))
        review_of(q, name, f'rc{number}', number)
    review_of(q, 'build', 'build-rc', 1729)
    assert q.enqueue(replacement('code', 1729, 'build-rc')) == 'code'


def test_1513_auto_fix_and_two_local_rounds(spent, pulls):
    q = spent
    q.patch_context('corr', {'fix_round': 1})
    pulls[1513] = [DOC]
    q.enqueue(root('replacement', supersedes=OLD_PR,
                   failure_rca={**ROOT_RCA, 'evidence_ref': 'review5'}))
    stamp = q.get_task('replacement').context['cap_inherited_from']
    assert (stamp['fix_rounds'], stamp['extra_rounds']) == (1, 4)
    review_of(q, 'replacement', 'rc', 1513)
    fix = fix_after(q, 'rc')
    assert fix is not None
    review_of(q, fix, 'after-fix', 1513)
    refuse(q, 'after-fix')
    parent = 'after-fix'
    for name, finding in [('x1', 'c611'), ('x2', 'c622')]:
        assert q.enqueue(plain(name, parent, finding, 1513)) == name
        parent = review_of(q, name, f'after-{name}', 1513)
        refuse(q, parent)
    denied(q, plain('x3', parent, 'c633', 1513), 'extra_rounds_exhausted')
    assert q.get_task('replacement').context['cap_inherited_from'] == stamp


def test_two_code_roots_still_exhaust_cap_across_design(q, pulls):
    exhausted(q)
    previous, evidence = OLD_PR, 'review'
    for number, files in [(1501, [CODE]), (1502, [DOC]), (1503, [CODE])]:
        pulls[number] = files
        name = f'r{number}'
        q.enqueue(replacement(name, previous, evidence))
        evidence = review_of(q, name, f'rc{number}', number)
        previous = number
    denied(q, replacement('third-code', previous, evidence), EXHAUSTED)


@pytest.mark.parametrize('case', [
    'mixed', 'unreadable', 'truncated', 'empty', 'missing-pr', 'wrong-repo',
    'rename-in', 'missing-old-name', 'lookalike', 'traversal', 'page-error', 'duplicate',
])
def test_non_design_or_unknown_counts_and_inherits(q, pulls, monkeypatch, case):
    spend_fix_rounds(q)
    q.enqueue(root('r1', supersedes=OLD_PR, failure_rca=ROOT_RCA))
    review_of(q, 'r1', 'rc1', 1513)
    pulls[1513] = {
        'mixed': [DOC, CODE],
        'empty': [],
        'rename-in': [dict(DOC, status='renamed', previous_filename='src/old.py')],
        'missing-old-name': [dict(DOC, status='renamed')],
        'lookalike': [dict(DOC, filename='docs/designer/x.md')],
        'traversal': [dict(DOC, filename='docs/design/../../src/x.py')],
        'duplicate': [DOC, DOC],
    }.get(case, [DOC])
    if case == 'missing-pr':
        # Even a review naming a docs PR cannot supply a missing root PR.
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET pr_number=NULL WHERE task_id='r1'")
    api = github._landing_api

    def faulty(path, timeout):
        if case == 'unreadable' or (case == 'page-error' and '/files?' in path):
            return None
        result = api(path, timeout)
        if isinstance(result, dict):
            if case == 'truncated':
                result['changed_files'] += 1
            if case == 'wrong-repo':
                result['base']['repo']['full_name'] = 'other/repo'
        return result

    monkeypatch.setattr(github, '_landing_api', faulty)
    assert fix_after(q, 'rc1') is None
    assert 'fix_rounds_exhausted' in q.get_task('rc1').context['lineage_terminal_reason']
    q.enqueue(replacement('r2', OLD_PR, 'review2'))
    denied(q, replacement('r3', OLD_PR, 'review2'), EXHAUSTED)


def test_all_pages_and_both_rename_paths(pulls):
    pulls[1513] = [dict(DOC, filename=f'docs/design/{i}.md') for i in range(100)]
    pulls[1513].append(dict(DOC, status='renamed', previous_filename='docs/design/old.md'))
    assert github.pr_changes_only_design(REPO, 1513)
    pulls[1513][-1] = CODE
    assert not github.pr_changes_only_design(REPO, 1513)
    pulls[1513] = [dict(DOC, filename=f'docs/design/{i}.md') for i in range(3000)]
    assert not github.pr_changes_only_design(REPO, 1513)


def test_push_during_pagination_is_unknown(pulls, monkeypatch):
    pulls[1513] = [dict(DOC, filename=f'docs/design/{i}.md') for i in range(101)]
    api = github._landing_api
    heads = iter(['a' * 40, 'b' * 40])

    def moving(path, timeout):
        result = api(path, timeout)
        if isinstance(result, dict):
            result['head']['sha'] = next(heads)
        return result

    monkeypatch.setattr(github, '_landing_api', moving)
    assert not github.pr_changes_only_design(REPO, 1513)


def through_x1(q, pulls):
    spend_fix_rounds(q)
    pulls[1513] = [DOC]
    q.enqueue(replacement('r1', OLD_PR, 'review2'))
    review_of(q, 'r1', 'rc1', 1513)
    refuse(q, 'rc1')
    q.enqueue(plain('x1', 'rc1', 'c611', 1513))
    review_of(q, 'x1', 'after-x1', 1513)
    refuse(q, 'after-x1')


def test_code_added_after_x1_restores_both_charges(q, pulls):
    from agent_crew.pipeline import lineage_inherited_fix_rounds

    through_x1(q, pulls)
    original = q.get_task('r1')
    assert lineage_inherited_fix_rounds({}, original, queue=q, pr_number=1513) == 0
    pulls[1513].append(CODE)
    assert lineage_inherited_fix_rounds({}, original, queue=q, pr_number=1513) == 1
    denied(q, plain('x2', 'after-x1', 'c622', 1513), 'extra_rounds_exhausted')
    q.enqueue(replacement('r2', 1513, 'after-x1'))
    denied(q, replacement('r3', OLD_PR, 'review2'), EXHAUSTED)


def test_code_after_design_retains_original_history_once(spent, pulls):
    q = spent
    q.patch_context('corr', {'fix_round': 1})
    pulls[1513] = [DOC]
    q.enqueue(replacement('r1', OLD_PR, 'review5'))
    review_of(q, 'r1', 'rc1', 1513)
    refuse(q, 'rc1')
    q.enqueue(replacement('r2', 1513, 'rc1'))
    stamp = q.get_task('r2').context['cap_inherited_from']
    assert stamp['root_task_ids'] == ['r1']
    assert (stamp['fix_rounds'], stamp['extra_rounds'], stamp['corrective_rounds']) == (1, 4, 1)


def test_locked_replacement_count_and_ladder_use_prefetched_facts(spent, pulls, monkeypatch):
    from agent_crew.next_admissible import _Rows, ladder_state

    q = spent
    pulls[1513] = [DOC]
    q.enqueue(replacement('r1', OLD_PR, 'review5'))
    review_of(q, 'r1', 'rc1', 1513)
    request = replacement('r2', 1513, 'rc1')
    with q._connect() as conn:
        parsed = gate._project_rows(conn, 'agent_crew')
        rows = _Rows(conn, 'agent_crew', parsed)
        facts = {}
        gate.read_design_only_prs(parsed, request.context, {'r1'}, facts)
        monkeypatch.setattr(github, '_landing_api', lambda *args: pytest.fail('locked read'))
        conn.execute('BEGIN IMMEDIATE')
        assert gate._replacement_root_count(
            conn, parsed, rows.by_id, {'r1'}, request.context, design_prs=facts) == 0
        assert ladder_state(conn, rows, 'r1', repo=REPO, design_prs=facts)['total'] == 0
        assert ladder_state(conn, rows, 'r1', repo='other/repo', design_prs=facts)['total'] == 4


def test_preview_refresh_and_locked_write_share_one_read(q, pulls, monkeypatch):
    through_x1(q, pulls)
    precheck = q._admission_precheck
    api = github._landing_api
    record = gate.record_lineage_extra_round
    previews, writes, reads = [], [], []

    def inspect_read(path, timeout):
        # A second SQLite writer can acquire the lock during every GitHub read.
        with q._connect() as conn:
            conn.execute('PRAGMA busy_timeout=0')
            conn.execute('BEGIN IMMEDIATE')
            conn.rollback()
        reads.append(path)
        return api(path, timeout)

    def refresh(*args, **kwargs):
        snapshot = precheck(*args, **kwargs)
        previews.append(snapshot.grant)
        pulls[1513].append(CODE)
        # Force the cold snapshot path after a successful preview.

    def inspect_write(conn, grant, **kwargs):
        assert conn.in_transaction
        writes.append(grant)
        return record(conn, grant, **kwargs)

    monkeypatch.setattr(github, '_landing_api', inspect_read)
    monkeypatch.setattr(q, '_admission_precheck', refresh)
    monkeypatch.setattr(gate, 'record_lineage_extra_round', inspect_write)
    assert q.enqueue(plain('x2', 'after-x1', 'c622', 1513)) == 'x2'
    assert len(writes) == 1 and previews == writes
    assert [path for path in reads if '/files?' in path] == [
        f'repos/{REPO}/pulls/1513/files?per_page=100&page=1']


@pytest.mark.parametrize(('site', 'case'), [
    ('slots', 'same'), ('slots', 'external'), ('slots', 'child'),
    ('auto', 'same'), ('auto', 'external'), ('auto', 'child'), ('auto', 'sibling'),
    ('auto', 'late-owner'), ('queue', 'late-owner'), ('slots', 'missing-child'),
    ('extra', 'same'), ('extra', 'external'), ('extra', 'target'),
    ('extra', 'missing'), ('extra', 'conflict'), ('extra', 'child'), ('extra', 'code-rounds'),
    ('ladder', 'child'), ('prefetch', 'same'),
    ('queue', 'retry'), ('cli', 'retry'),
])
def test_design_exemption_binding(q, pulls, monkeypatch, tmp_path, capsys, site, case):
    """A GitHub file fact applies only to its own new, single-PR lineage."""
    import json
    from dataclasses import asdict

    from agent_crew import design_decision_id
    from agent_crew.next_admissible import _Rows, ladder_state
    from tests.unit.test_issue_1081cr_lineage_admission import decision_id, design, task
    from tests.unit.test_issue_1216_supersede_rca_gate import finish, two_rounds_spent

    pr = OLD_PR if case == 'same' else 1513
    pulls[pr] = [DOC]
    pulls[1599] = [CODE]
    if case == 'external':
        q.enqueue(root('other'))
        finish(q, 'other', pr)
    two_rounds_spent(q)
    q.patch_context('extra2', {'fix_round': 1})
    request = replacement('r1', OLD_PR, 'review3')
    if case == 'retry':
        # A root-linked RCA keeps the inherited counter active under #1420.
        rca = request.context['failure_rca']
        del rca['superseded_pr']
        rca['lineage_root_task_id'] = 'root'
    if site == 'auto':
        del request.context['fix_round_grant']
    q.enqueue(request)
    finish(q, 'r1', pr)
    review_pr = 1599 if case == 'child' else pr
    q.enqueue(task('rc', 'review', prev_task_id='r1', pr_number=review_pr,
                   fix_round_grant=1 if site == 'auto' else 0))
    finish(q, 'rc', review_pr, 'request_changes')
    if case == 'sibling':
        q.enqueue(task('elsewhere', 'review', prev_task_id='r1', pr_number=1599))
        finish(q, 'elsewhere', 1599, 'request_changes')

    if case == 'missing-child':
        with q._connect() as conn:
            conn.execute("UPDATE tasks SET pr_number=NULL, context=json_remove(context, '$.pr_number') "
                         "WHERE task_id='rc'")

    reads = []
    api = github._landing_api

    def race(path, timeout):
        if '/files?' in path:
            reads.append(path)
            if case == 'late-owner':
                q.patch_context('root', {'pr_number': pr})
            else:
                q.record_exec_event('r1', 'concurrent_update')
        return api(path, timeout)

    if site == 'auto':
        if case == 'late-owner':
            monkeypatch.setattr(github, '_landing_api', race)
        assert fix_after(q, 'rc') is None
        assert 'fix_rounds_exhausted' in q.get_task('rc').context['lineage_terminal_reason']
        if case == 'late-owner':
            assert len(reads) == 1
        return
    if site == 'slots':
        q.enqueue(replacement('r2', OLD_PR, 'review3'))
        denied(q, replacement('r3', OLD_PR, 'review3'), EXHAUSTED)
        return
    if site in ('ladder', 'prefetch'):
        with q._connect() as conn:
            parsed = gate._project_rows(conn, 'agent_crew')
            facts = {}
            gate.read_design_only_prs(parsed, request.context, {'root'}, facts)
            if site == 'prefetch':
                assert (REPO, OLD_PR) not in facts
            else:
                rows = _Rows(conn, 'agent_crew', parsed)
                state = ladder_state(conn, rows, 'r1', repo=REPO, design_prs=facts)
                assert state['inherited_extra'] == 2
        return

    refuse(q, 'rc')
    if case in ('same', 'external'):
        denied(q, plain('x1', 'rc', 'c611', pr), 'extra_rounds_exhausted')
        return
    # The ordinary #1420 x1 is still available, even on a different new PR.
    x1_pr = 1599 if case == 'code-rounds' else pr
    assert q.enqueue(plain('x1', 'rc', 'c611', x1_pr)) == 'x1'
    review_of(q, 'x1', 'rc2', x1_pr)
    refuse(q, 'rc2')
    target = {'target': 1599, 'missing': None}.get(case, x1_pr)
    x2 = plain('x2', 'rc2', 'c622', target)
    if case == 'conflict':
        q.patch_context('rc', {'pr_number': 1599})
    if site == 'extra':
        denied(q, x2, 'extra_rounds_exhausted')
        return
    if site == 'queue':
        monkeypatch.setattr(github, '_landing_api', race)
        if case == 'late-owner':
            denied(q, x2, 'extra_rounds_exhausted')
        else:
            assert q.enqueue(x2) == 'x2'
    else:
        q.enqueue(x2)
        review_of(q, 'x2', 'rc3', pr)
        refuse(q, 'rc3')
        third = design('third', 'rc3')
        third.context['pr_number'] = pr
        third.context['technical_extra_round']['failure_rca']['evidence_ref'] = 'rc3'
        path = tmp_path / 'design.json'
        path.write_text(json.dumps(asdict(third)))
        monkeypatch.setattr(github, '_landing_api', race)
        design_decision_id.main([str(q.db_path), str(path)])
        assert capsys.readouterr().out.strip() == decision_id(
            REPO, '1081', 'r1', 'rc3', '333', 'third', '7671297929')
    assert len(reads) == 1
