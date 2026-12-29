"""Operator-only script scope and deterministic affected test selection."""
import json
import subprocess

import pytest

from agent_crew import script_tester as st
from agent_crew.script_test_selection import select_tests, pytest_parts, selection_plan
from tests.unit.test_issue_772_script_test_stage import project, server, PYTEST, _task


def test_selection_imports_and_old_names(tmp_path):
    (tmp_path / 'tests').mkdir()
    for name, source in {'test_a.py': 'from pkg import old\n',
                         'test_b.py': 'import pkg.new\n',
                         'test_c.py': 'import unrelated\n'}.items():
        (tmp_path / 'tests' / name).write_text(source)
    assert select_tests(str(tmp_path), ['tests'],
                        {'src/pkg/old.py', 'src/pkg/new.py', 'tests/test_c.py'}) == [
                            'tests/test_a.py', 'tests/test_b.py', 'tests/test_c.py']


@pytest.mark.parametrize('source', [
    "path = Path(__file__).with_name('suite_changes.py')\n",
    'path = "tools/ci/suite_changes.py"\n',
    "loaded = module('suite_changes')\n",
    'loaded = module("suite_changes")\n',
])
def test_selection_path_loaded_modules(tmp_path, source):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_loader.py').write_text(source)
    (tmp_path / 'tests/test_unrelated.py').write_text('import unrelated\n')
    assert select_tests(str(tmp_path), ['tests'], {'tools/ci/suite_changes.py'}) == [
        'tests/test_loader.py']


@pytest.mark.parametrize('bare_import', [False, True])
def test_path_loaded_regression_runs_instead_of_collection_only(project, tmp_path, operator, bare_import):
    source = '''from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
spec = spec_from_file_location("subject", Path(__file__).with_name("suite_changes.py"))
subject = module_from_spec(spec)
spec.loader.exec_module(subject)
def test_value():
    assert subject.VALUE == 1
'''
    if bare_import:
        source = '''import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import suite_changes as subject
def test_value():
    assert subject.VALUE == 1
'''
    repo, head = project({'tools/ci/suite_changes.py': 'VALUE = 1\n',
                          'tools/ci/test_suite_changes.py': source},
                         {'tools/ci/suite_changes.py': 'VALUE = 2\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head,
                               state={'test_command': PYTEST + ' tools/ci'},
                               project='demo', cache_dir=str(tmp_path / 'cache'))
    assert record['selected_test_files'] == ['tools/ci/test_suite_changes.py']
    assert record['outcome'] == st.FAILED
    assert record['base']['counts']['passed'] == 1
    assert record['new_failures'] == ['tools/ci/test_suite_changes.py::test_value']


@pytest.mark.parametrize('command', ['make test', 'pytest -k smoke tests',
                                     'pytest tests && true', 'pytest --unknown tests'])
def test_unsupported_command_is_full(command):
    assert pytest_parts(command) is None


@pytest.fixture
def operator(tmp_path, monkeypatch):
    monkeypatch.delenv('AGENT_CREW_TEST_SCOPE', raising=False)
    monkeypatch.setenv('AGENT_CREW_BASE', str(tmp_path / 'state'))
    path = tmp_path / 'state' / 'demo' / 'test_scope.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'full_suite': False}))
    return path


def run(build_project, tmp_path, changes, **kwargs):
    repo, head = build_project({'src/thing.py': 'VALUE = 1\n',
                          'tests/test_thing.py': 'import thing\ndef test_value():\n assert thing.VALUE == 1\n',
                          'tests/test_other.py': 'def test_other():\n assert True\n'}, changes)
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    return st.run_script_test(repo, base_sha=base, head_sha=head,
                              state={'test_command': PYTEST + ' tests'},
                              cache_dir=str(tmp_path / 'cache'), **kwargs)


def test_operator_selects_importer_and_preserves_base_evidence(project, tmp_path, operator):
    record = run(project, tmp_path, {'src/thing.py': 'VALUE = 2\n'}, project='demo')
    assert record['effective_test_scope'] == 'targeted'
    assert record['selected_test_files'] == ['tests/test_thing.py']
    assert record['collection']['exit_code'] == 0
    assert record['base']['counts']['passed'] == 1
    assert record['new_failures'] == ['tests/test_thing.py::test_value']


def test_zero_selection_falls_back_to_full(project, tmp_path, operator):
    record = run(project, tmp_path, {'src/uncovered.py': 'VALUE = 2\n'}, project='demo')
    assert record['selected_test_files'] == []
    assert record['counts']['passed'] == 2
    assert record['effective_test_scope'] == 'full_suite'
    assert 'scope=full_suite reason=unmapped_change:src/uncovered.py' in st.record_to_result('t', record).summary


@pytest.mark.parametrize('change', ['conftest.py', 'pytest.ini', 'pyproject.toml', 'requirements-dev.txt'])
def test_shared_config_falls_back(project, tmp_path, operator, change):
    record = run(project, tmp_path, {change: ''}, project='demo')
    assert record['effective_test_scope'] == 'full_suite'
    assert record['counts']['passed'] == 2


def test_no_operator_keeps_full(project, tmp_path):
    record = run(project, tmp_path, {'src/uncovered.py': ''})
    assert record['effective_test_scope'] == 'full_suite'
    assert record['counts']['passed'] == 2


def test_explicit_force_keeps_full(project, tmp_path, operator):
    record = run(project, tmp_path, {'src/thing.py': 'VALUE = 1'}, project='demo', force_full=True)
    assert record['effective_test_scope'] == 'full_suite'


def test_collection_error_anywhere_fails(project, tmp_path, operator):
    record = run(project, tmp_path, {'tests/test_other.py': 'import nonexistent_module_1147\n'}, project='demo')
    assert record['outcome'] == st.FAILED
    assert record['reason'] == 'collection_failed'
    assert 'base' not in record


def test_env_and_repo_cannot_reduce(tmp_path, operator, monkeypatch):
    (tmp_path / 'test_one.py').write_text('import thing')
    monkeypatch.setenv('AGENT_CREW_TEST_SCOPE', '{"full_suite": false}')
    assert selection_plan(str(tmp_path), 'pytest', {'thing.py'}, project='demo')[
        'effective_test_scope'] == 'full_suite'
    monkeypatch.delenv('AGENT_CREW_TEST_SCOPE')
    operator.unlink()
    (tmp_path / '.agent_crew').mkdir()
    (tmp_path / '.agent_crew/test_scope.json').write_text('{"full_suite": false}')
    assert selection_plan(str(tmp_path), 'pytest', {'thing.py'}, project='demo')[
        'effective_test_scope'] == 'full_suite'


def test_economics_persists_selection(tmp_db):
    from agent_crew.queue import TaskQueue
    queue = TaskQueue(tmp_db)
    queue.record_attribution('scope', project='demo', agent='script', role='tester', task_type='test')
    queue.record_test_economics('scope', effective_test_scope='targeted',
                               selected_test_files=['tests/test_a.py'], selection_hash='abc', scope_fallback='unmapped_change:src/missing.py')
    row = queue.get_attribution('scope')
    assert json.loads(row['selected_test_files']) == ['tests/test_a.py']
    assert row['selection_hash'] == 'abc'
    assert row['scope_fallback'] == 'unmapped_change:src/missing.py'


@pytest.mark.parametrize('branch,title,labels', [
    ('integration/batch', 'Batch', []),
    ('feature', 'Union PR', []),
    ('feature', '[Integration] batch', []),
    ('feature', 'Normal', [{'name': 'integration'}]),
    ('feature', 'Normal', []),
])
def test_known_pr_metadata_allows_selection(tmp_path, operator, monkeypatch, branch, title, labels):
    monkeypatch.setattr(st.subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess(
        a, 0, json.dumps({'headRefName': branch, 'title': title, 'labels': labels})))
    assert not st.integration_test_task(_task('sha', test_scope='targeted'), str(tmp_path), 'demo')


@pytest.mark.parametrize('metadata', [
    {}, {'headRefName': '', 'title': 'Union', 'labels': []},
    {'headRefName': 'feature', 'title': None, 'labels': []},
    {'headRefName': 'feature', 'title': 'Integration', 'labels': [{}]},
])
def test_incomplete_metadata_keeps_full(tmp_path, operator, monkeypatch, metadata):
    monkeypatch.setattr(st.subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess(
        a, 0, json.dumps(metadata)))
    assert st.integration_test_task(_task('sha'), str(tmp_path), 'demo')


def test_unknown_pr_metadata_is_full(tmp_path, operator, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError('offline')
    monkeypatch.setattr(st.subprocess, 'run', fail)
    assert st.integration_test_task(_task('sha'), str(tmp_path), 'demo')


@pytest.mark.parametrize('unmapped', [False, True])
def test_targeted_rerun_uses_one_node(project, tmp_path, operator, unmapped):
    calls = []
    node = 'tests/test_thing.py::test_value'
    def runner(command, cwd, timeout_s, *, env):
        calls.append(command)
        if '--collect-only' in command:
            return st.RunOutcome(exit_code=0)
        failed = len(calls) == (1 if unmapped else 2)
        return st.RunOutcome(exit_code=int(failed), counts={'failed' if failed else 'passed': 1},
                             failing_ids=[node] if failed else [],
                             node_outcomes={node: 'failed' if failed else 'passed'},
                             node_failure_counts={"failed": int(failed), "errors": 0})
    record = run(project, tmp_path, {('src/uncovered.py' if unmapped else 'src/thing.py'): 'VALUE = 2\n'}, project='demo', runner=runner)
    assert record['outcome'] == st.PASSED
    assert record['flaky'] == [node]
    offset = 0 if unmapped else 1
    assert calls[offset] == calls[offset + 1]  # same full/selected suite on head and base
    assert node in calls[offset + 2]
    assert 'tests/test_other.py' not in calls[offset + 2]
    assert record['effective_test_scope'] == ('full_suite' if unmapped else 'targeted')


def test_deleted_module_keeps_old_importers(tmp_path):
    from tests.unit.test_issue_772_script_test_stage import _git, _commit
    _git(tmp_path, 'init', '-q')
    _git(tmp_path, 'config', 'user.email', 'test@example.com')
    _git(tmp_path, 'config', 'user.name', 'Test')
    base = _commit(tmp_path, {'old.py': '', 'tests/test_old.py': 'import old\n'}, 'base')
    (tmp_path / 'old.py').rename(tmp_path / 'new.py')
    _git(tmp_path, 'add', '-A')
    changed = st.pr_test_paths(str(tmp_path), base)[1]
    assert {'old.py', 'new.py'} <= changed
    assert select_tests(str(tmp_path), ['tests'], changed) == ['tests/test_old.py']


def test_targeted_pre_existing_failure(project, tmp_path, operator):
    repo, head = project({'src/thing.py': 'VALUE = 1\n',
                          'tests/test_thing.py': 'import thing\ndef test_old():\n assert False\n'},
                         {'src/thing.py': 'VALUE = 2\n',
                          'tests/test_added.py': 'def test_added(): pass\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head,
                               state={'test_command': PYTEST + ' tests'},
                               project='demo', cache_dir=str(tmp_path / 'cache'))
    assert 'tests/test_added.py' in record['selected_test_files']
    assert 'tests/test_added.py' not in record['base']['command']
    assert record['pre_existing'] == ['tests/test_thing.py::test_old']
    assert record['outcome'] == st.PASSED


def test_full_receipt_gate_does_not_accept_targeted(project, tmp_path, operator):
    repo, head = project({'src/thing.py': 'VALUE = 1\n',
                          'tests/test_thing.py': 'import thing\ndef test_old():\n assert True\n'},
                         {'src/thing.py': 'VALUE = 2\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    state = {'test_command': PYTEST + ' tests'}
    record = st.run_script_test(repo, base_sha=base, head_sha=head, state=state,
                               project='demo', cache_dir=str(tmp_path / 'cache'))
    expected = st.expected_receipt(repo, base, head, state)
    assert st.validate_receipt(record, expected) == 'command_mismatch'


@pytest.mark.usefixtures('admit_crew_run')
@pytest.mark.parametrize('unmapped', [False, True])
def test_server_records_actual_selected_scope(unmapped, project, tmp_path, operator, monkeypatch, server):
    from tests.unit.test_issue_772_script_test_stage import _run_through_push_path
    operator.parent.rename(operator.parent.with_name('proj'))
    monkeypatch.setattr(st, 'integration_test_task', lambda *args: False)
    repo, head = project({'src/thing.py': 'VALUE = 1\n',
                          'tests/test_thing.py': 'import thing\ndef test_value():\n assert True\n'},
                         {('src/uncovered.py' if unmapped else 'src/thing.py'): 'VALUE = 2\n'})
    build, _, _, _ = server
    app, queue = build(repo, {'test_command': PYTEST + ' tests'})
    done = _run_through_push_path(app, queue, _task(head, test_scope='full_suite'))
    row = queue.get_attribution(done.task_id)
    assert row['effective_test_scope'] == ('full_suite' if unmapped else 'targeted')
    assert row['test_scope_source'] == 'operator'
    assert json.loads(row['selected_test_files']) == ([] if unmapped else ['tests/test_thing.py'])
    assert row['scope_fallback'] == ('unmapped_change:src/uncovered.py' if unmapped else None)
    record = queue.get_task_context(done.task_id)['script_test']
    assert row['selection_hash'] == record.get('selection_hash')


def test_unselected_failure_waits_for_full_merge_gate(project, tmp_path, operator):
    repo, head = project({'src/thing.py': 'VALUE = 1\n',
                          'tests/test_thing.py': 'import thing\ndef test_value():\n assert True\n',
                          'tests/test_unrelated.py': 'def test_unrelated():\n assert False\n'},
                         {'src/thing.py': 'VALUE = 2\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head,
                               state={'test_command': PYTEST + ' tests'},
                               project='demo', cache_dir=str(tmp_path / 'cache'))
    assert record['outcome'] == st.PASSED
    assert record['counts'] == {'passed': 1}
    assert record['selected_test_files'] == ['tests/test_thing.py']


def test_requirements_directory_falls_back(tmp_path, operator):
    plan = selection_plan(str(tmp_path), 'pytest tests', {'requirements/dev.in'}, project='demo')
    assert plan['effective_test_scope'] == 'full_suite'
    assert plan['scope_fallback'] == 'shared_test_configuration'


@pytest.mark.parametrize('source', [
    "import sys; sys.path.insert(0, 'tools/ci'); import driver",
    "import ci.driver",
    "from tools.ci import driver",
])
def test_import_suffix_attribution(tmp_path, operator, source):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_driver.py').write_text(source)
    plan = selection_plan(str(tmp_path), 'pytest tests', {'tools/ci/driver.py'}, project='demo')
    assert plan['effective_test_scope'] == 'targeted'
    assert plan['source_test_attributions'] == {'tools/ci/driver.py': ['tests/test_driver.py']}


def test_mixed_mapped_and_unmapped_changes(project, tmp_path, operator):
    record = run(project, tmp_path, {'src/thing.py': 'VALUE = 2', 'src/uncovered.py': ''},
                 project='demo')
    assert record['effective_test_scope'] == 'full_suite'
    assert record['scope_fallback'] == 'unmapped_change:src/uncovered.py'
    assert record['counts']['passed'] == 1  # full head still runs test_other
    assert record['base']['counts']['passed'] == 1  # only the failing node on base
    assert record['outcome'] == st.FAILED


def test_test_only_change_is_targeted(project, tmp_path, operator):
    record = run(project, tmp_path, {'tests/test_other.py': 'def test_other(): assert True'},
                 project='demo')
    assert record['effective_test_scope'] == 'targeted'
    assert record['counts'] == {'passed': 1}
    assert record['collection']['exit_code'] == 0


def test_docs_only_does_not_claim_pass(project, tmp_path, operator):
    record = run(project, tmp_path, {'README.md': 'docs', 'data.json': '{}'}, project='demo')
    assert record['effective_test_scope'] == 'targeted'
    assert record['non_python_changes'] == ['README.md', 'data.json']
    assert record['outcome'] == st.INCOMPLETE
    assert record['reason'] == 'no_selected_tests'


# Changed paths from alfred#775 (681ce2b0) and the union alfred#792 (b3a02106).
ALFRED_775 = {
    'governance/bot_project_scope.json', 'governance/project_coordinators.json',
    'tests/test_alfred_dependency_check.py', 'tests/test_chatgpt_directive_trigger.py',
    'tests/test_compact_pack_liveness_726.py', 'tools/alfred_dependency_check.py',
    'tools/chatgpt_directive_trigger.py', 'tools/memory_liveness_check.py',
}
ALFRED_792 = ALFRED_775 | {
    'governance/autonomous-collaboration-baseline.md', 'governance/baseline_rollout.py',
    'governance/blackboard_wake_policy.json', 'instances/athena-ops/CLAUDE.md',
    'tests/conftest.py', 'tests/test_athena_merge_driver.py', 'tests/test_baseline_rollout_414.py',
    'tests/test_batch_suite.py', 'tests/test_blackboard_wake_policy.py',
    'tests/test_coordinator_checkpoint.py', 'tests/test_ledger_stale_check.py',
    'tests/test_pr_stall_watch.py', 'tests/test_review_evidence_watch.py',
    'tests/test_silent_failure_check.py', 'tests/test_silent_failure_check_requeue.py',
    'tests/test_stage_report.py', 'tools/athena_merge_driver.py', 'tools/batch_suite.py',
    'tools/blackboard.py', 'tools/coordinator_checkpoint.py', 'tools/crew_reboot_recover.sh',
    'tools/ledger_stale_check.py', 'tools/notify_telegram.sh', 'tools/pr_stall_watch.py',
    'tools/review_evidence_watch.py', 'tools/silent_failure_check.py', 'tools/stage_report.py',
}


def test_alfred_mixed_diff_and_union(tmp_path, operator):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tools').mkdir()
    for name, source in {
        'tests/test_alfred_dependency_check.py': 'import alfred_dependency_check',
        'tests/test_chatgpt_directive_trigger.py': 'import chatgpt_directive_trigger',
        'tests/test_compact_pack_liveness_726.py': 'import memory_liveness_check',
        'tests/test_owner.py': 'from tools import owner_channel',
        'tools/owner_channel.py': 'SCOPE = "governance/bot_project_scope.json"',
        'tests/test_scope.py': 'path = "bot_project_scope.json"',
        'tests/test_coords.py': 'path = "governance/project_coordinators.json"',
        'tests/test_other.py': 'pass',
    }.items():
        (tmp_path / name).write_text(source)
    plan = selection_plan(str(tmp_path), 'pytest', ALFRED_775, project='demo')
    assert plan['effective_test_scope'] == 'targeted'
    assert plan['source_test_attributions']['governance/bot_project_scope.json'] == [
        'tests/test_owner.py', 'tests/test_scope.py']
    assert plan['selected_test_files'] == sorted(
        {p for p in ALFRED_775 if p.startswith('tests/')} |
        {'tests/test_coords.py', 'tests/test_owner.py', 'tests/test_scope.py'})
    union = selection_plan(str(tmp_path), 'pytest', ALFRED_792, project='demo')
    assert union['effective_test_scope'] == 'full_suite'
    assert union['scope_fallback'] == 'shared_test_configuration'


def test_mixed_requires_evidence_for_each_file(tmp_path, operator):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_one.py').write_text('import thing\npath = "other_data.json"')
    (tmp_path / 'loader.py').write_text('path = "data.json"')
    changes = {'thing.py', 'other_data.json', 'data.json'}
    plan = selection_plan(str(tmp_path), 'pytest tests', changes, project='demo')
    assert plan['command'] == 'pytest tests'
    assert plan['scope_fallback'] == 'unmapped_change:data.json'
    (tmp_path / 'tests/test_two.py').write_text('import loader')
    plan = selection_plan(str(tmp_path), 'pytest tests', changes, project='demo')
    assert plan['effective_test_scope'] == 'targeted'
    assert plan['source_test_attributions']['data.json'] == ['tests/test_two.py']


def test_mapped_union_includes_tests_of_importing_modules(project, operator, tmp_path, monkeypatch):
    from tests.unit.test_issue_1453_change_selection import mock_pr
    mock_pr(monkeypatch, 'union')
    repo, head = project({
        'src/thing.py': 'VALUE = 0', 'src/other.py': 'VALUE = 0',
        'src/helper.py': 'from thing import VALUE',
        'tests/test_thing.py': 'import thing\ndef test_one(): pass',
        'tests/test_other.py': 'import other\ndef test_two(): pass',
        'tests/test_consumer.py': 'import helper\ndef test_three(): pass',
        'tests/test_unrelated.py': 'def test_four(): pass',
    }, {'src/thing.py': 'VALUE = 1', 'src/other.py': 'VALUE = 2'})
    task = _task(head, integration_pr=True)
    task.branch = 'integration/batch'
    result = st.execute_test_task(task, repo=repo, state={'test_command': PYTEST + ' tests'},
                                  cache_dir=str(tmp_path / 'cache'), project='demo')
    record = result.error_info['script_test']
    assert record['effective_test_scope'] == 'targeted'
    assert record['selected_test_files'] == [
        'tests/test_consumer.py', 'tests/test_other.py', 'tests/test_thing.py']
    assert record['counts'] == {'passed': 3}


def test_selector_failure_and_operator_veto_keep_full(tmp_path, operator):
    (tmp_path / 'test_one.py').write_text('import thing\npath = "data.json"')
    changes = {'thing.py', 'data.json'}
    (tmp_path / 'loader.py').write_bytes(b'\xff')
    plan = selection_plan(str(tmp_path), 'pytest', changes, project='demo')
    assert plan['scope_fallback'] == 'import_scan_failed'
    assert plan['command'] == 'pytest'
    (tmp_path / 'loader.py').unlink()
    operator.write_text('{"full_suite":true}')
    plan = selection_plan(str(tmp_path), 'pytest', changes, project='demo')
    assert plan['effective_test_scope'] == 'full_suite'
    assert plan['force_full']


@pytest.mark.parametrize('changed', [None, set()])
def test_missing_or_empty_squash_is_full(tmp_path, operator, changed):
    plan = selection_plan(str(tmp_path), 'pytest', changed, project='demo')
    assert plan['effective_test_scope'] == 'full_suite'
    assert plan['command'] == 'pytest'


def test_deleted_test_does_not_hide_behind_mapped_files(tmp_path, operator):
    (tmp_path / 'test_one.py').write_text('import thing\npath = "data.json"')
    plan = selection_plan(str(tmp_path), 'pytest', {'thing.py', 'data.json', 'test_old.py'},
                          project='demo')
    assert plan['scope_fallback'] == 'unmapped_change:test_old.py'


def test_diff_error_keeps_full(tmp_path, operator):
    def timeout():
        raise subprocess.TimeoutExpired('git', 300)

    plan = selection_plan(str(tmp_path), 'pytest', timeout, project='demo')
    assert plan['effective_test_scope'] == 'full_suite'
    assert plan['command'] == 'pytest'


def test_symlinked_consumer_keeps_full(tmp_path, operator):
    (tmp_path / 'test_one.py').write_text('import thing\npath = "data.json"')
    (tmp_path / 'loader.py').symlink_to('missing')
    plan = selection_plan(str(tmp_path), 'pytest', {'thing.py', 'data.json'}, project='demo')
    assert plan['scope_fallback'] == 'import_scan_failed'


@pytest.mark.parametrize('workers', ['', ' -n 2'])
def test_base_intersects_failing_nodes_with_pytest_collection(
        project, tmp_path, operator, workers):  # noqa: F811
    if workers:
        pytest.importorskip('xdist')
    old = 'tests/test_old_한.py'
    new = 'tests/test_new#pr.py'
    base_tests = ('def test_old(): assert False\n'
                  'def test_regression(): pass\n'
                  'def test_unrelated(): assert False\n')
    repo, head = project({old: base_tests}, {
        old: ('def test_old(): assert False\n'
              'def test_regression(): assert False\n'
              'def test_added(): assert False\n'),
        new: 'def test_new(): assert False\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head, project='demo',
                                state={'test_command': PYTEST + workers + ' tests'},
                                cache_dir=str(tmp_path / 'cache'))
    assert record['effective_test_scope'] == 'targeted'
    assert record['pre_existing'] == [old + '::test_old']
    assert set(record['new_failures']) == {
        old + '::test_regression', old + '::test_added', new + '::test_new'}
    assert record['no_waiver'][new + '::test_new'] == st.NEW_TEST_NO_WAIVER
    assert record['base']['node_outcomes'] == 2
    assert record['base']['failing_ids'] == record['pre_existing']
    assert new not in record['base']['command']


@pytest.mark.parametrize('path', ['tests/test_new.py', 'tests/test_old.py'])
def test_no_matching_failure_on_base(project, tmp_path, operator, path):  # noqa: F811
    repo, head = project({'tests/test_old.py': 'def test_old(): pass\n'},
                         {path: 'def test_new(): assert False\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head, project='demo',
                                state={'test_command': PYTEST}, cache_dir=str(tmp_path / 'cache'))
    node = path + '::test_new'
    assert record['base']['reason'] == 'no_matching_base_tests'
    assert record['new_failures'] == [node]
    assert record['no_waiver'] == {node: st.NEW_TEST_NO_WAIVER}
    assert not list((tmp_path / 'cache').glob('*.json'))
