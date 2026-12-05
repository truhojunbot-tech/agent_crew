"""Operator-only script scope and deterministic affected test selection."""
import json

import pytest

from agent_crew import script_tester as st
from agent_crew.script_test_selection import select_tests, pytest_parts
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


def test_integration_keeps_full(project, tmp_path, operator):
    record = run(project, tmp_path, {'src/uncovered.py': ''}, project='demo', force_full=True)
    assert record['effective_test_scope'] == 'full_suite'


def test_collection_error_anywhere_fails(project, tmp_path, operator):
    record = run(project, tmp_path, {'tests/test_other.py': 'import nonexistent_module_1147\n'}, project='demo')
    assert record['outcome'] == st.FAILED
    assert record['reason'] == 'collection_failed'
    assert 'base' not in record


def test_env_and_repo_cannot_reduce(tmp_path, operator, monkeypatch):
    from agent_crew.script_test_selection import selection_plan
    monkeypatch.setenv('AGENT_CREW_TEST_SCOPE', '{"full_suite": false}')
    assert selection_plan(str(tmp_path), 'pytest tests', set(), project='demo')[
        'effective_test_scope'] == 'full_suite'
    monkeypatch.delenv('AGENT_CREW_TEST_SCOPE')
    operator.unlink()
    (tmp_path / '.agent_crew').mkdir()
    (tmp_path / '.agent_crew/test_scope.json').write_text('{"full_suite": false}')
    assert selection_plan(str(tmp_path), 'pytest tests', set(), project='demo')[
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


@pytest.mark.parametrize('branch,title,labels,full', [
    ('integration/batch', 'Batch', [], True),
    ('feature', 'Integration PR', [], True),
    ('feature', '[Integration] batch', [], True),
    ('feature', 'Normal', [{'name': 'integration'}], True),
    ('feature', 'Normal', [], False),
])
def test_integration_metadata_is_full(tmp_path, operator, monkeypatch, branch, title, labels, full):
    import subprocess
    monkeypatch.setattr(st.subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess(
        a, 0, json.dumps({'headRefName': branch, 'title': title, 'labels': labels})))
    assert st.integration_test_task(_task('sha', test_scope='targeted'), str(tmp_path), 'demo') is full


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
                         {'src/thing.py': 'VALUE = 2\n'})
    base, head = st.resolve_refs(repo, base_branch='main', pr_number=7, head_sha=head)
    record = st.run_script_test(repo, base_sha=base, head_sha=head,
                               state={'test_command': PYTEST + ' tests'},
                               project='demo', cache_dir=str(tmp_path / 'cache'))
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
    from agent_crew.script_test_selection import selection_plan
    plan = selection_plan(str(tmp_path), 'pytest tests', {'requirements/dev.in'}, project='demo')
    assert plan['effective_test_scope'] == 'full_suite'
    assert plan['scope_fallback'] == 'shared_test_configuration'


@pytest.mark.parametrize('source', [
    "import sys; sys.path.insert(0, 'tools/ci'); import driver",
    "import ci.driver",
    "from tools.ci import driver",
])
def test_import_suffix_attribution(tmp_path, operator, source):
    from agent_crew.script_test_selection import selection_plan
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
    assert record['base']['counts']['passed'] == 2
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
