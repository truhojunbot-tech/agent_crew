"""Conservative, deterministic import/source selection for script pytest runs.

Only the host operator scope can enable this. Unknown command syntax or shared
pytest/dependency configuration keeps the configured full command unchanged.
"""
from __future__ import annotations

import ast
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import re
import shlex

from agent_crew.testing_policy import load_scope, effective_scope


def pytest_parts(command: str) -> tuple[list[str], list[str]] | None:
    """Split a supported plain pytest command into launcher/options and roots.

    Refuse selectors and unknown flags: guessing which argv is an option value
    could silently shrink collection. With no explicit roots, scan the checkout.
    """
    if re.search(r'[;&|<>()#\n\\$`]', command):
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if not words:
        return None
    if os.path.basename(words[0]) in {'pytest', 'py.test'}:
        index = 1
    elif (re.fullmatch(r'python(?:\d+(?:\.\d+)?)?', os.path.basename(words[0]))
          and words[1:3] == ['-m', 'pytest']):
        index = 3
    else:
        return None
    options, roots = words[:index], []
    while index < len(words):
        word = words[index]
        if word in {'-q', '-v', '-x', '--disable-warnings'}:
            options.append(word)
        elif word in {'-p', '--timeout', '--maxprocesses', '-n'} and index + 1 < len(words):
            options.extend(words[index:index + 2])
            index += 1
        elif re.fullmatch(r'--(?:timeout|maxprocesses|capture|tb|color)=.+', word):
            options.append(word)
        elif (word.startswith('-') or '::' in word or Path(word).is_absolute()
              or '..' in Path(word).parts):
            return None
        else:
            roots.append(word)
        index += 1
    return options, roots


def module_names(path: str) -> set[str]:
    parts = list(Path(path).with_suffix('').parts)
    if parts[-1:] == ['__init__']:
        parts.pop()
    return {'.'.join(parts[i:]) for i in range(len(parts))}


def is_test(path: str) -> bool:
    return Path(path).name.startswith('test_') or Path(path).name.endswith('_test.py')


def test_attributions(checkout: str, roots: list[str], changed: set[str]
                      ) -> tuple[list[str], dict[str, list[str]]]:
    """Return selected tests and explicit evidence for every changed source.

    Literal path/stem references deliberately over-select to retain path loaders.
    An empty attribution must never authorize a narrowed run.
    """
    sources = sorted(p for p in changed if p.endswith('.py') and not is_test(p))
    modules = {p: module_names(p) for p in sources}
    source_names = {p: (Path(p).name, f"'{Path(p).stem}'", f'"{Path(p).stem}"')
                    for p in sources}
    attributions: dict[str, list[str]] = {p: [] for p in sources}
    selected = {p for p in changed if p.endswith('.py')
                and (Path(p).name.startswith('test_') or Path(p).name.endswith('_test.py'))
                and (Path(checkout) / p).is_file()}
    for root in roots or ['.']:
        path = Path(checkout) / root
        candidates = [path] if path.is_file() else path.rglob('*.py')
        for file in candidates:
            if not (file.name.startswith('test_') or file.name.endswith('_test.py')):
                continue
            relative = file.relative_to(checkout).as_posix()
            source = file.read_text(encoding='utf-8-sig')
            tree = ast.parse(source, filename=relative)
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    prefix = node.module or ''
                    if node.level:
                        package = relative.split('/')[:-node.level]
                        prefix = '.'.join(package + ([prefix] if prefix else []))
                    imports.add(prefix)
                    imports.update(f'{prefix}.{alias.name}' for alias in node.names)
            for path in sources:
                if (any(name in source for name in source_names[path])
                        or any(name == module or name.startswith(module + '.')
                               for name in imports for module in modules[path])):
                    selected.add(relative)
                    attributions[path].append(relative)
    return sorted(selected), {p: sorted(set(tests)) for p, tests in attributions.items()}


def select_tests(checkout: str, roots: list[str], changed: set[str]) -> list[str]:
    return test_attributions(checkout, roots, changed)[0]


def shared_configuration_changed(changed: set[str]) -> bool:
    shared = {'conftest.py', 'pytest.ini', '.pytest.ini', 'pytest.toml', '.pytest.toml',
              'pyproject.toml', 'setup.cfg', 'setup.py', 'tox.ini', 'uv.lock', 'poetry.lock',
              'Pipfile', 'Pipfile.lock', 'pdm.lock'}
    return any(Path(p).name in shared or any(part.startswith('requirements') for part in Path(p).parts)
               for p in changed)


def selection_plan(checkout: str, command: str,
                   changed: set[str] | None | Callable[[], set[str] | None],
                   *, project: str = '', force_full: bool = False) -> dict:
    try:
        scope = load_scope(checkout, project)
    except (OSError, ValueError):
        return {'effective_test_scope': 'full_suite', 'test_scope_source': 'builtin',
                'command': command, 'scope_fallback': 'invalid_scope'}
    plan = {'effective_test_scope': 'full_suite',
            'test_scope_source': scope['source_kind'], 'command': command}
    if force_full or scope['full_suite']:
        return {**plan, 'force_full': True}
    if scope['source_kind'] != 'operator':
        return plan
    if callable(changed):
        changed = changed()
    plan['non_python_changes'] = sorted(p for p in changed or [] if not p.endswith('.py'))
    parts = pytest_parts(command)
    if changed is None or parts is None:
        return {**plan, 'scope_fallback': 'unsupported_command_or_diff'}
    if shared_configuration_changed(changed):
        return {**plan, 'scope_fallback': 'shared_test_configuration'}
    # A mapped Python change must not hide consumers of changed data files.
    # Non-Python-only diffs retain the operator's empty-selection handling.
    if plan['non_python_changes'] and any(path.endswith('.py') for path in changed):
        return {**plan, 'scope_fallback': 'mixed_non_python_changes'}
    options, roots = parts
    try:
        selected, attributions = test_attributions(checkout, roots, changed)
    except (OSError, SyntaxError, UnicodeError):
        return {**plan, 'scope_fallback': 'import_scan_failed'}
    plan.update(selected_test_files=selected, source_test_attributions=attributions)
    unmapped = sorted(p for p, tests in attributions.items() if not tests)
    if unmapped:
        return {**plan, 'scope_fallback': 'unmapped_change:' + ','.join(unmapped)}
    digest = hashlib.sha256(json.dumps(selected, separators=(',', ':')).encode()).hexdigest()
    return {**plan, 'effective_test_scope': effective_scope(scope),
            'selected_test_files': selected, 'selection_hash': digest,
            'collection_command': shlex.join(options + ['--collect-only', '-q'] + roots),
            'command': shlex.join(options + selected) if selected else None,
            'rerun_prefix': shlex.join(options)}
