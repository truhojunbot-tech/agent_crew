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
import subprocess

from agent_crew.testing_policy import load_scope, effective_scope


def pytest_parts(command: str) -> tuple[list[str], list[str]] | None:
    """Split a supported plain pytest command into launcher/options and roots.

    Refuse selectors and unknown flags: guessing which argv is an option value
    could silently shrink collection. With no explicit roots, scan the checkout.
    """
    return read_pytest_command(command)[0]


def _named(word: str) -> str:
    """Name a refused word. A value after ``=`` can be a secret: drop it."""
    return (word.partition('=')[0] or word[:1])[:80]


def read_pytest_command(command: str) -> tuple[tuple[list[str], list[str]] | None, str]:
    """``(parts, '')`` for a supported command, else ``(None, <refused word>)``."""
    shell = re.search(r'[;&|<>()#\n\\$`]', command)
    if shell:
        return None, _named(next((w for w in command.split() if shell[0] in w), 'newline'))
    try:
        words = shlex.split(command)
    except ValueError:
        return None, 'unbalanced_quote'
    if not words:
        return None, 'empty_command'
    if os.path.basename(words[0]) in {'pytest', 'py.test'}:
        index = 1
    elif (re.fullmatch(r'python(?:\d+(?:\.\d+)?)?', os.path.basename(words[0]))
          and words[1:3] == ['-m', 'pytest']):
        index = 3
    else:
        return None, _named(words[0])
    options, roots = words[:index], []
    while index < len(words):
        word = words[index]
        if word in {'-q', '-v', '-x', '--disable-warnings'}:
            options.append(word)
        elif word in {'-p', '--timeout', '--maxprocesses', '-n'} and index + 1 < len(words):
            options.extend(words[index:index + 2])
            index += 1
        elif (word == '--dist' and index + 1 < len(words)
              and re.fullmatch(r'[a-z]+', words[index + 1])):
            options.extend(words[index:index + 2])
            index += 1
        elif re.fullmatch(r'--(?:(?:timeout|maxprocesses|capture|tb|color)=.+|dist=[a-z]+)', word):
            options.append(word)
        elif (word.startswith('-') or '::' in word or Path(word).is_absolute()
              or '..' in Path(word).parts):
            return None, _named(word)
        else:
            roots.append(word)
        index += 1
    return (options, roots), ''


def unreadable_test_command(state: object, project: str) -> tuple[str, str] | None:
    """``(command, refused word)`` when selection is expected but cannot work."""
    command = state.get('test_command') if isinstance(state, dict) else None
    command = command.strip() if isinstance(command, str) else ''
    if not command:
        return None
    scope = load_scope('', project)
    if scope['source_kind'] != 'operator' or scope['full_suite']:
        return None
    parts, word = read_pytest_command(command)
    return None if parts is not None else (command, word)


def module_names(path: str) -> set[str]:
    parts = list(Path(path).with_suffix('').parts)
    if parts[-1:] == ['__init__']:
        parts.pop()
    return {'.'.join(parts[i:]) for i in range(len(parts))}


def is_test(path: str) -> bool:
    return Path(path).name.startswith('test_') or Path(path).name.endswith('_test.py')


def _module_references(relative: str, source: str, modules: dict[str, set[str]]) -> set[str]:
    """Match imports (including relative imports) and literal path loaders."""
    imports = set()
    for node in ast.walk(ast.parse(source, filename=relative)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ''
            if node.level:
                package = relative.split('/')[:-node.level]
                prefix = '.'.join(package + ([prefix] if prefix else []))
            imports.add(prefix)
            imports.update(f'{prefix}.{alias.name}' for alias in node.names)
    # Match imports of submodules when a package __init__ changes.
    prefixes = set()
    for name in imports:
        parts = name.split('.')
        prefixes.update('.'.join(parts[:i]) for i in range(1, len(parts) + 1))
    matches = set()
    for path, names in modules.items():
        file = Path(path)
        if (file.name in source or f"'{file.stem}'" in source or f'"{file.stem}"' in source
                or not names.isdisjoint(prefixes)):
            matches.add(path)
    return matches


def test_attributions(checkout: str, roots: list[str], changed: set[str]
                      ) -> tuple[list[str], dict[str, list[str]]]:
    """Map changes to direct tests and tests of modules consuming each file."""
    python = {p for p in changed if p.endswith('.py')}
    # Preserve the operator's empty-selection handling for non-Python-only diffs.
    if not python:
        return [], {}
    sources = {p: module_names(p) for p in python if not is_test(p)}
    # A basename also matches a full path, but not a suffix like other_data.json.
    data = {p: re.compile(rf'(?<![\w.-]){re.escape(Path(p).name)}(?![\w.-])')
            for p in changed - python}
    selected = {p for p in python if is_test(p) and (Path(checkout) / p).is_file()}
    attributions = {p: set() for p in sorted(changed - selected)}

    def data_references(source: str) -> set[str]:
        return {p for p, pattern in data.items() if pattern.search(source)}

    # Consumers can live outside pytest's roots and need not have changed.
    consumers = {}
    if data or sources:
        for file in Path(checkout).rglob('*.py'):
            if file.is_symlink():
                raise OSError(f'cannot attribute symlinked module: {file}')
            if is_test(file.name):
                continue
            relative = file.relative_to(checkout).as_posix()
            source = file.read_text(encoding='utf-8-sig')
            references = data_references(source) | _module_references(relative, source, sources)
            if references:
                consumers[relative] = references

    modules = {**sources, **{p: module_names(p) for p in consumers}}
    for root in roots or ['.']:
        path = Path(checkout) / root
        candidates = [path] if path.is_file() else path.rglob('*.py')
        for file in candidates:
            if not is_test(file.name):
                continue
            relative = file.relative_to(checkout).as_posix()
            source = file.read_text(encoding='utf-8-sig')
            matched = _module_references(relative, source, modules)
            direct = data_references(source) | (matched & sources.keys())
            indirect = {p for module in matched for p in consumers.get(module, ())}
            if direct or indirect:
                selected.add(relative)
            # Indirect Python imports add tests, but cannot rescue an unmapped
            # Python change. A data file may be covered solely via its loader.
            for p in direct | (indirect & data.keys()):
                attributions[p].add(relative)
    return sorted(selected), {p: sorted(tests) for p, tests in attributions.items()}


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
    parts, refused = read_pytest_command(command)
    unread = f'unsupported_command:{refused}' if parts is None else 'no_diff'
    if callable(changed):
        try:
            changed = changed()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return {**plan, 'scope_fallback': unread}
    plan['non_python_changes'] = sorted(p for p in changed or [] if not p.endswith('.py'))
    if not changed or parts is None:
        return {**plan, 'scope_fallback': unread}
    if shared_configuration_changed(changed):
        return {**plan, 'scope_fallback': 'shared_test_configuration'}
    options, roots = parts
    try:
        selected, attributions = test_attributions(checkout, roots, changed)
    except (OSError, SyntaxError, ValueError, RuntimeError):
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
