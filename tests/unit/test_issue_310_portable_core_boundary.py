"""Guard the portable core while existing fleet defaults await later #310 slices."""

import ast
from collections import Counter
import sys
from pathlib import Path

import pytest


SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "agent_crew"

# Public optional integrations already imported by the package. Any new
# non-stdlib import needs an explicit boundary review before it is allowed.
PUBLIC_IMPORT_ROOTS = {
    "agent_crew", "click", "cryptography", "fastapi", "httpx",
    "jsonschema", "mcp", "pydantic",
    # Optional memory-hybrid extra: lazy imports; absent dependencies use lexical fallback.
    "numpy", "onnxruntime", "tokenizers",
}

PRIVATE_MARKERS = ("/home/truhojun", "~/alfred")

# Existing literals only. Keys are source file:line and the private marker;
# moving or adding one requires recording why it belongs in a later slice.
PRIVATE_LITERAL_ALLOWLIST = {
    ("cea/input_providers/admission_inputs.py", 28, "/home/truhojun"):
        "Optional CEA subprocess default; an environment path can replace it.",
    ("cea/input_providers/budget.py", 36, "/home/truhojun"):
        "Optional CEA quota cache default; an environment path can replace it.",
    ("cea/input_providers/snapshot.py", 46, "/home/truhojun"):
        "Optional CEA snapshot default; an environment path can replace it.",
    ("cea/wiring.py", 69, "/home/truhojun"):
        "Optional CEA capability registry default; environment configurable.",
    ("cea/wiring.py", 70, "/home/truhojun"):
        "Optional CEA policy snapshot default; environment configurable.",
    ("cea/wiring.py", 71, "/home/truhojun"):
        "Optional CEA memory command default; environment configurable.",
}

# Existing module-level string constants whose line numbers may shift as
# pool_signal.py evolves. Keyed by (file, constant_name) with exact value and
# marker; multiplicity is checked strictly (exactly one occurrence each).
PRIVATE_CONSTANT_ALLOWLIST = {
    ("pool_signal.py", "DEFAULT_POOL_SIGNAL_PATH"): (
        "~/alfred/quota/pace_signal.json",
        "~/alfred",
        "Quota pool signal default (#1033); AGENT_CREW_POOL_SIGNAL_PATH replaces it.",
    ),
    ("pool_signal.py", "DEFAULT_POOL_GRANTS_PATH"): (
        "~/alfred/quota/pool_grants.json",
        "~/alfred",
        "Quota pool grants default (#1047); AGENT_CREW_POOL_GRANTS_PATH replaces it.",
    ),
}


def _modules():
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        yield path.relative_to(SOURCE_ROOT).as_posix(), ast.parse(path.read_text())


def _module_level_string_constants(tree: ast.Module) -> dict[int, str]:
    """Map AST Constant node id -> module-level constant name for simple assignments."""
    constants: dict[int, str] = {}
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)):
            constants[id(stmt.value)] = stmt.targets[0].id
        elif (isinstance(stmt, ast.AnnAssign) and stmt.simple
              and isinstance(stmt.target, ast.Name)
              and isinstance(stmt.value, ast.Constant)
              and isinstance(stmt.value.value, str)):
            constants[id(stmt.value)] = stmt.target.id
    return constants


def _expected_private_home_literals(
    literal_allowlist=PRIVATE_LITERAL_ALLOWLIST,
    constant_allowlist=PRIVATE_CONSTANT_ALLOWLIST,
) -> Counter:
    expected: Counter = Counter()
    for filename, lineno, marker in literal_allowlist:
        expected[("line", filename, lineno, marker)] += 1
    for (filename, const_name), (exact_value, marker, _reason) in constant_allowlist.items():
        expected[("const", filename, const_name, exact_value, marker)] += 1
    return expected


def _find_private_home_literals(
    modules,
    constant_allowlist=PRIVATE_CONSTANT_ALLOWLIST,
) -> Counter:
    found: Counter = Counter()
    for filename, tree in modules:
        const_nodes = _module_level_string_constants(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for marker in PRIVATE_MARKERS:
                    occurrences = node.value.count(marker)
                    if not occurrences:
                        continue
                    const_name = const_nodes.get(id(node))
                    if const_name is not None:
                        allowed = constant_allowlist.get((filename, const_name))
                        if (allowed is not None
                                and allowed[0] == node.value
                                and allowed[1] == marker):
                            found[("const", filename, const_name, node.value, marker)] += occurrences
                            continue
                    found[("line", filename, node.lineno, marker)] += occurrences
    return found


def _assert_private_home_literals(
    modules,
    *,
    literal_allowlist=PRIVATE_LITERAL_ALLOWLIST,
    constant_allowlist=PRIVATE_CONSTANT_ALLOWLIST,
) -> None:
    found = _find_private_home_literals(modules, constant_allowlist=constant_allowlist)
    expected = _expected_private_home_literals(
        literal_allowlist=literal_allowlist,
        constant_allowlist=constant_allowlist,
    )
    unexpected = sorted((found - expected).items())
    missing = sorted((expected - found).items())
    assert found == expected, (
        f"new or duplicate private literals: {unexpected}; "
        f"stale or missing allowlist entries: {missing}"
    )


def test_portable_core_has_no_private_package_imports():
    allowed = sys.stdlib_module_names | PUBLIC_IMPORT_ROOTS
    offenders = []
    for filename, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module] if node.module else []
            else:
                continue
            for name in names:
                root = name.split(".", 1)[0]
                if root not in allowed:
                    offenders.append(f"{filename}:{node.lineno}: {name}")
    assert offenders == [], "private or undeclared package imports: " + ", ".join(offenders)


def test_portable_core_has_no_new_private_home_literals():
    _assert_private_home_literals(_modules())


def test_named_pool_signal_constants_pass_when_moved():
    source = (
        "\n" * 50
        + 'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        + "\n" * 400
        + 'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
    )
    _assert_private_home_literals(
        [("pool_signal.py", ast.parse(source))],
        literal_allowlist={},
        constant_allowlist=PRIVATE_CONSTANT_ALLOWLIST,
    )


@pytest.mark.parametrize("source", [
    # New unallowlisted literal
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
        'EXTRA_PRIVATE_PATH = "~/alfred/quota/extra.json"\n'
    ),
    # Changed constant value
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/changed.json"\n'
    ),
    # Renamed constant
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'RENAMED_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
    ),
    # Missing constant
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
    ),
    # Duplicate constant assignment (multiplicity 2 != 1)
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
        'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
    ),
    # Duplicate marker inside a single string literal
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json:~/alfred"\n'
    ),
    # Non-module-level assignment inside a function must not satisfy module constant pin
    (
        'DEFAULT_POOL_SIGNAL_PATH = "~/alfred/quota/pace_signal.json"\n'
        'def helper():\n'
        '    DEFAULT_POOL_GRANTS_PATH = "~/alfred/quota/pool_grants.json"\n'
    ),
])
def test_named_pool_signal_constants_reject_mutations_and_duplicates(source):
    with pytest.raises(AssertionError):
        _assert_private_home_literals(
            [("pool_signal.py", ast.parse(source))],
            literal_allowlist={},
            constant_allowlist=PRIVATE_CONSTANT_ALLOWLIST,
        )


def test_line_pinned_literal_rejects_duplicate_marker():
    line_allowlist = {("sample.py", 1, "/home/truhojun"): "test entry"}
    _assert_private_home_literals(
        [("sample.py", ast.parse('X = "/home/truhojun/a"\n'))],
        literal_allowlist=line_allowlist,
        constant_allowlist={},
    )
    with pytest.raises(AssertionError):
        _assert_private_home_literals(
            [("sample.py", ast.parse('X = "/home/truhojun/a:/home/truhojun/b"\n'))],
            literal_allowlist=line_allowlist,
            constant_allowlist={},
        )
    with pytest.raises(AssertionError):
        _assert_private_home_literals(
            [("sample.py", ast.parse('X, Y = "/home/truhojun/a", "/home/truhojun/b"\n'))],
            literal_allowlist=line_allowlist,
            constant_allowlist={},
        )
