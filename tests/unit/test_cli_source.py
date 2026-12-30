"""#940: the crew launcher runs the CLI of the build the target server reports."""
import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
FAKE_CLI = '''import sys
from agent_crew import marker
from pathlib import Path
Path(__file__).with_name("imported").touch()
assert "launcher_only" not in sys.modules
def crew(args):
    own = [m for m in sys.modules if m.split(".")[0] == "agent_crew"]
    print("FAKE", marker.NAME, sorted(own), args)
    return 0
'''


def _root(tmp_path, name):
    package = tmp_path / name / "src" / "agent_crew"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "marker.py").write_text(f"NAME = {name!r}\n")
    (package / "cli.py").write_text(FAKE_CLI)
    return package


@pytest.fixture
def serve():
    servers = []

    def start(health):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(health if self.path == "/health" else {}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        servers.append(server)
        return server.server_port

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _project(tmp_path, name, port, repo=None):
    directory = tmp_path / ".agent_crew" / name
    directory.mkdir(parents=True)
    (directory / "port").write_text(str(port))
    (directory / "state.json").write_text(json.dumps(
        {"project": name, "port": port, "db": str(directory / "tasks.db"),
         "repo_path": str(repo) if repo else ""}))
    return directory


def _crew(tmp_path, *args, cwd=None, block_cli=False, **extra):
    """Run the launcher the way the host wrapper does, in a fresh interpreter."""
    wrapper = tmp_path / "crew"
    wrapper.write_text(f"import sys\nsys.path.insert(0, {str(SRC)!r})\n"
                       f"if {block_cli}: sys.modules['launcher_only'] = None\n"
                       f"if {block_cli}: sys.modules['agent_crew.cli'] = None\n"
                       "from agent_crew.cli_source import main; sys.exit(main())\n")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("AGENT_CREW_") and k != "PYTHONPATH"}
    env.update({"HOME": str(tmp_path), **extra})
    # HOME is a temp dir, so point the user site at the real one (click lives there).
    import click
    env["PYTHONPATH"] = str(Path(click.__file__).parents[1])
    return subprocess.run([sys.executable, str(wrapper), *args], cwd=cwd or tmp_path,
                          env=env, capture_output=True, text=True, timeout=60, check=False)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def two(tmp_path, serve):
    for name, schema in (("alpha", 12), ("beta", 16)):
        port = serve({"project": name, "schema_version": schema,
                      "build": {"source_root": str(_root(tmp_path, "root_" + name))}})
        _project(tmp_path, name, port)
    return tmp_path


@pytest.mark.parametrize("name", ["alpha", "beta"])
@pytest.mark.parametrize("args", [
    ["status", "{}"],
    ["status", "--preview", "50", "{}"],
    ["run", "do it", "--project={}", "--risk-tier", "1"],
    ["run", "do it", "--option-of-a-newer-build", "--project", "{}"],
    ["task", "cancel", "t1", "--project", "{}"],
    ["intent", "--project", "{}", "list"],
    ["roles", "show", "{}"],
])
def test_each_project_runs_its_own_served_build(two, name, args):
    args = [a.format(name) for a in args]
    result = _crew(two, *args)
    assert result.returncode == 0, result.stderr
    # Only the served package is loaded: nothing of the launcher's checkout stays.
    assert result.stdout.strip() == (
        f"FAKE root_{name} ['agent_crew', 'agent_crew.cli', 'agent_crew.marker'] {args}")


def test_project_from_db_path_and_from_cwd(two):
    db = two / ".agent_crew" / "beta" / "tasks.db"
    assert "FAKE root_beta" in _crew(two, "claims", "--db", str(db)).stdout
    repo = two / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".crew-project").write_text("alpha\n")
    assert "FAKE root_alpha" in _crew(two, "run", "do it", cwd=repo).stdout
    outside = _crew(two, "run", "do it")
    assert outside.returncode != 0 and "specify --project" in outside.stderr


def test_custom_base(tmp_path, serve):
    port = serve({"project": "alpha", "build": {"source_root": str(_root(tmp_path, "r"))}})
    _project(tmp_path / "other", "alpha", port)
    base = tmp_path / "other" / ".agent_crew"
    assert "FAKE r " in _crew(tmp_path, "status", "alpha", "--base", str(base)).stdout


def test_health_down_refuses_without_link_fallback(tmp_path):
    port = _free_port()
    _project(tmp_path, "alpha", port)
    (tmp_path / ".agent_crew" / "cli_src").symlink_to(_root(tmp_path, "linked").parent)
    result = _crew(tmp_path, "status", "alpha")
    assert result.returncode != 0
    assert "'alpha'" in result.stderr and str(port) in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("build", [
    None, {}, {"source_root": ""}, {"source_root": "/nonexistent/src/agent_crew"},
    {"source_root": "relative/agent_crew"}, {"source_root": "/tmp"},
])
def test_unusable_source_root_refuses(tmp_path, serve, build):
    port = serve({"project": "alpha", "build": build})
    _project(tmp_path, "alpha", port)
    result = _crew(tmp_path, "status", "alpha")
    assert result.returncode != 0 and result.stdout == ""
    assert "source_root" in result.stderr
    assert "'alpha'" in result.stderr and str(port) in result.stderr


def test_recycled_port_and_unknown_project_refuse(tmp_path, serve):
    port = serve({"project": "beta", "build": {"source_root": str(_root(tmp_path, "r"))}})
    _project(tmp_path, "alpha", port)
    result = _crew(tmp_path, "status", "alpha")
    assert result.returncode != 0 and "answers for project 'beta'" in result.stderr
    result = _crew(tmp_path, "status", "ghost")
    assert result.returncode != 0 and "'ghost'" in result.stderr


@pytest.mark.parametrize("args,code,text", [
    (["--help"], 0, "multi-agent development crew CLI"),
    (["run", "--help"], 0, "--risk-tier"),
    (["status", "alpha", "--help"], 0, "Show status of PROJECT"),
    (["setup", "alpha"], 1, "git"),
    (["recover", "alpha"], 1, "not found"),
    (["status"], 0, "No projects found"),
    (["teardown"], 2, "Missing argument 'PROJECT'"),
    (["no-such-command"], 2, "No such command"),
])
def test_commands_without_a_server_use_the_launcher_checkout(tmp_path, args, code, text):
    result = _crew(tmp_path, *args)
    assert result.returncode == code, result.stderr
    assert text in result.stdout + result.stderr
    assert "refusing to run" not in result.stderr


def test_override_is_used_as_is(two):
    source = _root(two, "chosen").parent
    for args in (["status", "alpha"], ["status", "ghost"], ["setup", "x"], ["--help"]):
        result = _crew(two, *args, AGENT_CREW_CLI_SRC=str(source))
        assert result.returncode == 0 and "FAKE chosen" in result.stdout
    result = _crew(two, "status", "alpha", AGENT_CREW_CLI_SRC=str(two / "missing"))
    assert result.returncode != 0 and "AGENT_CREW_CLI_SRC" in result.stderr


def test_real_provenance_source_root_is_accepted(tmp_path, serve):
    """The contract is what provenance reports, not a shape invented by these tests."""
    from agent_crew import cli_source, provenance

    port = serve({"project": "alpha", "build": {"source_root": provenance.source_root()}})
    directory = _project(tmp_path, "alpha", port)
    assert cli_source.served_source("alpha", str(directory)) == str(SRC)


@pytest.mark.parametrize("command", [
    ["task", "cancel", "t"], ["run", "job", "--risk-tier", "1"],
    ["triage", "--repo", "org/repo"],
])
def test_mixed_selectors_require_the_same_registered_db(two, command):
    db = two / ".agent_crew/beta/tasks.db"
    alias = two / "alias.db"
    alias.symlink_to(db)
    conflict = _crew(two, *command, "--project", "alpha", "--db", str(alias))
    assert conflict.returncode != 0 and "refusing to run" in conflict.stderr
    assert not list(two.glob("root_*/src/agent_crew/imported"))
    assert not db.exists()
    matching = _crew(two, *command, "--project=beta", f"--db={alias}")
    assert matching.returncode == 0 and "FAKE root_beta" in matching.stdout


@pytest.mark.parametrize("damage", [
    "missing_port", "wrong_port", "missing_state", "missing_both", "wrong_db",
    "wrong_project", "invalid_state", "missing_state_port",
])
def test_project_db_never_becomes_standalone_on_bad_state(two, damage):
    directory = two / ".agent_crew/beta"
    db = directory / "tasks.db"
    state_file = directory / "state.json"
    state = json.loads(state_file.read_text())
    if damage in ("missing_port", "missing_both"):
        (directory / "port").unlink()
    if damage in ("missing_state", "missing_both"):
        state_file.unlink()
    elif damage == "invalid_state":
        state_file.write_text("{")
    else:
        if damage == "wrong_port":
            state["port"] = int((directory.parent / "alpha/port").read_text())
        if damage == "wrong_db":
            state["db"] = str(directory.parent / "alpha/tasks.db")
        if damage == "wrong_project":
            state["project"] = "alpha"
        if damage == "missing_state_port":
            del state["port"]
        state_file.write_text(json.dumps(state))
    result = _crew(two, "task", "cancel", "t", "--db", str(db))
    assert not db.exists()
    assert result.returncode != 0 and "beta" in result.stderr
    assert "refusing to run" in result.stderr and not result.stdout


def test_standalone_db_is_local_only_without_a_project(two):
    db = two / "standalone.db"
    conflict = _crew(two, "claims", "--db", str(db), "--project", "alpha")
    assert conflict.returncode != 0 and "refusing to run" in conflict.stderr
    assert not db.exists()
    standalone = _crew(two, "claims", "--db", str(db))
    assert standalone.returncode == 0, standalone.stderr
    assert db.exists()


@pytest.mark.parametrize("args", [
    ["task", "served-only", "--filter", "alpha", "--project", "beta"],
    ["new-command", "--project=beta", "--format", "alpha"],
    ["intent", "--project", "beta", "served-only"],
    ["roles", "served-only", "--filter", "alpha", "--project=beta"],
    ["run", "--new-option", "alpha", "job", "--project", "beta"],
    ["status", "beta", "--new-option", "alpha"],
])
def test_served_command_does_not_depend_on_launcher_parser(two, args):
    result = _crew(two, *args)
    assert result.returncode == 0 and "FAKE root_beta" in result.stdout, result.stderr


def test_broken_launcher_cli_cannot_prevent_served_import(two):
    result = _crew(two, "status", "alpha", block_cli=True)
    assert result.returncode == 0 and "FAKE root_alpha" in result.stdout, result.stderr


def test_ambiguous_positional_option_value_never_selects_a_build(two):
    result = _crew(two, "status", "--new-option", "alpha", "beta")
    assert result.returncode != 0 and "ambiguous" in result.stderr
    assert not list(two.glob("root_*/src/agent_crew/imported"))


@pytest.mark.parametrize("command", [
    ["task", "cancel", "t"], ["run", "job", "--risk-tier", "1"],
])
def test_real_cli_checks_owning_server_schema_before_open(tmp_path, serve, command):
    from agent_crew.queue import QUEUE_SCHEMA_VERSION

    for name, version in (("alpha", QUEUE_SCHEMA_VERSION), ("beta", QUEUE_SCHEMA_VERSION + 1)):
        port = serve({"project": name, "schema_version": version,
                      "build": {"source_root": str(SRC / "agent_crew")}})
        _project(tmp_path, name, port)
    db = tmp_path / ".agent_crew/beta/tasks.db"
    conflict = _crew(tmp_path, *command, "--project", "alpha", "--db", str(db))
    assert "refusing to run" in conflict.stderr
    assert not db.exists()
    # Beta reports a schema newer than the CLI in its source directory.
    matching = _crew(tmp_path, *command, "--project", "beta", "--db", str(db))
    assert matching.returncode != 0
    assert f"server schema {QUEUE_SCHEMA_VERSION + 1}" in matching.stderr, matching.stderr
    assert not db.exists()


@pytest.mark.parametrize("args", [
    ["--", "status", "beta"],
    ["roles", "--", "show", "beta"],
    ["task", "--", "cancel", "t", "--project", "beta"],
    ["run", "job", "--branch", "--help", "--project", "beta"],
    ["run", "job", "--branch", "--", "--project", "beta"],
    ["status", "--", "beta"],
    ["pause", "--reason", "alpha", "beta"],
    ["provenance", "--json", "--expect", "alpha", "beta"],
    ["run", "--project=beta", "--", "--project=alpha"],
])
def test_argv_boundaries_preserve_project(two, args):
    result = _crew(two, *args)
    assert result.returncode == 0 and "FAKE root_beta" in result.stdout, result.stderr
