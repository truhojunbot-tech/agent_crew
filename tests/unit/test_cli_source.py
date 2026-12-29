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
        threading.Thread(target=server.serve_forever, daemon=True).start()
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
        {"project": name, "port": port, "repo_path": str(repo) if repo else ""}))
    return directory


def _crew(tmp_path, *args, cwd=None, **extra):
    """Run the launcher the way the host wrapper does, in a fresh interpreter."""
    wrapper = tmp_path / "crew"
    wrapper.write_text(f"import sys\nsys.path.insert(0, {str(SRC)!r})\n"
                       "from agent_crew.cli_source import main; sys.exit(main())\n")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("AGENT_CREW_") and k != "PYTHONPATH"}
    env.update({"HOME": str(tmp_path), **extra})
    # HOME is a temp dir, so point the user site at the real one (click lives there).
    import click
    env["PYTHONPATH"] = str(Path(click.__file__).parents[1])
    return subprocess.run([sys.executable, str(wrapper), *args], cwd=cwd or tmp_path,
                          env=env, capture_output=True, text=True, timeout=60)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def two(tmp_path, serve):
    for name in ("alpha", "beta"):
        port = serve({"project": name,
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
