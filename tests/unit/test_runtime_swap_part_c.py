"""#940 follow-up: explicit T0 actor and untouched CLI source link."""

import pytest

from scripts import runtime_swap
from tests.unit.test_runtime_swap import _ready_go, _swap_fixture
from tests.unit.test_sev0_cea_s4e_wiring import write_key, write_snapshot


def test_go_without_actor_refuses_before_sigterm(tmp_path, monkeypatch):
    swap, _, _, _ = _ready_go(tmp_path, monkeypatch)
    monkeypatch.delenv("AGENT_CREW_SWAP_ACTOR", raising=False)
    signals = []
    monkeypatch.setattr(swap.os, "kill", lambda *_args: signals.append(_args))
    with pytest.raises(SystemExit):
        swap.main(["demo", "a" * 40, "go", "--decision-id", "T0-4E-1"])
    assert signals == []


@pytest.mark.parametrize("step", ["preflight", "post"])
def test_non_go_steps_ignore_free_form_receipt_actor(monkeypatch, step):
    monkeypatch.setenv("AGENT_CREW_SWAP_ACTOR", "hojun@host")
    args = runtime_swap.parse_args(["demo", "a" * 40, step])
    assert args.step == step
    assert args.actor == "hojun@host"


def test_go_rejects_abbreviated_actor_option(monkeypatch):
    monkeypatch.delenv("AGENT_CREW_SWAP_ACTOR", raising=False)
    with pytest.raises(SystemExit) as exc:
        runtime_swap.parse_args(["demo", "a" * 40, "go", "--decision-id", "T0-1",
                                 "--act", "hojun"])
    assert exc.value.code == 2


def test_explicit_actor_reaches_signed_verifier(tmp_path, monkeypatch):
    sha = "a" * 40
    snapshot = write_snapshot(tmp_path, principals=("owner:hojun",),
                              build_commits=(sha,), runtimes=("agent_crew",))
    key = write_key(tmp_path)
    env = {"AGENT_CREW_CEA_MODE": "shadow",
           "AGENT_CREW_CEA_SNAPSHOT_PATH": str(snapshot),
           "AGENT_CREW_CEA_SNAPSHOT_KEY_FILE": str(key)}
    monkeypatch.delenv("AGENT_CREW_SWAP_ACTOR", raising=False)
    runtime_swap.verify_swap_decision("agent_crew", sha, "T0-4E-1", env, "hojun")
    with pytest.raises(RuntimeError, match="T0 decision refused"):
        runtime_swap.verify_swap_decision("agent_crew", sha, "T0-4E-1", env, "other")


def test_go_passes_cli_actor_to_boundary_verifier(tmp_path, monkeypatch):
    swap, _, _, _ = _ready_go(tmp_path, monkeypatch)
    seen = []
    def verify(*args):
        seen.append(args[-1])
        raise RuntimeError("stop at verifier")
    monkeypatch.setattr(swap, "verify_swap_decision", verify)
    with pytest.raises(RuntimeError, match="stop at verifier"):
        swap.main(["demo", "a" * 40, "go", "--decision-id", "T0-4E-1",
                   "--actor", "hojun"])
    assert seen == ["hojun"]


def test_post_leaves_cli_source_link_alone(tmp_path, monkeypatch, capsys):
    """#940: the CLI follows /health, so a verified post never moves cli_src."""
    swap, _, _ = _swap_fixture(tmp_path, monkeypatch)
    original_readlink = swap.os.readlink
    monkeypatch.setattr(swap.os, "readlink", lambda _path: str(tmp_path))
    assert swap.main(["demo", "a" * 40, "preflight"]) == 0
    monkeypatch.setattr(swap.os, "readlink", original_readlink)
    evidence = tmp_path / ".sev0-evidence" / "crew-swap-demo-aaaaaaa"
    (evidence / "counts.pre.json").write_text('[ ["completed", 1] ]')
    (evidence / "pending.pre.json").write_text('[]')
    link = tmp_path / ".agent_crew" / "cli_src"
    old = tmp_path / "old-src"
    old.mkdir()
    link.symlink_to(old)
    assert swap.main(["demo", "a" * 40, "post"]) == 0
    assert link.resolve() == old
    assert "POST_OK" in capsys.readouterr().out
    link.unlink()
    assert swap.main(["demo", "a" * 40, "post"]) == 0
    assert not link.is_symlink()
