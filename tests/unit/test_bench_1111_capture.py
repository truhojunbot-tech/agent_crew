"""Backup-only and matched-workload guards of scripts/bench_1111_capture.py (#1111)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_1111_capture.py"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bench_1111_capture", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    live = tmp_path / "memory" / "adr001_memory.db"
    live.parent.mkdir()
    live.write_bytes(b"live")
    monkeypatch.setattr(module, "LIVE_DB", live)

    def forbidden(*a, **kw):
        pytest.fail("a refused benchmark must not start any run")
    monkeypatch.setattr(module.subprocess, "check_output", forbidden)
    monkeypatch.setattr(module, "worker", forbidden)
    monkeypatch.setattr(module, "materialize", forbidden)
    return module


def run(bench, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv])
    return bench.main()


def aliases(bench, tmp_path):
    live = bench.LIVE_DB
    link = tmp_path / "link.db"
    link.symlink_to(live)
    hard = tmp_path / "hard.db"
    os.link(live, hard)
    return [live, link, hard, live.parent / ".." / "memory" / live.name]


def test_canonical_live_is_refused_even_with_alternate_live(bench, tmp_path):
    other = tmp_path / "other.db"
    other.write_bytes(b"other")
    copy = tmp_path / "copy.db"
    copy.write_bytes(b"live")
    for alias in aliases(bench, tmp_path):
        assert bench.is_live(alias, [other])
        assert bench.is_live(alias, [tmp_path / "missing.db"])
    assert bench.is_live(other, [other])
    assert not bench.is_live(copy, [other])


@pytest.mark.parametrize("live_arg", [None, "other.db", "missing.db"])
def test_parent_and_worker_refuse_canonical_live(bench, tmp_path, monkeypatch, live_arg):
    (tmp_path / "other.db").write_bytes(b"other")
    extra = ["--live", str(tmp_path / live_arg)] if live_arg else []
    for alias in aliases(bench, tmp_path):
        with pytest.raises(SystemExit, match="refusing"):
            run(bench, monkeypatch, *extra, "--snapshot", str(alias))
        with pytest.raises(SystemExit, match="refusing"):
            run(bench, monkeypatch, *extra, "--worker", str(tmp_path), str(alias), "q")
    assert bench.LIVE_DB.read_bytes() == b"live"


def test_make_snapshot_never_targets_canonical_live(bench, tmp_path, monkeypatch):
    other = tmp_path / "other.db"
    other.write_bytes(b"other")
    for alias in aliases(bench, tmp_path):
        with pytest.raises(SystemExit, match="refusing"):
            run(bench, monkeypatch, "--live", str(other), "--make-snapshot", str(alias))
    assert bench.LIVE_DB.read_bytes() == b"live"


def test_capture_parity_failure_is_invalid(bench, tmp_path, monkeypatch, capsys):
    snap = tmp_path / "snap.db"
    snap.write_bytes(b"snap")
    monkeypatch.setattr(bench, "materialize", lambda rev, root: (rev, Path(root) / rev))

    def fake(cmd, **kw):
        side = "before" if cmd[cmd.index("--worker") + 1].endswith("base") else "after"
        cpu = {"authority": 1.0, "procedural": 1.0, "ranked_retrieve": 1.0, "total_capture": 3.0}
        return json.dumps({"cpu": cpu, "digest": side, "episodic_status": "AVAILABLE",
                           "episodic_reason": "", "episodic_rows": 1})
    monkeypatch.setattr(bench.subprocess, "check_output", fake)
    with pytest.raises(SystemExit, match="INVALID"):
        run(bench, monkeypatch, "--snapshot", str(snap), "--base", "base", "--head", "head")
    assert "median" not in capsys.readouterr().out
