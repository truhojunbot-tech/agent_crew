"""Project-specific operating limits are read afresh and fail back to defaults."""
import json

import pytest

from agent_crew.limits import get_limit

NAME = "same_file_lookup_seconds"


@pytest.mark.parametrize("value", [1, 7.5, 30])
def test_reload_and_project_isolation(tmp_path, value):
    other = tmp_path / "other"
    other.mkdir()
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({NAME: value}))
    assert get_limit(tmp_path, NAME) == value
    assert get_limit(other, NAME) == 10
    path.write_text(json.dumps({NAME: 3}))
    assert get_limit(tmp_path, NAME) == 3
    path.unlink()
    assert get_limit(tmp_path, NAME) == 10


@pytest.mark.parametrize("value", [True, False, None, "5", [], {}, float("nan"),
                                   float("inf"), -1, 0.99, 30.01])
def test_bad_value_logs_once(tmp_path, caplog, value):
    (tmp_path / "limits.json").write_text(json.dumps({NAME: value}))
    for _ in range(3):
        assert get_limit(tmp_path, NAME) == 10
    message, = caplog.messages
    assert NAME in message


def test_distinct_file_faults(tmp_path, caplog, monkeypatch):
    path = tmp_path / "limits.json"

    def check():
        for _ in range(2):
            assert get_limit(tmp_path, NAME) == 10

    check()  # missing
    for raw in (b"{", b"[]", b"\xff"):
        path.write_bytes(raw)
        check()

    def denied(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr(type(path), "open", denied)
    check()
    assert len(caplog.messages) == 5
    assert all("limits.json" in msg for msg in caplog.messages)


def test_only_named_limits_are_available(tmp_path, caplog):
    unknown = ["round_cap", "owner_hold", "merge_gate", "review_rule"]
    config = dict.fromkeys(unknown, 1)
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(config))
    assert get_limit(tmp_path, NAME) == 10
    path.write_text(json.dumps({**config, NAME: 6}))
    assert get_limit(tmp_path, NAME) == 6
    for name in unknown:
        assert get_limit(tmp_path, name) is None
        assert sum(name in msg for msg in caplog.messages) == 1
    assert len(caplog.messages) == len(unknown)
