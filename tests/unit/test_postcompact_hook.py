"""PostCompact hook for Claude worktrees (Issue #122).

After ``/compact`` Claude Code drops the long task-loop system prompt
that was injected at session start. Without re-injection the agent has
no rule telling it to call `get_next_task` again, so the pull loop
stalls until the operator manually re-prompts.

The fix is a per-worktree ``.claude/settings.local.json`` PostCompact
hook that emits ``additionalContext`` containing the compact restoration
prompt from ``agent_crew.prompts.task_loop.build_task_loop_prompt_compact``.
This file pins the contract:

  - the file gets written when claude's MCP config is set up
  - the hook command uses the same interpreter+PYTHONPATH as the MCP
    config (so it works in the same env)
  - executing the hook command produces well-formed JSON that Claude
    Code can ingest, with ``hookSpecificOutput.additionalContext``
    containing the compact prompt for the right agent/role

For codex and gemini we don't know an equivalent compact-recovery
surface yet — explicitly out of scope for this issue. Tracked as a
follow-up if a new failure mode shows up.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from agent_crew import setup as crew_setup


class TestPostCompactHookFileWritten:
    def test_settings_local_json_created_for_claude(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="claude")
        path = wt / ".claude" / "settings.local.json"
        assert path.exists(), (
            f"expected PostCompact hook at {path}, but it wasn't created"
        )
        config = json.loads(path.read_text())
        assert "hooks" in config
        assert "PostCompact" in config["hooks"]

    def test_postcompact_hook_has_command_entry(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="claude")
        config = json.loads(
            (wt / ".claude" / "settings.local.json").read_text()
        )
        post = config["hooks"]["PostCompact"]
        assert isinstance(post, list) and post, "PostCompact must be a non-empty list"
        # Each block has hooks: [{type: command, command: "...", timeout: N}]
        inner = post[0]["hooks"]
        assert any(h.get("type") == "command" and h.get("command") for h in inner)

    def test_codex_does_not_install_postcompact_hook(self, tmp_path):
        """Codex has no equivalent hook surface — we don't pretend to wire one."""
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="codex")
        # The Claude-specific settings file must not be created for a
        # non-claude worktree — that path belongs to claude only.
        assert not (wt / ".claude" / "settings.local.json").exists()

    def test_gemini_does_not_install_postcompact_hook(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="gemini")
        assert not (wt / ".claude" / "settings.local.json").exists()


class TestPostCompactHookExecutes:
    """Run the hook command end-to-end and parse the JSON it emits."""

    def test_command_prints_well_formed_additional_context(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="claude")
        config = json.loads(
            (wt / ".claude" / "settings.local.json").read_text()
        )
        cmd = config["hooks"]["PostCompact"][0]["hooks"][0]["command"]

        # Run the hook the same way Claude Code would: as a shell command.
        # The command bakes in PYTHONPATH so we don't need to set env here.
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, (
            f"hook command failed: stderr={result.stderr}"
        )
        payload = json.loads(result.stdout)
        # Claude Code's PostCompact hook contract:
        out = payload["hookSpecificOutput"]
        assert out["hookEventName"] == "PostCompact"
        ctx = out["additionalContext"]
        # The compact prompt mentions the loop and the right agent.
        assert "get_next_task" in ctx
        assert "claude" in ctx
        assert "submit_result" in ctx

    def test_command_targets_implementer_role_for_claude(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup.write_mcp_config(str(wt), "/db.db", agent="claude")
        config = json.loads(
            (wt / ".claude" / "settings.local.json").read_text()
        )
        cmd = config["hooks"]["PostCompact"][0]["hooks"][0]["command"]
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=10
        )
        ctx = json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"]
        # role mention — full prompt format is "default role: implementer"
        assert "implementer" in ctx


class TestClaudeWorkerSettingsMerge:
    """Short worker lists and merge semantics in .claude/settings.local.json (#1591)."""

    def test_second_setup_keeps_model_and_other_top_level_keys(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        path = wt / ".claude" / "settings.local.json"

        existing = json.loads(path.read_text(encoding="utf-8"))
        existing["model"] = "claude-opus-4-6"
        existing["customTopLevel"] = {"keep": True}
        existing["deniedMcpServers"] = []
        existing["syncClaudeAiSkills"] = True
        path.write_text(json.dumps(existing), encoding="utf-8")

        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(path.read_text(encoding="utf-8"))

        assert after["model"] == "claude-opus-4-6"
        assert after["customTopLevel"] == {"keep": True}
        assert after["deniedMcpServers"] == []
        assert after["syncClaudeAiSkills"] is True

    def test_existing_skill_overrides_and_enabled_plugins_win_per_name(self, tmp_path):
        wt = tmp_path / "wt"
        settings_dir = wt / ".claude"
        settings_dir.mkdir(parents=True)
        path = settings_dir / "settings.local.json"
        path.write_text(
            json.dumps(
                {
                    "skillOverrides": {
                        "autoplan": "on",
                        "worktree-only-skill": "name-only",
                    },
                    "enabledPlugins": {
                        "ralph-loop@claude-plugins-official": True,
                        "worktree-only-plugin@local": True,
                    },
                }
            ),
            encoding="utf-8",
        )

        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(path.read_text(encoding="utf-8"))

        assert after["skillOverrides"]["autoplan"] == "on"
        assert after["skillOverrides"]["worktree-only-skill"] == "name-only"
        assert after["skillOverrides"]["browse"] == "off"
        assert after["enabledPlugins"]["ralph-loop@claude-plugins-official"] is True
        assert after["enabledPlugins"]["worktree-only-plugin@local"] is True
        assert (
            after["enabledPlugins"]["commit-commands@claude-plugins-official"] is False
        )

    def test_telegram_and_discord_plugins_stay_off_even_if_enabled(self, tmp_path):
        wt = tmp_path / "wt"
        settings_dir = wt / ".claude"
        settings_dir.mkdir(parents=True)
        path = settings_dir / "settings.local.json"
        path.write_text(
            json.dumps(
                {
                    "enabledPlugins": {
                        "telegram@claude-plugins-official": True,
                        "discord@claude-plugins-official": True,
                        "ralph-loop@claude-plugins-official": True,
                    }
                }
            ),
            encoding="utf-8",
        )

        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(path.read_text(encoding="utf-8"))

        assert after["enabledPlugins"]["telegram@claude-plugins-official"] is False
        assert after["enabledPlugins"]["discord@claude-plugins-official"] is False
        assert after["enabledPlugins"]["ralph-loop@claude-plugins-official"] is True

    def test_other_hooks_preserved_and_old_postcompact_replaced(self, tmp_path):
        wt = tmp_path / "wt"
        settings_dir = wt / ".claude"
        settings_dir.mkdir(parents=True)
        path = settings_dir / "settings.local.json"
        pre_tool = [
            {
                "matcher": "Bash",
                "hooks": [{"type": "command", "command": "echo keep-pretool"}],
            }
        ]
        path.write_text(
            json.dumps(
                {
                    "hooks": {
                        "PreToolUse": pre_tool,
                        "PostCompact": [
                            {
                                "matcher": "stale",
                                "hooks": [
                                    {
                                        "type": "command",
                                        "command": "echo stale-postcompact",
                                    }
                                ],
                            }
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )

        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(path.read_text(encoding="utf-8"))

        assert after["hooks"]["PreToolUse"] == pre_tool
        post = after["hooks"]["PostCompact"]
        assert len(post) == 1
        assert "stale-postcompact" not in json.dumps(post)
        assert "build_task_loop_prompt_compact" in post[0]["hooks"][0]["command"]

    def test_context7_not_in_denied_mcp_servers(self, tmp_path):
        wt = tmp_path / "wt"
        wt.mkdir()
        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(
            (wt / ".claude" / "settings.local.json").read_text(encoding="utf-8")
        )

        denied = after["deniedMcpServers"]
        assert isinstance(denied, list) and denied
        names = [entry["serverName"] for entry in denied]
        assert "claude.ai Gmail" in names
        assert not any("context7" in name.lower() for name in names)
        assert after["syncClaudeAiSkills"] is False

    @pytest.mark.parametrize(
        "raw",
        [
            "{not valid json",
            "",
            "[]",
            '"just a string"',
            "123",
            "null",
        ],
    )
    def test_broken_empty_or_non_object_existing_file_does_not_fail(
        self, tmp_path, raw
    ):
        wt = tmp_path / "wt"
        settings_dir = wt / ".claude"
        settings_dir.mkdir(parents=True)
        path = settings_dir / "settings.local.json"
        path.write_text(raw, encoding="utf-8")

        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        after = json.loads(path.read_text(encoding="utf-8"))

        assert isinstance(after, dict)
        assert after["syncClaudeAiSkills"] is False
        assert after["deniedMcpServers"]
        assert after["skillOverrides"]
        assert after["enabledPlugins"]["telegram@claude-plugins-official"] is False
        assert after["enabledPlugins"]["discord@claude-plugins-official"] is False
        assert "PostCompact" in after["hooks"]

    def test_interrupted_write_does_not_leave_half_file(self, tmp_path, monkeypatch):
        wt = tmp_path / "wt"
        settings_dir = wt / ".claude"
        settings_dir.mkdir(parents=True)
        path = settings_dir / "settings.local.json"

        replace_calls: list[tuple[str, str]] = []
        real_replace = os.replace

        def spy_replace(src, dst):
            replace_calls.append((str(src), str(dst)))
            return real_replace(src, dst)

        monkeypatch.setattr(crew_setup.os, "replace", spy_replace)
        crew_setup._write_mcp_config_claude(str(wt), "/db.db")
        assert any(
            dst == str(path)
            and src != str(path)
            and os.path.dirname(src) == str(settings_dir)
            for src, dst in replace_calls
        ), f"expected atomic os.replace in {settings_dir}, saw {replace_calls}"

        sentinel = {"model": "claude-sentinel-before-crash"}
        path.write_text(json.dumps(sentinel), encoding="utf-8")

        real_dump = json.dump
        written_paths: list[str] = []

        def interrupted_dump(obj, fp, *args, **kwargs):
            if os.path.basename(getattr(fp, "name", "")) == ".mcp.json":
                return real_dump(obj, fp, *args, **kwargs)
            written_paths.append(str(fp.name))
            fp.write('{"partial": ')
            fp.flush()
            raise OSError("simulated crash mid-write")

        monkeypatch.setattr(crew_setup.json, "dump", interrupted_dump)
        with pytest.raises(OSError, match="simulated crash mid-write"):
            crew_setup._write_mcp_config_claude(str(wt), "/db.db")

        assert written_paths and written_paths[0] != str(path)
        assert os.path.dirname(written_paths[0]) == str(settings_dir)
        assert json.loads(path.read_text(encoding="utf-8")) == sentinel
        assert [p.name for p in settings_dir.iterdir()] == ["settings.local.json"]

    def test_list_values_come_from_data_file_not_code(self, tmp_path, monkeypatch):
        data_file = Path(crew_setup.__file__).with_name("claude_worker_settings.json")
        assert data_file.is_file(), f"missing data file {data_file}"
        data_defaults = json.loads(data_file.read_text(encoding="utf-8"))
        assert set(data_defaults) == {
            "skillOverrides",
            "deniedMcpServers",
            "syncClaudeAiSkills",
            "enabledPlugins",
        }

        wt_default = tmp_path / "wt_default"
        wt_default.mkdir()
        crew_setup._write_mcp_config_claude(str(wt_default), "/db.db")
        default_cfg = json.loads(
            (wt_default / ".claude" / "settings.local.json").read_text(encoding="utf-8")
        )
        for key in (
            "skillOverrides",
            "deniedMcpServers",
            "syncClaudeAiSkills",
            "enabledPlugins",
        ):
            assert default_cfg[key] == data_defaults[key]

        synthetic = {
            "skillOverrides": {"synthetic-only-skill": "off"},
            "deniedMcpServers": [{"serverName": "synthetic-only-server"}],
            "syncClaudeAiSkills": True,
            "enabledPlugins": {"synthetic-only-plugin@test": False},
        }
        synthetic_path = tmp_path / "synthetic_settings.json"
        synthetic_path.write_text(json.dumps(synthetic), encoding="utf-8")
        monkeypatch.setattr(
            crew_setup, "_CLAUDE_WORKER_SETTINGS_PATH", str(synthetic_path)
        )

        wt_custom = tmp_path / "wt_custom"
        wt_custom.mkdir()
        crew_setup._write_mcp_config_claude(str(wt_custom), "/db.db")
        custom_cfg = json.loads(
            (wt_custom / ".claude" / "settings.local.json").read_text(encoding="utf-8")
        )

        assert custom_cfg["skillOverrides"] == {"synthetic-only-skill": "off"}
        assert custom_cfg["deniedMcpServers"] == [
            {"serverName": "synthetic-only-server"}
        ]
        assert custom_cfg["syncClaudeAiSkills"] is True
        assert custom_cfg["enabledPlugins"] == {
            "synthetic-only-plugin@test": False,
            "telegram@claude-plugins-official": False,
            "discord@claude-plugins-official": False,
        }
