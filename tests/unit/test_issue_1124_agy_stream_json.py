"""#1124: agy progress keeps dispatch alive and nested results retain meaning."""
import asyncio
import json
import sys

import pytest

from agent_crew import server
from agent_crew.failure_kind import classify_provider_record, provider_failure_from_log
from agent_crew.telemetry_response import response_log_telemetry


@pytest.mark.parametrize("agent", ["gemini", "agy"])
@pytest.mark.parametrize("record,kind", [
    ({"status": "ERROR", "num_turns": 0, "error": "invalid model selection: bad"}, "config_error"),
    ({"status": "ERROR", "num_turns": 0}, "agent_failed"),
    ({"status": "ERROR", "error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                 "retryDelay": "30s"}}, "provider_limit"),
    ({"status": "ERROR", "error": "Individual quota reached. Resets in 1h."}, "provider_limit"),
    ({"status": "SUCCESS", "num_turns": 1, "usage": {}}, None),
])
def test_stream_result_matches_json(tmp_path, agent, record, kind):
    event = {"event": "result", "result": record}
    expected = classify_provider_record(agent, record, failed_at=1000)
    assert (expected["kind"] if expected else None) == kind
    assert classify_provider_record(agent, event, failed_at=1000) == expected
    log = tmp_path / "dispatch.log"
    log.write_text("\n".join(map(json.dumps, [
        {"event": "init"}, {"event": "step_update"}, event,
    ])) + "\n")
    assert provider_failure_from_log(str(log), agent=agent, failed_at=1000) == expected


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_agy_envelope_does_not_change_other_providers(agent):
    assert classify_provider_record(agent, {"event": "result", "result": {
        "type": "error", "is_error": True, "code": "INVALID_MODEL",
    }}) is None


@pytest.mark.parametrize("result", [None, [], "error"])
def test_malformed_result_is_ignored(result):
    assert classify_provider_record("gemini", {"event": "result", "result": result}) is None


@pytest.mark.parametrize("agent", ["gemini", "agy"])
def test_stream_result_preserves_usage(agent):
    record = {"status": "SUCCESS", "num_turns": 1, "usageMetadata": {
        "promptTokenCount": 120, "cachedContentTokenCount": 20, "candidatesTokenCount": 15,
    }}
    expected = response_log_telemetry("gemini", json.dumps(record))
    actual = response_log_telemetry(agent, json.dumps({"event": "result", "result": record}))
    assert actual == expected
    assert actual.output_tokens == 15


@pytest.mark.parametrize("active", [True, False])
def test_fake_agy_activity_and_silence(tmp_path, monkeypatch, active):
    monkeypatch.setattr(server, "_HEARTBEAT_INTERVAL_S", 0.02)
    script = tmp_path / "agy"
    script.write_text(
        "import json, time\n"
        + ('print(json.dumps({"event": "init"}), flush=True)\n'
           'for step in range(12):\n'
           '    time.sleep(0.1)\n'
           '    print(json.dumps({"event": "step_update", "step": step}), flush=True)\n'
           'print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1}}), flush=True)\n'
           if active else "time.sleep(5)\n")
    )
    log = tmp_path / "dispatch.log"
    progress = []

    async def run():
        with log.open("wb") as output:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(script), stdout=output, stderr=output,
            )
            try:
                reason, age = await server._wait_for_dispatch_activity(
                    proc, str(log), 0, hard_timeout_s=4, idle_timeout_s=0.5,
                    on_progress=lambda: progress.append(True),
                )
                if active:
                    assert proc.returncode == 0
                return reason, age
            finally:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()

    reason, age = asyncio.run(run())
    assert reason == (None if active else "dispatcher_idle_timeout")
    assert bool(progress) is active
    if active:
        assert json.loads(log.read_text().splitlines()[-1])["result"]["num_turns"] == 1
    else:
        assert age >= 0.5
