"""Pure-logic tests for plantapi: no GPU, no server, no network."""

import pytest

from plantapi import PlantAction, PlantConfig, Segment, run_schedule
from plantapi.plant import MistralRSBackend, _make_backend

CFG = PlantConfig(model_id="org/model", kv_cache="1GiB", max_model_len=2048)


def test_command_build():
    command = MistralRSBackend().command(CFG, 8080)
    assert command[:2] == ["mistralrs", "serve"]
    assert "--max-seqs" in command and "32" in command
    assert command[command.index("-m") + 1] == "org/model"
    assert command[command.index("--port") + 1] == "8080"
    assert command[command.index("--max-model-len") + 1] == "2048"
    assert command[command.index("--kv-cache") + 1] == "1GiB"


def test_command_optional_flags():
    bare = PlantConfig(model_id="org/model")
    command = MistralRSBackend().command(bare, 9000)
    assert "--max-model-len" not in command
    assert "--kv-cache" not in command
    assert "--gpu-memory-utilization" not in command
    uqff = PlantConfig(model_id="org/model", from_uqff="q4k.uqff", gpu_memory_utilization=0.9)
    command = MistralRSBackend().command(uqff, 9000)
    assert command[command.index("--from-uqff") + 1] == "q4k.uqff"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.9"


def test_scheduler_knobs_reported_unapplied():
    action = PlantAction(max_active_seqs=8, spec_tokens=2, power_limit_w=200)
    unapplied = MistralRSBackend().apply_scheduler(CFG, action)
    assert unapplied == {"max_active_seqs": 8, "spec_tokens": 2}


def test_hardware_only_action_applies_cleanly():
    assert MistralRSBackend().apply_scheduler(CFG, PlantAction(power_limit_w=200)) == {}


def test_unknown_engine_rejected():
    with pytest.raises(ValueError, match="unknown engine"):
        _make_backend("tensorrt")


def test_segment_validation():
    idle = [Segment(label="a", duration_s=0.05, mode="open", arrival_rate=0.0)]
    run_schedule("http://127.0.0.1:1", None, idle, drain_s=0.1)  # valid: no requests launched
    with pytest.raises(ValueError, match="positive-duration"):
        run_schedule("http://127.0.0.1:1", None, [Segment(label="a", duration_s=0)])
    with pytest.raises(ValueError, match="unsupported segment mode"):
        run_schedule("http://127.0.0.1:1", None, [Segment(label="a", duration_s=1, mode="idle")])
    with pytest.raises(ValueError, match="concurrency"):
        run_schedule(
            "http://127.0.0.1:1", None, [Segment(label="a", duration_s=1, concurrency=0)]
        )
    with pytest.raises(ValueError, match="arrival rate"):
        run_schedule(
            "http://127.0.0.1:1", None,
            [Segment(label="a", duration_s=1, mode="open", arrival_rate=-1.0)],
        )
