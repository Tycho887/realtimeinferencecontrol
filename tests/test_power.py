import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.power import bin_power, campaign_issues, summarize_power
from plantapi import InferencePlant, PlantConfig
from plantapi import plant as plant_module
from plantapi.collector import _NvmlSampler
from plantapi.plant import MistralRSBackend


def test_server_off_collection_does_not_launch_engine(monkeypatch):
    sampled = threading.Event()
    monkeypatch.setattr(plant_module.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(plant_module.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(plant_module.pynvml, "nvmlDeviceGetHandleByIndex", lambda index: index)
    monkeypatch.setattr(plant_module.pynvml, "nvmlDeviceGetPowerManagementLimitConstraints", lambda _: (0, 1))
    monkeypatch.setattr(plant_module.pynvml, "nvmlDeviceGetTotalEnergyConsumption", lambda _: 1)
    monkeypatch.setattr(plant_module.subprocess, "Popen",
                        lambda *args, **kwargs: pytest.fail("server-off collection launched a process"))

    def sample(_, gpu_id, handle):
        sampled.set()
        return {"source": "nvml", "gpu_id": gpu_id, "power_w": 40.0}

    monkeypatch.setattr(_NvmlSampler, "_sample", sample)
    plant = InferencePlant(PlantConfig(model_id="unused"))
    try:
        plant.set_context(phase="background_pre")
        plant.start_telemetry()
        plant.start_telemetry()
        assert sampled.wait(2)
        assert plant.process is None
    finally:
        plant.close()
    assert any(row["power_w"] == 40.0 and row["phase"] == "background_pre" for row in plant.drain())


def test_local_gguf_command_uses_pinned_files():
    cfg = PlantConfig(
        model_id="display/model", gguf_path=Path("/tmp/model.gguf"),
        tokenizer_path=Path("/tmp/tokenizer.json"),
    )
    command = MistralRSBackend().command(cfg, 8080)
    assert command[command.index("--quantized-file") + 1] == "/tmp/model.gguf"
    assert command[command.index("--tokenizer") + 1] == "/tmp/tokenizer.json"
    assert command[command.index("--format") + 1] == "gguf"
    assert "-m" not in command


def test_power_variance_and_paired_background():
    windows = []
    rows = []
    for phase, mean in (("background_pre", 10.0), ("background_post", 14.0), ("loaded_idle", 20.0)):
        windows.append({"block": 1, "phase": phase, "start_perf": 0.0, "duration_s": 2})
        times = np.arange(-0.125, 2.25, 0.125)
        rows.append(pd.DataFrame({
            "block": 1, "phase": phase, "ts_perf": times, "power_w": mean + 2 * (times - 1),
            "util_gpu_pct": 10.0, "temp_gpu_c": 42.0, "mem_used_mib": 100.0,
        }))
    _, report = summarize_power(pd.concat(rows), windows)
    baseline = report["conditions"]["background"]
    assert baseline["mean_w"] == pytest.approx(12)
    assert baseline["variance_w2"] == pytest.approx(20 / 3)
    assert baseline["valid_bins"] == 4
    paired = report["paired"][0]
    assert paired["baseline_w"] == pytest.approx(12)
    assert paired["drift_w"] == pytest.approx(4)
    assert paired["increments_w"]["loaded_idle"] == pytest.approx(8)


def test_power_requires_brackets_and_small_sample_gaps():
    samples = pd.DataFrame({
        "ts_perf": [0, 0.25, 0.5, 0.75, 1, 1.25, 1.75, 2, 2.25, 2.5],
        "power_w": 15.0,
    })
    bins = bin_power(samples, np.arange(4))
    assert bins["valid"].tolist() == [True, False, False]
    assert bins["power_w"].iloc[0] == 15
    issues = campaign_issues(
        {"background_only": True},
        {"windows": [{"phase": "background_pre", "block": b, "duration_s": 3, "valid_bins": 1}
                     for b in range(1, 4)]},
    )
    assert len(issues) == 3
    assert all("1/3 valid" in issue for issue in issues)
