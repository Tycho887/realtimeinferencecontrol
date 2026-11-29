"""Run inference-control experiments against a plant and save parquet.

No CLI: edit the configuration below and run `uv run python experiment.py`.
All engine interaction and telemetry goes through `plantapi.InferencePlant`;
this file only defines workloads, the trial protocol, and where data lands.

Output layout per run directory under OUTPUT_ROOT:
  telemetry.parquet   NVML rows (per GPU, ~telemetry_hz)
  metrics.parquet     engine /metrics rows
  requests.parquet    one row per request with TTFT/ITL/throughput
  controls.parquet    one row per segment transition
  meta.json           config, environment, per-trial windows and status
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from plantapi import InferencePlant, PlantConfig, PromptFactory, Segment, run_schedule

# ---------------- configuration (edit me; there is no CLI) ----------------

PLANT_CONFIG = PlantConfig(
    model_id="unsloth/Qwen2.5-0.5B-Instruct",
    max_seqs=32,
    max_num_batched_tokens=4096,
    kv_cache="1GiB",
)
OUTPUT_ROOT = Path(__file__).resolve().parent / "data" / "runs"
SEED = 13
PROTOCOL = {
    "warmup_s": 5.0,
    "baseline_s": 5.0,
    "cooldown_s": 60.0,
    "idle_stable_power_w": 2.0,
    "idle_stable_temp_c": 1.0,
    "repeats": 1,
}

# Which experiments to run, in order. Each maps to a function returning a list
# of (trial_label, segments) schedules.
RUN = ["step_response", "steady_state"]


def step_response_schedules() -> list[tuple[str, list[Segment]]]:
    levels = (2.0, 8.0, 2.0, 16.0, 2.0)
    segments = [
        Segment(
            label=f"rate_{rate:g}",
            duration_s=20.0,
            mode="open",
            arrival_rate=rate,
            prompt_tokens=512,
            max_tokens=32,
        )
        for rate in levels
    ]
    return [("step_response", segments)]


def steady_state_schedules() -> list[tuple[str, list[Segment]]]:
    schedules = []
    for concurrency, prompt_tokens, max_tokens in product((1, 4, 16), (128, 2048), (64, 256)):
        label = f"c{concurrency}_p{prompt_tokens}_o{max_tokens}"
        segment = Segment(
            label=label,
            duration_s=60.0,
            mode="closed",
            concurrency=concurrency,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
        )
        schedules.append((label, [segment]))
    return schedules


EXPERIMENTS = {
    "step_response": step_response_schedules,
    "steady_state": steady_state_schedules,
}

# ---------------- trial protocol ----------------


def _wait_for_idle(
    plant: InferencePlant,
    baseline_power_w: float | None,
    tolerance_w: float,
    timeout_s: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    if timeout_s <= 0 or baseline_power_w is None:
        return {"waited_s": 0.0, "timed_out": False}
    stable = 0
    while time.perf_counter() - started < timeout_s:
        power = plant.measure().gpu_power_inst_w
        if abs(power - baseline_power_w) <= tolerance_w:
            stable += 1
            if stable >= 3:
                return {"waited_s": time.perf_counter() - started, "timed_out": False}
        else:
            stable = 0
        time.sleep(1.0)
    return {"waited_s": time.perf_counter() - started, "timed_out": True}


def _write_outputs(
    run_dir: Path,
    telemetry: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    controls: list[dict[str, Any]],
) -> None:
    for name, rows in (
        ("telemetry", telemetry),
        ("metrics", metrics),
        ("requests", requests),
        ("controls", controls),
    ):
        if rows:
            pd.DataFrame(rows).to_parquet(run_dir / f"{name}.parquet", index=False)


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in ("httpx", "numpy", "pandas", "pyarrow", "tokenizers", "nvidia-ml-py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def run_trial(
    plant: InferencePlant,
    prompt_factory: PromptFactory,
    run_dir: Path,
    experiment: str,
    trial_label: str,
    segments: list[Segment],
    rep: int,
    store: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    trial_id = f"{experiment}/{trial_label}/r{rep}"
    windows: dict[str, Any] = {}
    status = "ok"
    trial_start = time.perf_counter()
    try:
        plant.drain()
        plant.set_context(trial_id=trial_id, phase="baseline", segment_label="")
        baseline_start = time.perf_counter()
        time.sleep(PROTOCOL["baseline_s"])
        baseline_rows = plant.drain()
        store["telemetry"].extend(r for r in baseline_rows if r["source"] == "nvml")
        store["metrics"].extend(r for r in baseline_rows if r["source"] == "metrics")
        powers = [r["power_w"] for r in baseline_rows if r["source"] == "nvml" and r.get("power_w")]
        baseline_power = sum(powers) / len(powers) if powers else None
        windows["baseline"] = {"start_perf": baseline_start, "end_perf": time.perf_counter(),
                               "power_mean_w": baseline_power}

        if PROTOCOL["warmup_s"] > 0:
            plant.set_context(trial_id=trial_id, phase="warmup", segment_label=segments[0].label)
            warmup_start = time.perf_counter()
            warmup_segment = replace(segments[0], duration_s=PROTOCOL["warmup_s"])
            run_schedule(
                plant.url, prompt_factory, [warmup_segment],
                seed=SEED, trial_id=trial_id, phase="warmup",
            )
            windows["warmup"] = {"start_perf": warmup_start, "end_perf": time.perf_counter()}
            for row in plant.drain():
                store["telemetry" if row["source"] == "nvml" else "metrics"].append(row)

        plant.set_context(trial_id=trial_id, phase="measure", segment_label=segments[0].label)

        def on_transition(segment: Segment, _ts: float) -> None:
            plant.set_context(trial_id=trial_id, phase="measure", segment_label=segment.label)

        window, requests, controls = run_schedule(
            plant.url, prompt_factory, segments,
            seed=SEED, trial_id=trial_id, phase="measure", on_transition=on_transition,
        )
        windows["measure"] = window
        store["requests"].extend(asdict(r) for r in requests)
        store["controls"].extend(controls)
        for row in plant.drain():
            store["telemetry" if row["source"] == "nvml" else "metrics"].append(row)

        plant.set_context(trial_id=trial_id, phase="cooldown", segment_label="")
        cooldown_start = time.perf_counter()
        cooldown = _wait_for_idle(
            plant, baseline_power, PROTOCOL["idle_stable_power_w"], PROTOCOL["cooldown_s"]
        )
        windows["cooldown"] = {"start_perf": cooldown_start, "end_perf": time.perf_counter(), **cooldown}
        for row in plant.drain():
            store["telemetry" if row["source"] == "nvml" else "metrics"].append(row)
    except Exception as exc:
        status = f"error: {exc!r}"
    windows["trial"] = {"start_perf": trial_start, "end_perf": time.perf_counter()}
    _write_outputs(run_dir, store["telemetry"], store["metrics"], store["requests"], store["controls"])
    return {"trial_id": trial_id, "status": status, "windows": windows}


def main() -> Path:
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = replace(PLANT_CONFIG, log_path=run_dir / "server.log")
    meta: dict[str, Any] = {
        "run_id": run_id,
        "started": datetime.now(timezone.utc).isoformat(),
        "plant_config": asdict(cfg),
        "protocol": PROTOCOL,
        "seed": SEED,
        "experiments": RUN,
        "git_commit": _git_commit(),
        "packages": _package_versions(),
        "trials": [],
    }
    store: dict[str, list[dict[str, Any]]] = {
        "telemetry": [], "metrics": [], "requests": [], "controls": []
    }
    with InferencePlant(cfg) as plant:
        prompt_factory = PromptFactory(cfg.model_id)
        print(f"plant ready at {plant.url} (loaded in {plant.load_seconds:.1f}s) -> {run_dir}")
        for experiment in RUN:
            schedules = EXPERIMENTS[experiment]()
            for rep in range(1, PROTOCOL["repeats"] + 1):
                for label, segments in schedules:
                    info = run_trial(
                        plant, prompt_factory, run_dir, experiment, label, segments, rep, store
                    )
                    meta["trials"].append(info)
                    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
                    print(f"  {info['trial_id']}: {info['status']}")
    print(f"run complete: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
