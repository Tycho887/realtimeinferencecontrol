"""Run inference-control experiments against a plant and save parquet.

Run the default schedules, the arrival-rate identification profile, or the 8B power campaign.
All engine interaction and telemetry goes through `plantapi.InferencePlant`;
this file only defines workloads, the trial protocol, and where data lands.

Output layout per run directory under OUTPUT_ROOT:
  telemetry.parquet   NVML rows (per GPU, ~telemetry_hz)
  metrics.parquet     engine /metrics rows
  requests.parquet    one row per request with TTFT/ITL/throughput
  controls.parquet    one row per segment transition
  collector.parquet   sampling failures and timing gaps, when present
  meta.json           config, environment, per-trial windows and status
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import shutil
import statistics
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
from plantapi.workload import cached_model_snapshot

# ---------------- configuration ----------------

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
ARRIVAL_RATES = (2, 4, 8, 12)
ARRIVAL_DWELLS = (5, 10, 15, 20)
ARRIVAL_SPLITS = ("train",) * 4 + ("selection",) * 2 + ("test",) * 2
RUN_TABLES = {"nvml": "telemetry", "metrics": "metrics", "collector": "collector"}


def arrival_segment(label: str, rate: float, duration: float) -> Segment:
    return Segment(label, duration, mode="open", arrival_rate=rate, prompt_tokens=512, max_tokens=64)


def arrival_schedule(seed: int) -> list[Segment]:
    rng = random.Random(seed)
    blocks = list(product(ARRIVAL_RATES, ARRIVAL_DWELLS))
    while True:
        rng.shuffle(blocks)
        if all(a[0] != b[0] for a, b in zip(blocks, blocks[1:])):
            return [arrival_segment(f"block_{i:02d}", rate, dwell)
                    for i, (rate, dwell) in enumerate(blocks, start=1)]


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
        return {"waited_s": 0.0, "timed_out": False, "skipped": True}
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


def _write_outputs(run_dir: Path, store: dict[str, list[dict[str, Any]]]) -> None:
    for name, rows in store.items():
        if rows:
            temp = run_dir / f".{name}.parquet.tmp"
            pd.DataFrame(rows).to_parquet(temp, index=False)
            temp.replace(run_dir / f"{name}.parquet")


def _command_output(*command: str) -> str:
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in ("httpx", "numpy", "pandas", "pyarrow", "tokenizers", "nvidia-ml-py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def _store_samples(plant: InferencePlant, store: dict[str, list[dict[str, Any]]]) -> list[dict]:
    rows = plant.drain(include_diagnostics=True)
    for row in rows:
        store[RUN_TABLES[row["source"]]].append(row)
    return rows


def run_trial(
    plant: InferencePlant,
    prompt_factory: PromptFactory,
    run_dir: Path,
    experiment: str,
    trial_label: str,
    segments: list[Segment],
    rep: int,
    store: dict[str, list[dict[str, Any]]],
    *,
    protocol: dict[str, Any] = PROTOCOL,
    seed: int = SEED,
    warmup: Segment | None = None,
) -> dict[str, Any]:
    trial_id = f"{experiment}/{trial_label}/r{rep}"
    windows: dict[str, Any] = {}
    status = "ok"
    request_statuses: dict[str, int] = {}
    trial_start = time.perf_counter()
    try:
        plant.drain()
        plant.set_context(trial_id=trial_id, phase="baseline", segment_label="")
        baseline_start = time.perf_counter()
        time.sleep(protocol["baseline_s"])
        baseline_rows = [row for row in _store_samples(plant, store)
                         if row["trial_id"] == trial_id and row["phase"] == "baseline"]
        powers = [r["power_w"] for r in baseline_rows if r["source"] == "nvml"
                  and math.isfinite(r.get("power_w", math.nan))]
        utilities = [r["util_gpu_pct"] for r in baseline_rows if r["source"] == "nvml"
                     and math.isfinite(r.get("util_gpu_pct", math.nan))]
        baseline_power = statistics.mean(powers) if powers else None
        windows["baseline"] = {"start_perf": baseline_start, "end_perf": time.perf_counter(),
                               "power_mean_w": baseline_power,
                               "power_std_w": statistics.pstdev(powers) if powers else None,
                               "util_gpu_mean_pct": statistics.mean(utilities) if utilities else None,
                               "samples": len(powers)}

        if protocol["warmup_s"] > 0:
            warmup_segment = replace(warmup or segments[0], duration_s=protocol["warmup_s"])
            plant.set_context(trial_id=trial_id, phase="warmup", segment_label=warmup_segment.label)
            warmup_window, warmup_requests, warmup_controls = run_schedule(
                plant.url, prompt_factory, [warmup_segment],
                seed=seed if warmup is None else seed + 1, trial_id=trial_id, phase="warmup",
            )
            windows["warmup"] = warmup_window
            if warmup is not None:
                store["requests"].extend(asdict(r) for r in warmup_requests)
                store["controls"].extend(warmup_controls)
            _store_samples(plant, store)

        plant.set_context(trial_id=trial_id, phase="measure", segment_label=segments[0].label)

        def on_transition(segment: Segment, _ts: float) -> None:
            plant.set_context(trial_id=trial_id, phase="measure", segment_label=segment.label)

        window, requests, controls = run_schedule(
            plant.url, prompt_factory, segments,
            seed=seed, trial_id=trial_id, phase="measure", on_transition=on_transition,
        )
        windows["measure"] = window
        store["requests"].extend(asdict(r) for r in requests)
        store["controls"].extend(controls)
        for request in requests:
            request_statuses[request.status] = request_statuses.get(request.status, 0) + 1

        plant.set_context(trial_id=trial_id, phase="cooldown", segment_label="")
        cooldown_start = time.perf_counter()
        cooldown = _wait_for_idle(
            plant, baseline_power, protocol["idle_stable_power_w"], protocol["cooldown_s"]
        )
        windows["cooldown"] = {"start_perf": cooldown_start, "end_perf": time.perf_counter(), **cooldown}
    except Exception as exc:
        status = f"error: {exc!r}"
    finally:
        _store_samples(plant, store)
    windows["trial"] = {"start_perf": trial_start, "end_perf": time.perf_counter()}
    _write_outputs(run_dir, store)
    return {"trial_id": trial_id, "status": status, "windows": windows,
            "seed": seed, "request_statuses": request_statuses}


def _save_meta(run_dir: Path, meta: dict[str, Any]) -> None:
    temp = run_dir / ".meta.json.tmp"
    temp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    temp.replace(run_dir / "meta.json")


def main(
    profile: str = "default", seed: int = SEED, output_root: Path = OUTPUT_ROOT,
    *, smoke: bool = False, background_only: bool = False,
) -> Path:
    if profile == "power-8b" and not smoke:
        from power_experiment import run_power_campaign

        return run_power_campaign(output_root, seed, background_only=background_only)
    if background_only:
        raise ValueError("background-only collection requires the power-8b profile")
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg = replace(PLANT_CONFIG, log_path=run_dir / "server.log")
    protocol = dict(PROTOCOL)
    splits: dict[str, str] = {}
    model_revision = None
    warmup = None
    if profile == "arrival-rate":
        snapshot = cached_model_snapshot(cfg.model_id)
        if snapshot is None:
            raise FileNotFoundError(f"cache the model and tokenizer for {cfg.model_id} first")
        model_revision = snapshot.name
        cfg = replace(cfg, model_id=str(snapshot), max_seqs=8, startup_timeout_s=120,
                      extra_args=(*cfg.extra_args, "--dtype", "bf16"))
        protocol.update(warmup_s=15.0, baseline_s=10.0, repeats=len(ARRIVAL_SPLITS))
        warmup = arrival_segment("warmup", 2, protocol["warmup_s"])
        jobs = []
        for rep, split in enumerate(ARRIVAL_SPLITS, start=1):
            label = f"trial_{rep:02d}"
            trial_seed = (seed % 2**31) + 100_000 * rep
            segments = arrival_schedule(trial_seed)
            jobs.append((profile, label, segments, rep, trial_seed))
            splits[f"{profile}/{label}/r{rep}"] = split
        if smoke:
            protocol.update(baseline_s=3.0, warmup_s=3.0, cooldown_s=5.0, repeats=1)
            jobs = [(profile, "smoke", [arrival_segment("low", 2, 5), arrival_segment("high", 12, 8)],
                     1, seed % 2**31)]
            splits = {}
    else:
        if profile != "default" or smoke:
            raise ValueError("use --smoke with the arrival-rate profile")
        jobs = [(name, label, segments, rep, seed)
                for name in RUN for rep in range(1, protocol["repeats"] + 1)
                for label, segments in EXPERIMENTS[name]()]

    meta: dict[str, Any] = {
        "run_id": run_id,
        "started": datetime.now(timezone.utc).isoformat(),
        "status": "starting",
        "profile": profile,
        "smoke": smoke,
        "plant_config": asdict(cfg),
        "model_id": PLANT_CONFIG.model_id,
        "model_revision": model_revision,
        "engine_version": _command_output(cfg.binary, "--version"),
        "protocol": protocol,
        "seed": seed,
        "experiments": list(dict.fromkeys(job[0] for job in jobs)),
        "git_commit": _command_output("git", "rev-parse", "HEAD"),
        "git_status": _command_output("git", "status", "--porcelain"),
        "packages": _package_versions(),
        "split": splits,
        "trials": [],
    }
    store: dict[str, list[dict[str, Any]]] = {
        name: [] for name in (*RUN_TABLES.values(), "requests", "controls")
    }
    _save_meta(run_dir, meta)
    print(f"starting {profile} run -> {run_dir}", flush=True)
    try:
        if profile == "arrival-rate":
            root = Path(__file__).resolve().parent
            for relative in (Path("experiment.py"), Path("analysis/arimax.py"),
                             *(path.relative_to(root) for path in (root / "src/plantapi").glob("*.py"))):
                target = run_dir / "source" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / relative, target)
        with InferencePlant(cfg) as plant:
            prompt_factory = PromptFactory(cfg.model_id)
            meta.update(status="collecting", hardware=plant.hardware_info(), command=plant.command)
            _save_meta(run_dir, meta)
            print(f"plant ready at {plant.url} (loaded in {plant.load_seconds:.1f}s)", flush=True)
            for name, label, segments, rep, trial_seed in jobs:
                info = run_trial(plant, prompt_factory, run_dir, name, label, segments, rep, store,
                                 protocol=protocol, seed=trial_seed, warmup=warmup)
                meta["trials"].append(info)
                _save_meta(run_dir, meta)
                print(f"  {info['trial_id']}: {info['status']}", flush=True)
            if any(info["status"] != "ok" for info in meta["trials"]):
                raise RuntimeError(f"one or more trials failed in {run_dir}")
            if smoke:
                if not all(info["request_statuses"].get("ok", 0) > 0
                           and set(info["request_statuses"]) == {"ok"} for info in meta["trials"]):
                    raise RuntimeError("smoke test did not complete all admitted requests")
                power = [r.get("power_w", math.nan) for r in store["telemetry"]
                         if r["phase"] == "measure"]
                if not any(math.isfinite(value) and value > 0 for value in power) or not store["metrics"]:
                    raise RuntimeError("smoke test requires NVML power and engine metrics")
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["finished"] = datetime.now(timezone.utc).isoformat()
        _save_meta(run_dir, meta)
    print(f"run complete: {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("default", "arrival-rate", "power-8b"), default="default")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--smoke", action="store_true", help="short preflight for the arrival-rate profile")
    parser.add_argument("--background-only", action="store_true",
                        help="collect only server-off power for the power-8b profile")
    args = parser.parse_args()
    if args.smoke and args.profile != "arrival-rate":
        parser.error("--smoke requires --profile arrival-rate")
    if args.background_only and args.profile != "power-8b":
        parser.error("--background-only requires --profile power-8b")
    run_dir = main(args.profile, args.seed, args.output_root,
                   smoke=args.smoke, background_only=args.background_only)
    if args.profile == "power-8b" and json.loads((run_dir / "raw" / "meta.json").read_text())["status"] != "completed":
        raise SystemExit(1)
