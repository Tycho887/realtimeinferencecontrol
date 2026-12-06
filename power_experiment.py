"""Collect paired server-off and Llama 3.1 8B inference power measurements."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from analysis.power import write_report
from plantapi import InferencePlant, PlantConfig, PromptFactory, Segment, run_schedule


MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL_CACHE = Path(__file__).resolve().parent / "data" / "models" / "llama-3.1-8b-q4_k_m"
ASSETS = {
    "model.gguf": {
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "revision": "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
        "sha256": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
    },
    "tokenizer.json": {
        "repo": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "file": "tokenizer.json",
        "revision": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        "sha256": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
    },
}
ORDERS = ((1, 2, 4), (2, 4, 1), (4, 1, 2))
BACKGROUND_S = 90
LOADED_IDLE_S = 60
LOAD_S = 45
TRANSIENT_S = 10
SETTLE_S = 30
BOUNDARY_S = 0.25
LAYER_MAPPING = re.compile(r"Layers\s+(\d+)(?:-(\d+))?:\s+(\S+)", re.IGNORECASE)
ALLOCATION_FAILURE = re.compile(
    r"out of memory|insufficient (?:cuda |gpu |device )?memory|"
    r"(?:failed|unable) to allocat|"
    r"cannot allocat|not enough (?:cuda |gpu |device )?memory|"
    r"CUDA_ERROR_OUT_OF_MEMORY|memory pressure prevented forward admission",
    re.IGNORECASE,
)


def validate_assets(directory: Path) -> None:
    for filename, spec in ASSETS.items():
        path = directory / filename
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def verify_cuda(log: Path) -> None:
    mapped = {}
    for first, last, device in LAYER_MAPPING.findall(log.read_text(errors="replace")):
        for layer in range(int(first), int(last or first) + 1):
            mapped[layer] = device.lower()
    if set(mapped) != set(range(32)) or set(mapped.values()) != {"cuda[0]"}:
        raise RuntimeError(f"could not verify all 32 transformer layers on cuda[0], see {log}")


def load_condition(plant: InferencePlant, prompt_factory: PromptFactory, concurrency: int,
                   seconds: int, transient_s: int, seed: int, trial_id: str) -> dict:
    label = f"concurrency_{concurrency}"
    segment = Segment(label, seconds, concurrency=concurrency, prompt_tokens=512, max_tokens=64)
    window, requests, controls = run_schedule(
        plant.url, prompt_factory, [segment], seed=seed, trial_id=trial_id,
        request_timeout_s=30, drain_s=30,
    )
    start = window["start_perf"] + transient_s
    end = window["start_perf"] + seconds
    status = Counter(request.status for request in requests)
    events = []
    for req in requests:
        if req.end_perf > req.start_perf > 0:
            events.extend(((req.start_perf, 1), (req.end_perf, -1)))
    active = peak_active = 0
    for _, change in sorted(events):
        active += change
        peak_active = max(peak_active, active)
    return {
        "start_perf": start, "end_perf": end, "duration_s": seconds - transient_s,
        "admission_start_perf": window["start_perf"], "admission_end_perf": window["end_perf"],
        "drain_end_perf": window["drain_end_perf"],
        "concurrency": concurrency, "seed": seed, "admitted": controls[0]["admitted"],
        "peak_in_flight": peak_active,
        "completed": status["ok"], "cancelled": status["cancelled"], "failed": status["error"],
        "warnings": window["warnings"],
        "completed_in_window": sum(req.status == "ok" and start <= req.end_perf < end for req in requests),
        "successful_with_output": sum(req.status == "ok" and bool(req.completion_tokens) for req in requests),
    }


@contextmanager
def loaded_plant(cfg: PlantConfig) -> Iterator[InferencePlant]:
    with InferencePlant(cfg) as plant:
        verify_cuda(Path(cfg.log_path))
        yield plant


class Campaign:
    def __init__(self, run_dir: Path, seed: int, background_only: bool) -> None:
        self.raw = run_dir / "raw"
        self.raw.mkdir(parents=True, exist_ok=False)
        self.samples: list[dict] = []
        self.diagnostics: list[dict] = []
        self.meta = {
            "run_id": run_dir.name, "started": datetime.now(timezone.utc).isoformat(),
            "status": "collecting", "profile": "power-8b",
            "background_only": background_only, "seed": seed, "windows": [],
            "assets": ASSETS, "launches": [],
        }
        self.save_metadata()

    def save_metadata(self) -> None:
        temp = self.raw / ".meta.json.tmp"
        temp.write_text(json.dumps(self.meta, indent=2, default=str) + "\n", encoding="utf-8")
        temp.replace(self.raw / "meta.json")

    def write_table(self, name: str, rows: list[dict]) -> None:
        if rows:
            temp = self.raw / f".{name}.parquet.tmp"
            pd.DataFrame(rows).to_parquet(temp, index=False)
            temp.replace(self.raw / f"{name}.parquet")

    def record(self, plant: InferencePlant, block: int, phase: str, window: dict) -> None:
        time.sleep(BOUNDARY_S)
        for row in plant.drain(include_diagnostics=True):
            if row.get("trial_id") != f"block_{block}" or row.get("phase") != phase:
                continue
            row["block"] = block
            if row["source"] == "nvml":
                self.samples.append(row)
            elif row["source"] == "collector":
                self.diagnostics.append(row)
        self.write_table("telemetry", self.samples)
        self.write_table("collector", self.diagnostics)
        self.meta["windows"].append({"block": block, "phase": phase, **window})
        self.save_metadata()
        print(f"block {block}: recorded {phase} ({window['duration_s']} scored seconds)", flush=True)

    def measure_idle(self, plant: InferencePlant, block: int, phase: str, seconds: int) -> None:
        plant.drain()
        plant.set_context(trial_id=f"block_{block}", phase=phase)
        time.sleep(BOUNDARY_S)
        start = time.perf_counter()
        time.sleep(seconds)
        self.record(plant, block, phase, {"start_perf": start, "duration_s": seconds,
                                         "end_perf": start + seconds})

    def measure_background(self, cfg: PlantConfig, block: int, phase: str) -> None:
        with closing(InferencePlant(cfg)) as plant:
            if "hardware" not in self.meta:
                self.meta["hardware"] = plant.hardware_info()
            plant.start_telemetry()
            self.measure_idle(plant, block, phase, BACKGROUND_S)

    def record_launch(self, plant: InferencePlant, block: int) -> None:
        self.meta["launches"].append({
            "block": block, "command": plant.command, "config": asdict(plant.cfg),
            "load_seconds": plant.load_seconds,
        })
        self.save_metadata()

    def record_load(self, plant: InferencePlant, factory: PromptFactory, block: int,
                    concurrency: int, seed: int) -> None:
        phase = f"concurrency_{concurrency}"
        trial = f"block_{block}"
        plant.drain()
        plant.set_context(trial_id=trial, phase=phase)
        window = load_condition(plant, factory, concurrency, LOAD_S, TRANSIENT_S, seed, trial)
        self.record(plant, block, phase, window)

    def preflight(self, plant: InferencePlant, factory: PromptFactory, seed: int) -> None:
        print("All 32 transformer layers mapped to CUDA. Running request preflight.", flush=True)
        checks = []
        for concurrency in (1, 4):
            check = load_condition(plant, factory, concurrency, 8, 0, seed + concurrency, "smoke")
            checks.append(check)
            self.meta["preflight"] = checks
            self.save_metadata()
            if (check["peak_in_flight"] != concurrency or check["admitted"] != check["successful_with_output"]
                    or check["warnings"]):
                raise RuntimeError(f"CUDA preflight failed at {concurrency} concurrent requests")
        print("CUDA request preflight passed at 1 and 4 concurrent requests.", flush=True)


def collect_block(campaign: Campaign, cfg: PlantConfig, block: int, order: tuple[int, ...],
                  factory: PromptFactory, seed: int, *, preflight: bool) -> None:
    with loaded_plant(cfg) as plant:
        campaign.record_launch(plant, block)
        if preflight:
            campaign.preflight(plant, factory, seed)
        time.sleep(SETTLE_S)
        campaign.measure_idle(plant, block, "loaded_idle", LOADED_IDLE_S)
        for concurrency in order:
            campaign.record_load(plant, factory, block, concurrency, seed + block * 10 + concurrency)


def run_power_campaign(
    output_root: Path, seed: int, *, background_only: bool = False, assets_dir: Path = MODEL_CACHE,
) -> Path:
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}-power-8b"
    run_dir = output_root / run_id
    cfg = PlantConfig(
        model_id=MODEL_ID, max_seqs=4, max_num_batched_tokens=1024, max_prefill_chunk_tokens=256,
        kv_cache="1GiB", metrics_hz=0, gguf_path=(assets_dir / "model.gguf").resolve(),
        tokenizer_path=(assets_dir / "tokenizer.json").resolve(), startup_timeout_s=180.0,
        extra_args=("--device-layers", "0:32", "--no-ui", "--disable-access-log"),
    )
    seed = seed % 2**31
    campaign = Campaign(run_dir, seed, background_only)
    print(f"starting power campaign -> {run_dir}", flush=True)
    try:
        if background_only:
            for block in range(1, 4):
                campaign.measure_background(cfg, block, "background_pre")
        else:
            # Collect the null reference before any model process is started.
            campaign.measure_background(cfg, 1, "background_pre")
            validate_assets(assets_dir)
            campaign.meta["engine_version"] = subprocess.run(
                [cfg.binary, "--version"], capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
            factory = PromptFactory(str(cfg.tokenizer_path))
            for block, order in enumerate(ORDERS, start=1):
                if block != 1:
                    campaign.measure_background(cfg, block, "background_pre")
                cfg = replace(cfg, log_path=campaign.raw / f"server-block-{block}.log")
                try:
                    collect_block(campaign, cfg, block, order, factory, seed, preflight=block == 1)
                except RuntimeError as exc:
                    started_measurement = any(w["phase"] == "loaded_idle" for w in campaign.meta["windows"])
                    log_path = Path(cfg.log_path)
                    log = log_path.read_text(errors="replace") if log_path.is_file() else ""
                    if block != 1 or started_measurement or not ALLOCATION_FAILURE.search(f"{exc}\n{log}"):
                        raise
                    print("GPU allocation failed. Retrying once with the smaller KV and scheduler budgets.",
                          flush=True)
                    cfg = replace(
                        cfg, kv_cache="512MiB", max_num_batched_tokens=512,
                        max_prefill_chunk_tokens=128,
                        log_path=campaign.raw / "server-block-1-retry.log",
                    )
                    collect_block(campaign, cfg, block, order, factory, seed, preflight=True)
                time.sleep(SETTLE_S)
                campaign.measure_background(cfg, block, "background_post")
    except (Exception, KeyboardInterrupt) as exc:
        campaign.meta["error"] = str(exc) or type(exc).__name__
        print(f"Collection ended early: {exc}", flush=True)
    campaign.meta["finished"] = datetime.now(timezone.utc).isoformat()
    campaign.save_metadata()
    issues = write_report(run_dir)
    campaign.meta["status"] = "partial" if issues else "completed"
    campaign.meta["issues"] = issues
    campaign.save_metadata()
    for issue in issues:
        print(issue, flush=True)
    print(f"power report {campaign.meta['status']} -> {run_dir / 'summary.md'}", flush=True)
    return run_dir
