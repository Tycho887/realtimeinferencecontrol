from __future__ import annotations

import asyncio
import importlib.metadata
import json
import subprocess
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

from .config import EngineConfig, RunConfig, Segment, Trial, env_snapshot
from .design import build_trials
from .metrics import MetricsSampler
from .server import MistralServer
from .store import concat_parquet, write_json, write_rows
from .telemetry import ContextBox, SampleBuffer, make_collectors
from .workload import PromptFactory, RequestResult, WorkloadRunner


PACKAGES = (
    "httpx",
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "statsmodels",
    "tokenizers",
    "nvidia-ml-py",
    "matplotlib",
)


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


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


def _mistralrs_version(binary: str) -> str:
    try:
        proc = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10, check=False)
        return (proc.stdout or proc.stderr).strip()
    except Exception as exc:
        return repr(exc)


def _gpu_state() -> tuple[float | None, float | None]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        parts = [part.strip() for part in proc.stdout.strip().split(",")]
        return float(parts[0]), float(parts[1])
    except Exception:
        return None, None


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _baseline_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nvml = [row for row in rows if row.get("source") == "nvml"]
    powers = [row["power_w"] for row in nvml if row.get("power_w") is not None]
    temps = [row["temp_gpu_c"] for row in nvml if row.get("temp_gpu_c") is not None]
    return {
        "samples": len(nvml),
        "power_mean_w": _mean(powers),
        "power_std_w": float(pd.Series(powers).std(ddof=0)) if len(powers) > 1 else 0.0,
        "temp_mean_c": _mean(temps),
    }


def _wait_for_idle(
    target_power: float | None,
    target_temp: float | None,
    power_tolerance: float,
    temp_tolerance: float,
    timeout_s: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    if timeout_s <= 0 or target_power is None:
        return {"waited_s": 0.0, "timed_out": False, "samples": 0}
    stable = 0
    samples = 0
    while time.perf_counter() - started < timeout_s:
        power, temp = _gpu_state()
        samples += 1
        if power is not None and temp is not None:
            temp_ok = target_temp is None or temp <= target_temp + temp_tolerance
            if abs(power - target_power) <= power_tolerance and temp_ok:
                stable += 1
                if stable >= 3:
                    return {
                        "waited_s": time.perf_counter() - started,
                        "timed_out": False,
                        "samples": samples,
                    }
            else:
                stable = 0
        time.sleep(1.0)
    return {"waited_s": time.perf_counter() - started, "timed_out": True, "samples": samples}


def _request_rows(results: list[RequestResult]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        row = asdict(result)
        row["usage"] = json.dumps(row.get("usage") or {})
        rows.append(row)
    return rows


def _segment_window(label: str, start: float, end: float) -> dict[str, Any]:
    return {"label": label, "start_perf": start, "end_perf": end}


def _run_segment_async(
    url: str,
    model_label: str,
    prompt_factory: PromptFactory,
    segment: Segment,
    trial_id: str,
    phase: str,
    duration_s: float | None,
    seed: int,
) -> list[RequestResult]:
    async def _inner() -> list[RequestResult]:
        runner = WorkloadRunner(url, model_label, prompt_factory, seed=seed)
        try:
            await runner.run_segment(segment, trial_id, phase, duration_s=duration_s)
            return list(runner.results)
        finally:
            await runner.close()

    return asyncio.run(_inner())


def _write_trial(
    trial_dir: Path,
    trial: Trial,
    engine: EngineConfig,
    rows: list[dict[str, Any]],
    requests: list[RequestResult],
    windows: dict[str, Any],
    server: MistralServer,
    trial_error: str = "",
    artifacts: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    telemetry = [row for row in rows if row.get("source") in {"nvml", "nvidia-smi", "meter"}]
    metrics = [row for row in rows if row.get("source") == "metrics"]
    write_rows(trial_dir / "telemetry.parquet", telemetry)
    write_rows(trial_dir / "metrics.parquet", metrics)
    write_rows(trial_dir / "requests.parquet", _request_rows(requests))
    write_rows(trial_dir / "system.parquet", [row for row in rows if row.get("source") == "system"])
    for name, values in (artifacts or {}).items():
        if name == "swarm_results":
            (trial_dir / "swarm_results.jsonl").write_text(
                "".join(json.dumps(row, default=str) + "\n" for row in values))
        else:
            write_rows(trial_dir / f"{name}.parquet", values)
    metadata = {
        "trial": asdict(trial),
        "engine": {
            **asdict(engine),
            "model": asdict(engine.model),
        },
        "windows": windows,
        "server": {
            "url": server.url,
            "command": server.command,
            "load_seconds": server.load_seconds,
            "peak_vram_mib": server.peak_vram_mib,
            "actual_max_model_len": server.actual_max_model_len,
            "context_flag_supported": server.context_flag_supported,
        },
        "requests": len(requests),
        "errors": sorted({result.error for result in requests if result.error}),
        "trial_error": trial_error,
    }
    write_json(trial_dir / "trial.json", metadata)
    return metadata


def run_experiment(cfg: RunConfig, run_id: str | None = None, dry_run: bool = False,
                   max_runtime_minutes: float | None = None, resume: bool = False) -> Path:
    if cfg.design.get("type") == "campaign" and not dry_run:
        from .campaign import run_campaign
        return run_campaign(cfg, run_id=run_id, max_runtime_minutes=max_runtime_minutes, resume=resume)
    if resume:
        raise ValueError("--resume requires a campaign configuration and no --dry-run")
    if max_runtime_minutes is not None and cfg.design.get("type") != "campaign":
        raise ValueError("--max-runtime-minutes requires a campaign configuration")
    trials = build_trials(cfg)
    if dry_run:
        by_engine: dict[str, int] = {}
        for trial in trials:
            by_engine[trial.engine_id] = by_engine.get(trial.engine_id, 0) + 1
        print(f"run: {cfg.name}")
        print(f"models: {', '.join(sorted({trial.model_label for trial in trials}))}")
        print(f"engines: {len(cfg.engines)}")
        for engine in cfg.engines:
            print(
                f"  {engine.engine_id} {engine.model.label} "
                f"max_model_len={engine.max_model_len} max_seqs={engine.max_seqs} "
                f"trials={by_engine.get(engine.engine_id, 0)}"
            )
        print(f"trials: {len(trials)}")
        print(f"output: {cfg.output_root}")
        return cfg.output_root

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = run_id or f"{stamp}-{cfg.name}-{uuid.uuid4().hex[:6]}"
    run_dir = cfg.output_root / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.raw, sort_keys=False), encoding="utf-8")
    run_meta = {
        "run_id": run_id,
        "started": datetime.now(timezone.utc).isoformat(),
        "env": env_snapshot(),
        "packages": _package_versions(),
        "git_commit": _git_commit(),
        "mistralrs": _mistralrs_version(cfg.server.binary),
        "models": {label: asdict(model) for label, model in cfg.models.items()},
        "engines": [
            {**asdict(engine), "model": asdict(engine.model)} for engine in cfg.engines
        ],
        "trials": [asdict(trial) for trial in trials],
    }
    write_json(run_dir / "meta.json", run_meta)
    write_json(run_dir / "run.json", {"status": "running", "trial_status": {}})

    context = ContextBox()
    buffer = SampleBuffer()
    collectors = make_collectors(cfg.telemetry, context, buffer)
    collectors.start()

    trial_meta: list[dict[str, Any]] = []
    status: dict[str, Any] = {"status": "running", "trial_status": {}}
    try:
        for engine in cfg.engines:
            engine_trials = [trial for trial in trials if trial.engine_id == engine.engine_id]
            if not engine_trials:
                continue
            prompt_factory = PromptFactory(engine.model.tokenizer_id)
            server = MistralServer(engine, cfg.server, run_dir / "server.log")
            server.start()
            if collectors.system:
                collectors.system.set_process(server.process.pid)
            metrics_sampler = MetricsSampler(server.url, cfg.metrics.rate_hz, context, buffer)
            metrics_sampler.start()
            context.set(
                trial_id="startup",
                phase="startup",
                engine_id=engine.engine_id,
                model_label=engine.model.label,
            )
            time.sleep(2.0)
            buffer.drain()
            try:
                for trial in engine_trials:
                    trial_dir = raw_dir / trial.trial_id
                    trial_dir.mkdir(parents=True, exist_ok=True)
                    rows: list[dict[str, Any]] = []
                    requests: list[RequestResult] = []
                    windows: dict[str, Any] = {}
                    trial_error = ""
                    artifacts = {}
                    trial_start = time.perf_counter()
                    try:
                        buffer.drain()
                        context.set(
                            trial_id=trial.trial_id,
                            phase="baseline",
                            engine_id=engine.engine_id,
                            model_label=engine.model.label,
                        )
                        baseline_start = time.perf_counter()
                        time.sleep(cfg.protocol.baseline_s)
                        baseline_rows = buffer.drain()
                        rows.extend(baseline_rows)
                        baseline = _baseline_stats(baseline_rows)
                        windows["baseline"] = _segment_window(
                            "baseline", baseline_start, time.perf_counter()
                        )

                        if trial.warmup_s > 0:
                            context.set(
                                trial_id=trial.trial_id,
                                phase="warmup",
                                engine_id=engine.engine_id,
                                model_label=engine.model.label,
                                segment_label=trial.segments[0].label,
                            )
                            warmup_start = time.perf_counter()
                            requests.extend(
                                _run_segment_async(
                                    server.url,
                                    engine.model.label,
                                    prompt_factory,
                                    trial.segments[0],
                                    trial.trial_id,
                                    "warmup",
                                    trial.warmup_s,
                                    cfg.seed,
                                )
                            )
                            windows["warmup"] = _segment_window(
                                "warmup", warmup_start, time.perf_counter()
                            )
                            rows.extend(buffer.drain())

                        context.set(
                            trial_id=trial.trial_id,
                            phase="measure",
                            engine_id=engine.engine_id,
                            model_label=engine.model.label,
                        )
                        async def measure_schedule():
                            runner = WorkloadRunner(server.url, engine.model.label, prompt_factory, cfg.seed)
                            def transition(segment, start):
                                context.set(trial_id=trial.trial_id, phase="measure",
                                    engine_id=engine.engine_id, model_label=engine.model.label,
                                    segment_label=segment.label)
                            try:
                                window = await runner.run_schedule(list(trial.segments), trial.trial_id,
                                    "measure", on_transition=transition)
                                return window, list(runner.results), runner.controls, runner.events
                            finally:
                                await runner.close()
                        window, measured_requests, controls, events = asyncio.run(measure_schedule())
                        windows["measure"] = window
                        requests.extend(measured_requests)
                        artifacts = {"controls": controls, "request_events": events}
                        rows.extend(buffer.drain())

                        context.set(
                            trial_id=trial.trial_id,
                            phase="cooldown",
                            engine_id=engine.engine_id,
                            model_label=engine.model.label,
                        )
                        cooldown_start = time.perf_counter()
                        cooldown = _wait_for_idle(
                            baseline.get("power_mean_w"),
                            baseline.get("temp_mean_c"),
                            cfg.protocol.idle_stable_power_w,
                            cfg.protocol.idle_stable_temp_c,
                            cfg.protocol.cooldown_s,
                        )
                        windows["cooldown"] = {
                            **_segment_window("cooldown", cooldown_start, time.perf_counter()),
                            **cooldown,
                        }
                        rows.extend(buffer.drain())
                        windows["trial"] = _segment_window("trial", trial_start, time.perf_counter())
                        windows["baseline_stats"] = baseline
                        metadata = _write_trial(
                            trial_dir,
                            trial,
                            engine,
                            rows,
                            requests,
                            windows,
                            server,
                            trial_error,
                            artifacts,
                        )
                        metadata["baseline_stats"] = baseline
                        metadata["cooldown"] = cooldown
                        trial_meta.append(metadata)
                        status["trial_status"][trial.trial_id] = "ok"
                    except Exception as exc:
                        trial_error = repr(exc)
                        windows["trial"] = _segment_window("trial", trial_start, time.perf_counter())
                        metadata = _write_trial(
                            trial_dir,
                            trial,
                            engine,
                            rows,
                            requests,
                            windows,
                            server,
                            trial_error,
                            artifacts,
                        )
                        metadata["baseline_stats"] = windows.get("baseline_stats", {})
                        metadata["cooldown"] = windows.get("cooldown", {})
                        trial_meta.append(metadata)
                        status["trial_status"][trial.trial_id] = f"error: {trial_error}"
                    write_json(run_dir / "run.json", status)
            finally:
                metrics_sampler.stop()
                metrics_sampler.join(timeout=5.0)
                server.stop()
                if collectors.system:
                    collectors.system.set_process(None)
                time.sleep(5.0)
        status["status"] = "completed"
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = repr(exc)
        raise
    finally:
        collectors.stop()
        status["finished"] = datetime.now(timezone.utc).isoformat()
        write_json(run_dir / "run.json", status)
        _flush_run(run_dir, raw_dir, trial_meta, collectors.errors)
    return run_dir


def _flush_run(
    run_dir: Path,
    raw_dir: Path,
    trial_meta: list[dict[str, Any]],
    collector_errors: dict[str, str],
) -> None:
    dirs = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    concat_parquet([path / "telemetry.parquet" for path in dirs], run_dir / "telemetry.parquet")
    concat_parquet([path / "metrics.parquet" for path in dirs], run_dir / "metrics.parquet")
    concat_parquet([path / "requests.parquet" for path in dirs], run_dir / "requests.parquet")
    for name in ("system", "controls", "request_events"):
        paths = [path / f"{name}.parquet" for path in dirs if (path / f"{name}.parquet").exists()]
        if paths:
            concat_parquet(paths, run_dir / f"{name}.parquet")
    if trial_meta:
        frame = pd.DataFrame(
            [
                {
                    "trial_id": item["trial"]["trial_id"],
                    "engine_id": item["trial"]["engine_id"],
                    "model_label": item["trial"]["model_label"],
                    "rep": item["trial"]["rep"],
                    **item["trial"].get("factors", {}),
                    "baseline_power_w": item.get("baseline_stats", {}).get("power_mean_w"),
                    "baseline_temp_c": item.get("baseline_stats", {}).get("temp_mean_c"),
                    "requests": item.get("requests", 0),
                    "cooldown_timed_out": item.get("cooldown", {}).get("timed_out"),
                    "trial_error": item.get("trial_error", ""),
                }
                for item in trial_meta
            ]
        )
        frame.to_parquet(run_dir / "trials.parquet", index=False)
    write_json(run_dir / "collector_errors.json", collector_errors)
