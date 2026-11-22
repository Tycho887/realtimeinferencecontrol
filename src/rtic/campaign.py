"""Bounded campaigns with live admission signals and scored agent workloads."""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import math
import subprocess
import shutil
import os
import signal
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .aggregate import aggregate_run
from .config import RunConfig, env_snapshot
from .cache import cached_snapshot
from .design import build_trials
from .metrics import MetricsSampler
from .runner import (_baseline_stats, _flush_run, _git_commit, _mistralrs_version,
                     _package_versions, _wait_for_idle, _write_trial)
from .server import MistralServer
from .store import write_json, read_json, trial_dirs
from .swarm import incident_reports, run_swarm
from .telemetry import ContextBox, SampleBuffer, make_collectors
from .workload import PromptFactory, WorkloadRunner


def source_manifest() -> dict:
    root = Path(__file__).resolve().parents[2]
    paths = list((root / "src/rtic").glob("*.py")) + list((root / "configs").glob("*.yaml"))
    paths += [root / "pyproject.toml", root / "uv.lock"]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    return {"git_commit": _git_commit(), "git_dirty": bool(dirty.stdout), "source_sha256": hashes}


def trial_outcome(trial: dict, windows: dict, error: str = "") -> str:
    if error:
        return "error: " + error
    measure = windows.get("measure")
    if not measure:
        return "deadline_before_measurement"
    if trial.get("factors", {}).get("kind") == "swarm":
        summary = measure.get("swarm", {})
        if summary.get("complete"):
            return "ok"
        return "partial_swarm_timeout" if summary.get("timed_out") else "incomplete_swarm"
    expected = trial.get("segments", [])
    actual = measure.get("segments", [])
    expected_seconds = sum(s["duration_s"] for s in expected)
    actual_seconds = sum(s["end_perf"] - s["start_perf"] for s in actual)
    if len(actual) < len(expected) or actual_seconds < expected_seconds - .1:
        return "partial_control_schedule"
    return "ok"


def finalize_saved_status(run_dir: str | Path) -> dict:
    """Classify completed and partial work from persisted windows, not trial starts."""
    run_dir = Path(run_dir)
    status, meta = read_json(run_dir / "run.json"), read_json(run_dir / "meta.json")
    outcomes = {}
    for directory in trial_dirs(run_dir / "raw"):
        info = read_json(directory / "trial.json")
        outcomes[info["trial"]["trial_id"]] = trial_outcome(info["trial"], info.get("windows", {}), info.get("trial_error", ""))
    skipped = [t["trial_id"] for t in meta["trials"] if t["trial_id"] not in outcomes]
    partial = [tid for tid, outcome in outcomes.items() if outcome.startswith("partial_") or outcome == "deadline_before_measurement"]
    finished = datetime.fromisoformat(status["finished"]).timestamp() if status.get("finished") else time.time()
    budget_reached = finished >= status.get("deadline_unix", float("inf"))
    if status.get("status") not in {"failed", "interrupted"}:
        if (skipped or partial) and (budget_reached or status.get("status") == "budget_exhausted"):
            status["status"] = "budget_exhausted"
        elif skipped or any(value != "ok" for value in outcomes.values()):
            status["status"] = "completed_with_errors"
        else:
            status["status"] = "completed"
    status.update(trial_status=outcomes, skipped_trials=skipped, partial_trials=partial,
                  completed_trials=sum(value == "ok" for value in outcomes.values()), budget_reached=budget_reached)
    write_json(run_dir / "run.json", status)
    return status


def recorded_active_minutes(run_dir: Path, meta: dict, status: dict) -> float:
    start = status.get("session_started_unix", meta["clock_anchor"]["ts_unix"])
    previous = float(status.get("active_minutes_before_session", 0))
    latest = start
    for path in (run_dir / "raw").glob("*/request_events.jsonl"):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 8192))
            lines = stream.read().splitlines()
        for line in reversed(lines):
            try:
                latest = max(latest, float(json.loads(line).get("ts_unix", start)))
                break
            except (ValueError, TypeError):
                continue
    return max(float(status.get("elapsed_minutes", 0)), previous + max(0, latest - start) / 60)


def campaign_process_running(pid: int | None, run_id: str) -> bool:
    if not pid:
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    is_rtic = any(Path(part.decode(errors="ignore")).name == "rtic" for part in command)
    return is_rtic and b"run" in command and run_id.encode() in command


def run_campaign(cfg: RunConfig, run_id: str | None = None,
                 max_runtime_minutes: float | None = None, resume: bool = False) -> Path:
    if resume and not run_id:
        raise ValueError("resuming requires an explicit run_id")
    budget = max_runtime_minutes if max_runtime_minutes is not None else float(cfg.design.get("max_runtime_minutes", 90))
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("max_runtime_minutes must be positive and finite")
    started = time.perf_counter()
    session_perf = started
    started_unix = time.time()
    deadline = started + budget * 60
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = run_id or f"{stamp}-{cfg.name}-{uuid.uuid4().hex[:6]}"
    run_dir = cfg.output_root / run_id
    if run_dir.exists() and not resume:
        raise ValueError(f"run directory already exists: {run_dir}")
    if resume and not (run_dir / "meta.json").exists():
        raise ValueError(f"no checkpointed campaign at {run_dir}")
    prior_meta = read_json(run_dir / "meta.json") if resume else None
    prior_status = read_json(run_dir / "run.json") if resume else None
    if resume and prior_status.get("status") == "running":
        pid = prior_status.get("pid", prior_meta.get("env", {}).get("pid"))
        if campaign_process_running(pid, run_id):
            raise ValueError(f"campaign process {pid} is still running; stop it before resuming")
    all_trials = build_trials(cfg)
    if resume:
        expected = json.loads(json.dumps([asdict(t) for t in all_trials]))
        if expected != prior_meta["trials"]:
            raise ValueError("resume configuration changes the recorded trial plan")
        expected_engines = json.loads(json.dumps([asdict(e) for e in cfg.engines]))
        recorded_engines = [{k: v for k, v in e.items() if k != "resolved_snapshot"} for e in prior_meta["engines"]]
        if expected_engines != recorded_engines:
            raise ValueError("resume configuration changes recorded engine/model settings")
        active = recorded_active_minutes(run_dir, prior_meta, prior_status)
        if active >= budget:
            raise ValueError("the campaign has exhausted its active runtime budget")
        started -= active * 60
        deadline -= active * 60
        archive = run_dir / "interrupted"
        for directory in list((run_dir / "raw").iterdir()):
            info = read_json(directory / "trial.json") if (directory / "trial.json").exists() else None
            if info is None or trial_outcome(info["trial"], info.get("windows", {}), info.get("trial_error", "")) != "ok":
                archive.mkdir(exist_ok=True)
                directory.rename(archive / f"{directory.name}-{uuid.uuid4().hex[:6]}")
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=resume)
    resolved_config = dict(cfg.raw)
    resolved_config["design"] = {**cfg.design, "max_runtime_minutes": budget}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved_config, sort_keys=False))
    complete_ids = {p.parent.name for p in raw.glob("*/trial.json")}
    trials = [t for t in all_trials if t.trial_id not in complete_ids]
    reports = incident_reports(int(cfg.design.get("task_count", 64)), cfg.seed)
    write_json(run_dir / "swarm_tasks.json", reports)
    context, buffer = ContextBox(), SampleBuffer()
    collectors = make_collectors(cfg.telemetry, context, buffer)
    meta = {"run_id": run_id, "started": datetime.now(timezone.utc).isoformat(),
            "clock_anchor": {"ts_perf": started, "ts_unix": started_unix},
            "env": {**env_snapshot(), "platform": "linux", "max_runtime_minutes": budget},
            **source_manifest(), "packages": _package_versions(),
            "mistralrs": _mistralrs_version(cfg.server.binary),
            "gpu": {"name": collectors.nvml.gpu_name, "uuid": collectors.nvml.gpu_uuid,
                    "driver_version": collectors.nvml.driver_version},
            "models": {k: asdict(v) for k, v in cfg.models.items()},
            "engines": [{**asdict(e), "resolved_snapshot": str(cached_snapshot(e.model.model_id))} for e in cfg.engines],
            "trials": [asdict(t) for t in all_trials]}
    source_directory = "source"
    if resume:
        manifest = source_manifest()
        resumed = {"started": datetime.now(timezone.utc).isoformat(), "active_minutes_before": active,
                   "remaining_active_minutes": budget - active,
                   "clock_anchor": {"ts_perf": session_perf, "ts_unix": started_unix}, **manifest}
        prior_meta.setdefault("resumes", []).append(resumed)
        prior_meta["last_resume_gpu"] = meta["gpu"]
        meta = prior_meta
        source_directory = f"source_resume_{len(meta['resumes'])}"
    source_root = Path(__file__).resolve().parents[2]
    for relative_path in (manifest["source_sha256"] if resume else meta["source_sha256"]):
        destination = run_dir / source_directory / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / relative_path, destination)
    write_json(run_dir / "meta.json", meta)
    status = {"status": "running", "trial_status": {tid: "ok" for tid in complete_ids}, "planned_trials": len(all_trials),
              "deadline_unix": time.time() + max(0, deadline - time.perf_counter()),
              "session_started_unix": started_unix, "active_minutes_before_session": active if resume else 0,
              "elapsed_minutes": active if resume else 0, "pid": os.getpid(),
              "resume_count": len(meta.get("resumes", []))}
    write_json(run_dir / "run.json", status)
    metadata = []
    for directory in trial_dirs(raw):
        info = read_json(directory / "trial.json")
        info["baseline_stats"] = info.get("windows", {}).get("baseline_stats", {})
        info["cooldown"] = info.get("windows", {}).get("cooldown", {})
        metadata.append(info)
    interrupted_at = None
    previous_handler = signal.getsignal(signal.SIGTERM)
    def interrupt(signum, frame):
        nonlocal interrupted_at
        interrupted_at = time.perf_counter()
        raise KeyboardInterrupt("campaign received SIGTERM")
    signal.signal(signal.SIGTERM, interrupt)
    collectors.start()
    try:
        if collectors.nvml.handle is None:
            raise RuntimeError(f"NVML is unavailable: {collectors.nvml.errors}")
        # Consecutive trials share a loaded model. Stage ordering comes from build_trials.
        for engine_id, group in itertools.groupby(trials, key=lambda t: t.engine_id):
            if time.perf_counter() >= deadline:
                break
            engine = next(e for e in cfg.engines if e.engine_id == engine_id)
            server_config = replace(cfg.server, startup_timeout_s=min(cfg.server.startup_timeout_s, max(1, deadline - time.perf_counter())))
            server = MistralServer(engine, server_config, run_dir / "server.log")
            sampler = None
            try:
                print(f"Loading {engine.model.label}; {max(0, deadline - time.perf_counter()) / 60:.1f} min remain", flush=True)
                server.start()
                if collectors.system:
                    collectors.system.set_process(server.process.pid)
                sampler = MetricsSampler(server.url, cfg.metrics.rate_hz, context, buffer)
                sampler.start()
                factory = PromptFactory(engine.model.tokenizer_id)
                for trial in group:
                    if time.perf_counter() >= deadline:
                        break
                    trial_dir = raw / trial.trial_id
                    trial_dir.mkdir()
                    windows, rows, artifacts = {}, [], {}
                    trial_error = ""
                    trial_start = time.perf_counter()
                    buffer.drain()
                    runner = None
                    print(f"{trial.trial_id} {engine.model.label} {trial.factors} start", flush=True)
                    status["current_trial"] = trial.trial_id
                    status["elapsed_minutes"] = (time.perf_counter() - started) / 60
                    write_json(run_dir / "run.json", status)
                    try:
                        context.set(trial_id=trial.trial_id, phase="baseline", engine_id=engine_id, model_label=engine.model.label)
                        baseline_start = time.perf_counter()
                        time.sleep(min(cfg.protocol.baseline_s, max(0, deadline - baseline_start)))
                        baseline_rows = buffer.drain()
                        rows.extend(baseline_rows)
                        baseline = _baseline_stats(baseline_rows)
                        windows["baseline"] = {"start_perf": baseline_start, "end_perf": time.perf_counter()}
                        windows["baseline_stats"] = baseline

                        async def execute():
                            nonlocal runner
                            with (trial_dir / "request_events.jsonl").open("w") as event_file:
                                runner = WorkloadRunner(server.url, engine.model.label, factory,
                                    cfg.seed + trial.rep - 1,
                                    event_sink=lambda row: event_file.write(json.dumps(row) + "\n"))
                                try:
                                    first = trial.segments[0]
                                    if trial.warmup_s > 0 and time.perf_counter() < deadline:
                                        context.set(trial_id=trial.trial_id, phase="warmup", engine_id=engine_id, model_label=engine.model.label)
                                        warmup = replace(first, mode="closed" if first.mode == "swarm" else first.mode,
                                                         concurrency=1 if first.mode == "swarm" else first.concurrency,
                                                         duration_s=trial.warmup_s)
                                        windows["warmup"] = await runner.run_schedule([warmup], trial.trial_id,
                                            "warmup", deadline=deadline)
                                    def transition(segment, actual):
                                        context.set(trial_id=trial.trial_id, phase="measure", engine_id=engine_id,
                                                    model_label=engine.model.label, segment_label=segment.label)
                                        event_file.flush()
                                        provisional = windows.setdefault("measure", {"start_perf": actual, "end_perf": actual,
                                            "segments": [], "provisional": True})
                                        if provisional.get("provisional"):
                                            if provisional["segments"]:
                                                provisional["segments"][-1]["end_perf"] = actual
                                            provisional["segments"].append({"label": segment.label, "start_perf": actual, "end_perf": actual})
                                    if time.perf_counter() < deadline:
                                        if trial.factors["kind"] == "swarm":
                                            transition(first, time.perf_counter())
                                            window, answers = await run_swarm(runner, first, trial.trial_id, reports, deadline=deadline)
                                            windows["measure"] = window
                                            artifacts["swarm_results"] = answers
                                        else:
                                            windows["measure"] = await runner.run_schedule(list(trial.segments),
                                                trial.trial_id, "measure", deadline=deadline, on_transition=transition)
                                    event_file.flush()
                                finally:
                                    await runner.close()
                        asyncio.run(execute())
                        rows.extend(buffer.drain())
                        context.set(trial_id=trial.trial_id, phase="cooldown", engine_id=engine_id, model_label=engine.model.label)
                        cooldown_start = time.perf_counter()
                        cooldown = _wait_for_idle(baseline.get("power_mean_w"), baseline.get("temp_mean_c"),
                            cfg.protocol.idle_stable_power_w, cfg.protocol.idle_stable_temp_c,
                            min(cfg.protocol.cooldown_s, max(0, deadline - time.perf_counter())))
                        windows["cooldown"] = {"start_perf": cooldown_start, "end_perf": time.perf_counter(), **cooldown}
                        status["trial_status"][trial.trial_id] = "ok" if "measure" in windows else "deadline_before_measurement"
                    except Exception as exc:
                        trial_error = repr(exc)
                        status["trial_status"][trial.trial_id] = "error: " + trial_error
                        print(f"{trial.trial_id} error: {trial_error}", flush=True)
                    finally:
                        rows.extend(buffer.drain())
                        if windows.get("measure", {}).get("provisional"):
                            stop = interrupted_at or time.perf_counter()
                            windows["measure"]["end_perf"] = stop
                            if windows["measure"]["segments"]:
                                windows["measure"]["segments"][-1]["end_perf"] = stop
                        windows["trial"] = {"start_perf": trial_start, "end_perf": time.perf_counter()}
                        requests = list(runner.results) if runner else []
                        if runner:
                            artifacts.update(controls=runner.controls, request_events=runner.events)
                        info = _write_trial(trial_dir, trial, engine, rows, requests, windows, server, trial_error, artifacts)
                        info["baseline_stats"] = windows.get("baseline_stats", {})
                        info["cooldown"] = windows.get("cooldown", {})
                        metadata.append(info)
                        status["current_trial"] = trial.trial_id
                        status["elapsed_minutes"] = (time.perf_counter() - started) / 60
                        write_json(run_dir / "run.json", status)
                        print(f"{trial.trial_id} saved: {len(requests)} requests, "
                              f"{sum(r.status != 'ok' for r in requests)} errors; "
                              f"{windows.get('measure', {}).get('swarm', {})}", flush=True)
            finally:
                if sampler:
                    sampler.stop()
                    sampler.join(timeout=5)
                    collectors.errors.update({f"metrics_{engine_id}_{len(metadata)}_{k}": v for k, v in sampler.errors.items()})
                server.stop()
                if collectors.system:
                    collectors.system.set_process(None)
        status["status"] = "completed" if len(status["trial_status"]) == len(all_trials) else "budget_exhausted"
        if status["status"] == "completed" and any(str(s).startswith("error") for s in status["trial_status"].values()):
            status["status"] = "completed_with_errors"
    except BaseException as exc:
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
        raise
    finally:
        collectors.stop()
        signal.signal(signal.SIGTERM, previous_handler)
        status["finished"] = datetime.now(timezone.utc).isoformat()
        status["elapsed_minutes"] = (time.perf_counter() - started) / 60
        status["skipped_trials"] = [t.trial_id for t in all_trials if t.trial_id not in status["trial_status"]]
        status["wall_elapsed_minutes"] = (time.time() - meta["clock_anchor"]["ts_unix"]) / 60
        write_json(run_dir / "run.json", status)
        _flush_run(run_dir, raw, metadata, collectors.errors)
        status = finalize_saved_status(run_dir)
        if metadata:
            aggregate_run(run_dir)
            from .campaign_report import report_campaign
            report_campaign(run_dir)
        status["analysis_status"] = "completed" if metadata else "no_measurements"
        write_json(run_dir / "run.json", status)
        print(f"Campaign {status['status']}: {run_dir}", flush=True)
    return run_dir
