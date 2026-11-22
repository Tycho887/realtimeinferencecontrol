from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .store import read_json, trial_dirs, write_json

BIN_S = 1.0

GAUGE_NAMES = {
    "mistralrs_sequences_running",
    "mistralrs_sequences_waiting",
    "mistralrs_sequences_capacity",
    "mistralrs_requests_pending_admission",
    "mistralrs_kv_cache_blocks_total",
    "mistralrs_kv_cache_blocks_active",
    "mistralrs_kv_cache_blocks_reserved",
    "mistralrs_kv_cache_blocks_available",
    "http_requests_in_flight",
}

COUNTER_NAMES = {
    "mistralrs_tokens_processed_total",
    "mistralrs_prefill_tokens_processed_total",
    "mistralrs_decode_tokens_processed_total",
    "mistralrs_prefix_cache_hits_total",
    "mistralrs_prefix_cache_lookups_total",
    "mistralrs_paged_preemptions_total",
    "mistralrs_sequences_rejected_total",
    "mistralrs_sequences_completed_total",
    "mistralrs_request_outcomes_total",
}


def _bin_frame(frame: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if frame.empty:
        frame = frame.copy()
        frame["bin"] = pd.Series(dtype=int)
        return frame
    frame = frame[(frame["ts_perf"] >= t0) & (frame["ts_perf"] < end)].copy()
    frame["bin"] = np.floor((frame["ts_perf"] - t0) / BIN_S).astype(int)
    return frame


def _resample_telemetry(telemetry: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if telemetry.empty or "source" not in telemetry.columns:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    nvml = telemetry[telemetry["source"] == "nvml"]
    smi = telemetry[telemetry["source"] == "nvidia-smi"]
    meter = telemetry[telemetry["source"] == "meter"]
    system = telemetry[telemetry["source"] == "system"]
    frames = []
    if not nvml.empty:
        nvml = _bin_frame(nvml, t0, end)
        numeric = [
            "power_w",
            "power_limit_w",
            "temp_gpu_c",
            "fan_pct",
            "util_gpu_pct",
            "util_mem_pct",
            "mem_used_mib",
            "mem_total_mib",
            "clock_sm_mhz",
            "clock_mem_mhz",
            "pstate",
            "throttle_mask",
            "energy_mj",
        ]
        cols = [column for column in numeric if column in nvml.columns]
        if cols:
            frames.append(nvml.groupby("bin")[cols].mean())
    if not smi.empty:
        smi = _bin_frame(smi, t0, end)
        cols = [column for column in ("power_instant_w", "power_smi_w", "pcie_gen", "pcie_width") if column in smi.columns]
        if cols:
            frames.append(smi.groupby("bin")[cols].mean())
    if not meter.empty:
        meter = _bin_frame(meter, t0, end)
        if "power_w_meter" in meter.columns:
            frames.append(meter.groupby("bin")[["power_w_meter"]].mean())
    if not system.empty:
        system = _bin_frame(system, t0, end)
        cols = [c for c in system if c.startswith(("host_", "process_"))]
        if cols:
            frames.append(system.groupby("bin")[cols].mean())
    if not frames:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    result = frames[0]
    for frame in frames[1:]:
        result = result.join(frame, how="outer")
    return result


def _edges(t0: float, end: float) -> np.ndarray:
    starts = t0 + np.arange(int(np.ceil((end - t0) / BIN_S))) * BIN_S
    return np.r_[starts, end]


def _counter_bins(rows: pd.DataFrame, t0: float, end: float) -> np.ndarray:
    """Interpolate reset-safe increments at interval edges, separately per label."""
    edges = _edges(t0, end)
    increments = np.zeros(len(edges) - 1)
    labels = rows.groupby("labels", dropna=False) if "labels" in rows else [("", rows)]
    for _, series in labels:
        series = series.sort_values("ts_perf").drop_duplicates("ts_perf").dropna(subset=["value"])
        if len(series) < 2:
            continue
        delta = np.diff(series.value.to_numpy(dtype=float))
        cumulative = np.r_[0.0, np.cumsum(np.where(delta >= 0, delta, 0.0))]
        increments += np.diff(np.interp(edges, series.ts_perf.to_numpy(), cumulative))
    return increments


def _resample_metrics(metrics: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    result = pd.DataFrame(index=pd.Index(range(len(_edges(t0, end)) - 1), name="bin"))
    if metrics.empty:
        return result
    gauges = _bin_frame(metrics[metrics.name.isin(GAUGE_NAMES)], t0, end)
    if not gauges.empty:
        summed = gauges.groupby(["bin", "ts_perf", "name"]).value.sum().reset_index()
        result = result.join(summed.pivot_table(index="bin", columns="name", values="value", aggfunc="mean"))
    for name, series in metrics[metrics.name.isin(COUNTER_NAMES)].groupby("name"):
        result[name] = _counter_bins(series, t0, end)
    return result


def _resample_requests(requests: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if requests.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    frame = requests[(requests["end_perf"] >= t0) & (requests["end_perf"] < end)].copy()
    if frame.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    frame["bin"] = np.floor((frame["end_perf"] - t0) / BIN_S).astype(int)
    frame["ok"] = (frame["status"] == "ok").astype(float)
    frame["completion_tokens"] = frame["completion_tokens"].fillna(0) * frame["ok"]
    grouped = frame.groupby("bin").agg(
        requests_completed=("ok", "sum"),
        requests_total=("ok", "size"),
        completion_tokens=("completion_tokens", "sum"),
        prompt_tokens_mean=("prompt_tokens", "mean"),
        ttft_ms_mean=("ttft_s", lambda values: float(pd.Series(values).mean() * 1000.0)),
        latency_ms_mean=("latency_s", lambda values: float(pd.Series(values).mean() * 1000.0)),
        request_tokens_per_s=("tokens_per_s", "mean"),
    )
    grouped["tokens_per_s"] = grouped["completion_tokens"] / BIN_S
    return grouped


def _energy_wh(power: pd.Series, durations: pd.Series | None = None) -> float:
    durations = pd.Series(BIN_S, index=power.index) if durations is None else durations
    return float((power * durations).sum(min_count=1) / 3600)


def _signal_integral(rows: pd.DataFrame, column: str, start: float, end: float) -> float | None:
    if column not in rows or end <= start:
        return None
    valid = rows[["ts_perf", column]].dropna().sort_values("ts_perf").drop_duplicates("ts_perf")
    if valid.empty:
        return None
    inside = valid[(valid.ts_perf > start) & (valid.ts_perf < end)]
    ts = np.r_[start, inside.ts_perf.to_numpy(), end]
    values = np.interp(ts, valid.ts_perf.to_numpy(), valid[column].to_numpy(dtype=float))
    return float(np.trapezoid(values, ts))


def _window_frame(telemetry, metrics, requests, events, start, end, trial_t0, factors):
    edges = _edges(start, end)
    frame = pd.DataFrame(index=pd.Index(range(len(edges) - 1), name="bin"))
    for part in (_resample_telemetry(telemetry, start, end),
                 _resample_metrics(metrics, start, end), _resample_requests(requests, start, end)):
        if not part.empty:
            frame = frame.join(part, how="left")
    if not events.empty:
        binned = _bin_frame(events, start, end)
        for event, column in [("chunk", "stream_chunks"), ("arrival", "admitted_arrivals"),
                              ("dropped_arrival", "dropped_arrivals")]:
            frame[column] = binned[binned.event == event].groupby("bin").size()
    for column in ("completion_tokens", "requests_completed", "requests_total", "stream_chunks",
                   "admitted_arrivals", "dropped_arrivals"):
        if column in frame:
            frame[column] = frame[column].fillna(0)
    frame["duration_s"] = np.diff(edges)
    frame["t_rel_s"] = edges[:-1] - trial_t0
    frame["tokens_per_s"] = frame.get("completion_tokens", pd.Series(0, index=frame.index)) / frame.duration_s
    if "stream_chunks" in frame:
        frame["stream_chunks_per_s"] = frame.stream_chunks / frame.duration_s
    for key, value in factors.items():
        frame[key] = value
    return frame.reset_index()


def _summary_window(frame, label, factors, telemetry, requests, start, end):
    summary = _segment_summary(frame, label, factors)
    duration = end - start
    summary["duration_s"] = duration
    nvml = telemetry[telemetry.source == "nvml"] if not telemetry.empty else telemetry
    integral = _signal_integral(nvml, "power_w", start, end)
    if integral is not None:
        summary.update(power_mean_w=integral / duration, energy_wh=integral / 3600)
    smi = telemetry[telemetry.source == "nvidia-smi"] if not telemetry.empty else telemetry
    instant = _signal_integral(smi, "power_instant_w", start, end)
    if instant is not None:
        summary["power_instant_mean_w"] = instant / duration
    if "energy_mj" in nvml and nvml.energy_mj.notna().sum() >= 2:
        valid = nvml.dropna(subset=["energy_mj"]).sort_values("ts_perf")
        summary["energy_counter_wh"] = float((np.interp(end, valid.ts_perf, valid.energy_mj) -
            np.interp(start, valid.ts_perf, valid.energy_mj)) / 3_600_000)
    if not requests.empty:
        completed = requests[(requests.end_perf >= start) & (requests.end_perf < end) & (requests.status == "ok")]
        summary["ttft_ms_mean"] = float(completed.ttft_s.mean() * 1000) if len(completed) else None
        summary["latency_ms_mean"] = float(completed.latency_s.mean() * 1000) if len(completed) else None
        sources = completed.token_count_source.unique().tolist() if "token_count_source" in completed else ["legacy_unspecified"]
        summary["token_count_source"] = "|".join(sources)
    if "stream_chunks" in frame:
        summary["stream_chunks"] = float(frame.stream_chunks.sum())
        summary["stream_chunks_per_s"] = summary["stream_chunks"] / duration
    summary["request_rate"] = summary["requests_completed"] / duration
    summary["throughput_tokens_s"] = summary["tokens_per_s"] = summary["completion_tokens"] / duration
    summary["tokens_per_joule"] = summary["tokens_per_s"] / summary["power_mean_w"] if summary["power_mean_w"] else None
    for column in ("host_cpu_pct", "process_cpu_pct"):
        summary[column + "_mean"] = float(frame[column].mean()) if column in frame else None
    return summary


def aggregate_run(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    paths = {name: _read_optional(run_dir / f"{name}.parquet")
             for name in ("telemetry", "system", "metrics", "requests", "request_events")}
    if not paths["system"].empty:
        paths["telemetry"] = pd.concat([paths["telemetry"], paths["system"]], ignore_index=True, sort=False)
    config = yaml.safe_load((run_dir / "config.yaml").read_text()) if (run_dir / "config.yaml").exists() else {}
    rate = float((config.get("telemetry") or {}).get("rate_hz", 20))
    windowed, summaries, qc = [], [], {}
    for directory in trial_dirs(run_dir / "raw"):
        info = read_json(directory / "trial.json")
        trial, engine = info["trial"], info["engine"]
        tid = trial["trial_id"]
        measure = info.get("windows", {}).get("measure", {})
        if not measure or measure["end_perf"] <= measure["start_perf"]:
            continue
        data = {name: f[f.trial_id == tid] if not f.empty else f for name, f in paths.items()}
        identity = {"trial_id": tid, "engine_id": engine["engine_id"], "model_label": trial["model_label"],
                    "model_architecture": engine["model"].get("architecture", ""),
                    "model_quantization": engine["model"].get("quantization", ""),
                    "max_model_len": engine.get("max_model_len"), "max_seqs": engine.get("max_seqs")}
        trial_frames = []
        definitions = {s["label"]: s for s in trial.get("segments", [])}
        segments = measure.get("segments") or [{"label": "measure", "start_perf": measure["start_perf"], "end_perf": measure["end_perf"]}]
        for segment in segments:
            start, end = segment["start_perf"], segment["end_perf"]
            if end <= start:
                continue
            factors = {**(trial.get("factors") or {}), **identity}
            definition = definitions.get(segment["label"], {})
            factors.update({key: definition.get(key) for key in ("mode", "concurrency", "arrival_rate", "prompt_tokens", "max_tokens", "temperature")})
            frame = _window_frame(data["telemetry"], data["metrics"], data["requests"],
                data["request_events"], start, end, measure["start_perf"], factors)
            frame["segment_label"] = segment["label"]
            frame["aggregation_version"] = 2
            trial_frames.append(frame)
            summary = _summary_window(frame, segment["label"], factors, data["telemetry"], data["requests"], start, end)
            summary["aggregation_version"] = 2
            summaries.append(summary)
        if trial_frames:
            frame = pd.concat(trial_frames, ignore_index=True)
            windowed.append(frame)
            qc[tid] = _qc_trial(data["telemetry"], data["metrics"], data["requests"], info, frame, rate)
    window_frame = pd.concat(windowed, ignore_index=True, sort=False) if windowed else pd.DataFrame()
    model_frame = pd.DataFrame(summaries)
    window_frame.to_parquet(run_dir / "windowed.parquet", index=False)
    model_frame.to_parquet(run_dir / "model_frame.parquet", index=False)
    if not model_frame.empty:
        quality = pd.DataFrame([{"trial_id": tid, **row} for tid, row in qc.items()])
        merged = model_frame.merge(quality, on="trial_id", how="left")
        merged.to_parquet(run_dir / "model_frame_qc.parquet", index=False)
        merged.to_parquet(run_dir / "trials_qc.parquet", index=False)
    write_json(run_dir / "qc.json", qc)
    return run_dir


def _read_optional(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _assign_segments(frame: pd.DataFrame, segments: list[dict[str, Any]], t0: float) -> pd.DataFrame:
    labels = []
    for _, row in frame.iterrows():
        label = "measure"
        for segment in segments:
            if segment["start_perf"] - t0 <= row["t_rel_s"] < segment["end_perf"] - t0:
                label = segment["label"]
                break
        labels.append(label)
    frame = frame.copy()
    frame["segment_label"] = labels
    return frame


def _segment_summary(frame: pd.DataFrame, segment_label: str, factors: dict[str, Any]) -> dict[str, Any]:
    def mean(column: str) -> float | None:
        if column not in frame.columns:
            return None
        value = frame[column].mean()
        return None if pd.isna(value) else float(value)

    summary = {
        "segment_label": segment_label,
        "duration_s": float(frame["duration_s"].sum()) if "duration_s" in frame else float(len(frame) * BIN_S),
        "power_mean_w": mean("power_w"),
        "power_std_w": float(frame["power_w"].std(ddof=0)) if "power_w" in frame.columns and len(frame) > 1 else 0.0,
        "power_instant_mean_w": mean("power_instant_w"),
        "energy_wh": _energy_wh(frame["power_w"], frame.get("duration_s")) if "power_w" in frame.columns else 0.0,
        "temp_mean_c": mean("temp_gpu_c"),
        "temp_end_c": float(frame["temp_gpu_c"].dropna().iloc[-1])
        if "temp_gpu_c" in frame.columns and frame["temp_gpu_c"].notna().any() else None,
        "fan_mean_pct": mean("fan_pct"),
        "util_gpu_mean_pct": mean("util_gpu_pct"),
        "sm_clock_mean_mhz": mean("clock_sm_mhz"),
        "mem_clock_mean_mhz": mean("clock_mem_mhz"),
        "request_tokens_per_s": mean("request_tokens_per_s"),
        "completion_tokens": float(frame["completion_tokens"].fillna(0).sum()) if "completion_tokens" in frame.columns else 0.0,
        "requests_completed": float(frame["requests_completed"].fillna(0).sum()) if "requests_completed" in frame.columns else 0.0,
        "request_rate": float(frame["requests_completed"].fillna(0).sum() / max(len(frame) * BIN_S, BIN_S))
        if "requests_completed" in frame.columns
        else 0.0,
        "ttft_ms_mean": mean("ttft_ms_mean"),
        "latency_ms_mean": mean("latency_ms_mean"),
        "running_mean": mean("mistralrs_sequences_running"),
        "waiting_mean": mean("mistralrs_sequences_waiting"),
        "kv_active_mean": mean("mistralrs_kv_cache_blocks_active"),
        "pending_admission_mean": mean("mistralrs_requests_pending_admission"),
        "prefill_tokens": float(frame["mistralrs_prefill_tokens_processed_total"].fillna(0).sum())
        if "mistralrs_prefill_tokens_processed_total" in frame.columns
        else 0.0,
        "decode_tokens": float(frame["mistralrs_decode_tokens_processed_total"].fillna(0).sum())
        if "mistralrs_decode_tokens_processed_total" in frame.columns
        else 0.0,
        "preemptions": float(frame["mistralrs_paged_preemptions_total"].fillna(0).sum())
        if "mistralrs_paged_preemptions_total" in frame.columns
        else 0.0,
    }
    duration = max(summary["duration_s"], 1e-9)
    summary["throughput_tokens_s"] = summary["completion_tokens"] / duration
    summary["tokens_per_s"] = summary["throughput_tokens_s"]
    summary["tokens_per_joule"] = (
        summary["throughput_tokens_s"] / summary["power_mean_w"] if summary["power_mean_w"] else None
    )
    summary.update({key: value for key, value in factors.items() if key not in summary})
    return summary


def _qc_trial(
    telemetry: pd.DataFrame,
    metrics: pd.DataFrame,
    requests: pd.DataFrame,
    info: dict[str, Any],
    frame: pd.DataFrame,
    rate_hz: float = 20.0,
) -> dict[str, Any]:
    measure = info.get("windows", {}).get("measure", {})
    duration = max(float(measure.get("end_perf", 0.0)) - float(measure.get("start_perf", 0.0)), 0.0)
    telemetry = _bin_frame(telemetry, float(measure.get("start_perf", 0)), float(measure.get("end_perf", 0)))
    nvml = telemetry[telemetry["source"] == "nvml"] if not telemetry.empty and "source" in telemetry.columns else pd.DataFrame()
    expected = max(duration * rate_hz, 1.0)
    missing = max(0.0, 1.0 - len(nvml) / expected) if duration > 0 else 1.0
    throttles = nvml.get("throttle_mask", pd.Series(dtype=float)).dropna()
    active_throttle = int(((throttles.astype(int) & ~1) != 0).sum()) if len(throttles) else 0
    preemptions = 0.0
    if not metrics.empty and "mistralrs_paged_preemptions_total" in set(metrics["name"]):
        values = metrics[metrics["name"] == "mistralrs_paged_preemptions_total"]["value"]
        if len(values) > 1:
            preemptions = float(max(values.max() - values.min(), 0.0))
    request_errors = 0
    request_total = 0
    if not requests.empty:
        request_total = int(len(requests))
        request_errors = int((requests["status"] != "ok").sum())
    prompt_mismatch = None
    if not requests.empty and "prompt_tokens" in requests.columns and "prompt_tokens_target" in requests.columns:
        valid = requests.dropna(subset=["prompt_tokens"])
        if len(valid):
            prompt_mismatch = float((valid["prompt_tokens"] - valid["prompt_tokens_target"]).abs().mean())
    temp_drift = None
    if "temp_gpu_c" in frame.columns:
        observed_temperature = frame["temp_gpu_c"].dropna()
        if len(observed_temperature) > 1:
            temp_drift = float(observed_temperature.iloc[-1] - observed_temperature.iloc[0])
    return {
        "measure_duration_s": duration,
        "nvml_samples": int(len(nvml)),
        "nvml_max_gap_s": float(nvml.ts_perf.sort_values().diff().max()) if len(nvml) > 1 else None,
        "missing_fraction": float(min(max(missing, 0.0), 1.0)),
        "throttle_samples": active_throttle,
        "preemptions_qc": preemptions,
        "request_errors": request_errors,
        "request_total": request_total,
        "request_error_fraction": (request_errors / request_total) if request_total else 0.0,
        "prompt_token_mismatch": prompt_mismatch,
        "temp_drift_c": temp_drift,
        "cooldown_timed_out": bool(info.get("windows", {}).get("cooldown", info.get("cooldown", {})).get("timed_out", False)),
        "trial_error": info.get("trial_error", ""),
    }
