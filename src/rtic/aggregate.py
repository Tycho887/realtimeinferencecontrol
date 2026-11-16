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
    frame = frame[(frame["ts_perf"] >= t0) & (frame["ts_perf"] < end)].copy()
    if frame.empty:
        return frame
    frame["bin"] = np.floor((frame["ts_perf"] - t0) / BIN_S).astype(int)
    return frame


def _resample_telemetry(telemetry: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if telemetry.empty or "source" not in telemetry.columns:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    nvml = telemetry[telemetry["source"] == "nvml"]
    smi = telemetry[telemetry["source"] == "nvidia-smi"]
    meter = telemetry[telemetry["source"] == "meter"]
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
        cols = [column for column in ("power_instant_w", "pcie_gen", "pcie_width") if column in smi.columns]
        if cols:
            frames.append(smi.groupby("bin")[cols].mean())
    if not meter.empty:
        meter = _bin_frame(meter, t0, end)
        if "power_w_meter" in meter.columns:
            frames.append(meter.groupby("bin")[["power_w_meter"]].mean())
    if not frames:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    result = frames[0]
    for frame in frames[1:]:
        result = result.join(frame, how="outer")
    return result


def _resample_metrics(metrics: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    metrics = _bin_frame(metrics, t0, end)
    if metrics.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    gauges = metrics[metrics["name"].isin(GAUGE_NAMES)]
    counters = metrics[metrics["name"].isin(COUNTER_NAMES)]
    parts = []
    if not gauges.empty:
        parts.append(gauges.pivot_table(index="bin", columns="name", values="value", aggfunc="mean"))
    if not counters.empty:
        grouped = counters.groupby(["bin", "name"])["value"]
        deltas = grouped.max() - grouped.min()
        deltas = deltas.clip(lower=0).unstack("name")
        parts.append(deltas)
    if not parts:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    result = parts[0]
    for part in parts[1:]:
        result = result.join(part, how="outer")
    return result


def _resample_requests(requests: pd.DataFrame, t0: float, end: float) -> pd.DataFrame:
    if requests.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    frame = requests[(requests["end_perf"] >= t0) & (requests["end_perf"] < end)].copy()
    if frame.empty:
        return pd.DataFrame(index=pd.Index([], name="bin"))
    frame["bin"] = np.floor((frame["end_perf"] - t0) / BIN_S).astype(int)
    frame["ok"] = (frame["status"] == "ok").astype(float)
    frame["completion_tokens"] = frame["completion_tokens"].fillna(0)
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


def _energy_wh(power: pd.Series) -> float:
    values = power.dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return 0.0
    return float(np.trapezoid(values, dx=BIN_S) / 3600.0)


def aggregate_run(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    raw_dir = run_dir / "raw"
    dirs = trial_dirs(raw_dir)
    windowed_parts: list[pd.DataFrame] = []
    trial_rows: list[dict[str, Any]] = []
    qc: dict[str, Any] = {}

    telemetry_all = _read_optional(run_dir / "telemetry.parquet")
    metrics_all = _read_optional(run_dir / "metrics.parquet")
    requests_all = _read_optional(run_dir / "requests.parquet")
    rate_hz = 20.0
    try:
        meta = yaml.safe_load((run_dir / "config.yaml").read_text())
        rate_hz = float((meta.get("telemetry") or {}).get("rate_hz", 20.0))
    except Exception:
        pass

    for trial_dir in dirs:
        info = read_json(trial_dir / "trial.json")
        trial = info["trial"]
        trial_id = trial["trial_id"]
        engine = info["engine"]
        model_label = trial["model_label"]
        factors = dict(trial.get("factors") or {})
        windows = info.get("windows") or {}
        measure = windows.get("measure") or {}
        t0 = measure.get("start_perf")
        end = measure.get("end_perf")
        if t0 is None or end is None:
            continue

        telemetry = telemetry_all[telemetry_all.get("trial_id") == trial_id] if not telemetry_all.empty else pd.DataFrame()
        metrics = metrics_all[metrics_all.get("trial_id") == trial_id] if not metrics_all.empty else pd.DataFrame()
        requests = requests_all[requests_all.get("trial_id") == trial_id] if not requests_all.empty else pd.DataFrame()

        tele = _resample_telemetry(telemetry, t0, end)
        met = _resample_metrics(metrics, t0, end)
        req = _resample_requests(requests, t0, end)
        frames = [frame for frame in (tele, met, req) if not frame.empty]
        if not frames:
            continue
        frame = frames[0]
        for other in frames[1:]:
            frame = frame.join(other, how="outer")
        frame = frame.sort_index()
        frame = frame.reset_index()
        frame["trial_id"] = trial_id
        frame["engine_id"] = engine["engine_id"]
        frame["model_label"] = model_label
        frame["model_architecture"] = engine["model"].get("architecture", "")
        frame["model_quantization"] = engine["model"].get("quantization", "")
        frame["max_model_len"] = engine.get("max_model_len")
        frame["max_seqs"] = engine.get("max_seqs")
        for key, value in factors.items():
            if key not in frame.columns:
                frame[key] = value
        frame["t_rel_s"] = frame["bin"] * BIN_S
        frame = _assign_segments(frame, measure.get("segments") or [], t0)
        windowed_parts.append(frame)

        segment_frames = []
        if measure.get("segments"):
            for segment in measure["segments"]:
                seg_start = segment["start_perf"]
                seg_end = segment["end_perf"]
                seg_frame = frame[
                    (frame["trial_id"] == trial_id)
                    & (frame["t_rel_s"] >= seg_start - t0)
                    & (frame["t_rel_s"] < seg_end - t0)
                ]
                if not seg_frame.empty:
                    segment_frames.append(_segment_summary(seg_frame, segment["label"], factors))
        if not segment_frames:
            segment_frames.append(_segment_summary(frame, "measure", factors))
        for summary in segment_frames:
            summary.update(
                {
                    "trial_id": trial_id,
                    "engine_id": engine["engine_id"],
                    "model_label": model_label,
                    "model_architecture": engine["model"].get("architecture", ""),
                    "model_quantization": engine["model"].get("quantization", ""),
                    "max_model_len": engine.get("max_model_len"),
                    "max_seqs": engine.get("max_seqs"),
                }
            )
            trial_rows.append(summary)

        qc[trial_id] = _qc_trial(telemetry, metrics, requests, info, frame, rate_hz)

    windowed = pd.concat(windowed_parts, ignore_index=True, sort=False) if windowed_parts else pd.DataFrame()
    model_frame = pd.DataFrame(trial_rows)
    windowed.to_parquet(run_dir / "windowed.parquet", index=False)
    model_frame.to_parquet(run_dir / "model_frame.parquet", index=False)
    if not model_frame.empty:
        qc_frame = pd.DataFrame(
            [{"trial_id": trial_id, **values} for trial_id, values in qc.items()]
        )
        merged = model_frame.merge(qc_frame, on="trial_id", how="left")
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
        "duration_s": float(len(frame) * BIN_S),
        "power_mean_w": mean("power_w"),
        "power_std_w": float(frame["power_w"].std(ddof=0)) if "power_w" in frame.columns and len(frame) > 1 else 0.0,
        "power_instant_mean_w": mean("power_instant_w"),
        "energy_wh": _energy_wh(frame["power_w"]) if "power_w" in frame.columns else 0.0,
        "temp_mean_c": mean("temp_gpu_c"),
        "temp_end_c": float(frame["temp_gpu_c"].iloc[-1]) if "temp_gpu_c" in frame.columns and len(frame) else None,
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
    duration = max(summary["duration_s"], BIN_S)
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
    if "temp_gpu_c" in frame.columns and len(frame) > 1:
        temp_drift = float(frame["temp_gpu_c"].iloc[-1] - frame["temp_gpu_c"].iloc[0])
    return {
        "measure_duration_s": duration,
        "nvml_samples": int(len(nvml)),
        "missing_fraction": float(min(max(missing, 0.0), 1.0)),
        "throttle_samples": active_throttle,
        "preemptions_qc": preemptions,
        "request_errors": request_errors,
        "request_total": request_total,
        "request_error_fraction": (request_errors / request_total) if request_total else 0.0,
        "prompt_token_mismatch": prompt_mismatch,
        "temp_drift_c": temp_drift,
        "cooldown_timed_out": bool(info.get("cooldown", {}).get("timed_out", False)),
        "trial_error": info.get("trial_error", ""),
    }
