"""Fit a command-driven ARIMAX pilot to a completed 8B power campaign."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.arimax import (
    HORIZONS,
    INITIAL_OBSERVATIONS,
    POWER_SCALE,
    Trace,
    error_summary,
    fit_candidate,
    read_json,
    score,
    validation_plot,
    write_json,
)
from analysis.power import bin_power


COMMAND = "concurrency"
LAGS = (0, 1, 2, 3)
FEATURES = ("admission_on_fraction", "concurrency_div_4")


def align_power_block(telemetry: pd.DataFrame, windows: list[dict]) -> pd.DataFrame:
    """Use the loaded interval and exact admission commands, including pauses to drain."""
    idle, = (w for w in windows if w["phase"] == "loaded_idle")
    loads = sorted((w for w in windows if w["phase"].startswith("concurrency_")),
                   key=lambda w: w["admission_start_perf"])
    if sorted(w["concurrency"] for w in loads) != [1, 2, 4]:
        raise ValueError("expected one loaded interval each for concurrency 1, 2, and 4")
    start = idle["start_perf"]
    ends = np.array([w["admission_end_perf"] for w in loads])
    starts = np.array([w["admission_start_perf"] for w in loads])
    if start >= starts[0] or np.any(starts >= ends) or np.any(ends[:-1] > starts[1:]):
        raise ValueError("invalid load window timestamps")
    seconds = int(np.floor(ends[-1] - start))
    if seconds < max(LAGS) + INITIAL_OBSERVATIONS + max(HORIZONS):
        raise ValueError("loaded interval is too short")
    edges = start + np.arange(seconds + 1)
    left, right = edges[:-1], edges[1:]
    overlaps = np.maximum(0.0, np.minimum(right[:, None], ends) - np.maximum(left[:, None], starts))
    levels = np.array([w["concurrency"] for w in loads])
    sustained = np.any((left[:, None] >= [w["start_perf"] for w in loads]) & (right[:, None] <= ends),
                       axis=1)
    result = bin_power(telemetry[~telemetry["phase"].str.startswith("background_")], edges)
    result[COMMAND] = overlaps @ levels
    result[FEATURES[0]] = overlaps.sum(axis=1)
    result[FEATURES[1]] = result[COMMAND] / 4.0
    result["region"] = np.select(
        [right <= starts[0], sustained],
        ["loaded_idle", "sustained_inference"],
        default="transition_or_drain",
    )
    return result


def trace_block(trial: str, bins: pd.DataFrame) -> list[Trace]:
    good = bins[bins["valid"]]
    traces = []
    max_lag = max(LAGS)
    for index, (_, part) in enumerate(good.groupby(good["bin"].diff().ne(1).cumsum())):
        if len(part) < max_lag + INITIAL_OBSERVATIONS + max(HORIZONS):
            continue
        features = part.loc[:, list(FEATURES)].to_numpy()
        count = len(features) - max_lag
        design = np.column_stack([np.ones(count)] + [
            features[max_lag - lag:max_lag - lag + count] for lag in range(max_lag + 1)
        ])
        ready = part.iloc[max_lag:].reset_index(drop=True)
        traces.append(Trace(trial, index, ready, design, ready["power_w"].to_numpy() / POWER_SCALE))
    if not traces:
        raise ValueError(f"{trial} has no suitable contiguous power trace")
    return traces


def fit_models(train: list[Trace]) -> tuple[dict, np.ndarray, list[dict]]:
    width = 1 + len(FEATURES)
    static, _, rank, _ = np.linalg.lstsq(
        np.vstack([trace.design[:, :width] for trace in train]),
        np.concatenate([trace.power for trace in train]),
        rcond=None,
    )
    if rank != width:
        raise ValueError("training traces lack command variation")
    models = []
    records = []
    for p, q, lag in product(range(3), range(3), LAGS):
        model, record = fit_candidate(train, p, q, lag, features_per_lag=len(FEATURES))
        records.append(record)
        if model is not None:
            models.append(model)
    if not models:
        raise RuntimeError("no usable stationary ARIMAX model")
    best = min(models, key=lambda model: model["aicc"])
    best.pop("rate_scale_rps")
    return best, static, records


def summarize_forecasts(forecasts: pd.DataFrame) -> dict:
    return {str(h): error_summary(rows) for h, rows in forecasts.groupby("horizon_s")}


def report_text(model: dict, metrics: dict) -> str:
    lines = [
        "# 8B inference power forecast", "",
        "The output is one-second mean NVML power while the 8B model is loaded. "
        "The command inputs are the fraction of each second with admissions enabled and the "
        "time-weighted concurrency limit. The server-off background is outside this fitted operating mode.", "",
        "| Horizon | ARIMAX RMSE | Persistence | Static |",
        "|---|---:|---:|---:|",
    ]
    for h, errors in metrics["pooled"].items():
        row = " | ".join(f"{errors[name]['rmse_w']:.2f} W" for name in ("arimax", "persistence", "static"))
        lines.append(f"| {h} s | {row} |")
    orders = ", ".join(str(tuple(fold["order"])) for fold in metrics["folds"])
    lines.extend([
        "", f"Leave-one-block-out order choices were {orders}. Each choice used only the two training blocks.",
        f"The export refits all three blocks and selects ARIMAX{tuple(model['order'])} with "
        f"input lags 0–{model['max_input_lag_s']} s by training AICc.", "",
        "| Target at 5 s | Forecasts | ARIMAX RMSE | Persistence | Static |",
        "|---|---:|---:|---:|---:|",
    ])
    for region, errors in metrics["by_target_region"].items():
        row = " | ".join(f"{errors[name]['rmse_w']:.2f} W" for name in ("arimax", "persistence", "static"))
        lines.append(f"| {region.replace('_', ' ')} | {errors['n']} | {row} |")
    lines.extend([
        "", "Forecasts are conditional on the recorded command schedule. Admission resumes after each drain, "
        "so replay uses the observed restart times. The three blocks each contain one idle-to-load onset "
        "and two loaded concurrency changes. The export is a pilot for those conditions.", "",
        "[Forecast plot](validation.png) · [Exported model](model.json) · [Detailed validation](validation.json)", "",
    ])
    return "\n".join(lines)


def run(run_dir: Path, output: Path) -> dict:
    raw = run_dir / "raw"
    meta = read_json(raw / "meta.json")
    if meta.get("profile") != "power-8b" or meta.get("status") != "completed" or meta.get("background_only"):
        raise ValueError("expected a completed 8B inference power campaign")
    power = pd.read_parquet(raw / "telemetry.parquet")
    traces = {}
    frames = []
    for block in (1, 2, 3):
        trial = f"Block {block}"
        bins = align_power_block(power[power["block"] == block],
                                 [w for w in meta["windows"] if w["block"] == block])
        bins.insert(0, "trial_id", trial)
        frames.append(bins)
        traces[trial] = trace_block(trial, bins)
    all_bins = pd.concat(frames, ignore_index=True)

    folds = []
    forecasts = []
    rollouts = []
    for test_trial, holdout in traces.items():
        train_trials = [trial for trial in traces if trial != test_trial]
        train = [trace for trial in train_trials for trace in traces[trial]]
        model, static, _ = fit_models(train)
        rolling, free = score(holdout, model, static, command_column=COMMAND)
        folds.append({
            "test_block": test_trial, "training_blocks": train_trials,
            "order": model["order"], "max_input_lag_s": model["max_input_lag_s"],
            "rolling": summarize_forecasts(rolling), "free_running": error_summary(free),
        })
        forecasts.append(rolling)
        rollouts.append(free)
    model, static, candidates = fit_models([trace for block in traces.values() for trace in block])
    rolling = pd.concat(forecasts, ignore_index=True).merge(
        all_bins[["trial_id", "bin", "region"]],
        left_on=["trial_id", "target_bin"], right_on=["trial_id", "bin"], validate="many_to_one",
    ).drop(columns="bin")
    free = pd.concat(rollouts, ignore_index=True)
    model.update({
        "kind": "arimax", "format_version": 1, "run_id": meta["run_id"],
        "sample_period_s": 1, "operating_mode": "8B model loaded",
        "regressor_order": ["constant"] + [
            f"{feature}[k-{lag}]" for lag in range(model["max_input_lag_s"] + 1) for feature in FEATURES
        ],
        "input_units": {
            FEATURES[0]: "Fraction of bin k with a positive admission limit.",
            FEATURES[1]: "Time-weighted concurrency limit in bin k divided by four.",
        },
        "timing": {
            "observation": "power_w[k] = power_scale_w * (regression @ regressors[k] + observation @ state[k] + noise[k]).",
            "transition": "state[k+1] = transition @ state[k] + process_noise[k]; update only after observing power_w[k].",
        },
        "training_blocks": list(traces), "static_regression": static.tolist(),
        "selection_rule": "Minimum training AICc with independent state resets across contiguous traces.",
        "assets": meta["assets"], "hardware": meta["hardware"],
    })
    metrics = {
        "run_id": meta["run_id"], "method": "leave-one-block-out; training-only AICc",
        "pooled": summarize_forecasts(rolling), "free_running": error_summary(free), "folds": folds,
        "by_target_region": {
            region: error_summary(rows) for region, rows in rolling[rolling["horizon_s"] == 5].groupby("region")
        },
        "valid_bins_by_block": all_bins.groupby("trial_id")["valid"].sum().astype(int).to_dict(),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "model.json", model)
    write_json(output / "validation.json", metrics)
    write_json(output / "candidates.json", {"candidates": candidates})
    rolling.to_parquet(output / "forecasts.parquet", index=False)
    free.to_parquet(output / "free_running.parquet", index=False)
    validation_plot(free, rolling, output / "validation.png", command_column=COMMAND,
                    command_label="Concurrency limit")
    (output / "summary.md").write_text(report_text(model, metrics), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "arimax"
    run(args.run_dir, output)
    print(output / "summary.md")
