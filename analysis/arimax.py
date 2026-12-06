"""Fit and validate an arrival-rate model from saved inference experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
from statsmodels.tsa.statespace.sarimax import SARIMAX

from analysis.power import MAX_POWER_GAP_S, bin_power


HORIZONS = (1, 5, 10)
INPUT_LAGS = (0, 1, 3, 7)
RATE_SCALE = 10.0
POWER_SCALE = 100.0
INITIAL_OBSERVATIONS = 10
DEFAULT_ARCHIVED_MODEL = "qwen2.5-0.5b"


@dataclass
class Trace:
    """A contiguous, independently initialized series on the one-second grid."""

    trial_id: str
    index: int
    bins: pd.DataFrame
    design: np.ndarray
    power: np.ndarray


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_manifest(
    run_dir: Path, archived: bool, *, archived_model: str = DEFAULT_ARCHIVED_MODEL,
) -> tuple[dict, dict]:
    if archived:
        repeats = pd.read_parquet(
            run_dir / "trials.parquet", columns=["trial_id", "rep"],
            filters=[("kind", "==", "controls"), ("control_axis", "==", "arrival_rate"),
                     ("model_label", "==", archived_model)],
        ).sort_values("rep")
        if repeats["rep"].tolist() != [1, 2] or not repeats["trial_id"].is_unique:
            raise ValueError(f"expected two arrival-rate repetitions for archived model {archived_model!r}")
        split = dict(zip(repeats["trial_id"], ("train", "test"), strict=True))
        trials = {
            trial: read_json(run_dir / "raw" / trial / "trial.json")
            for trial in split
        }
        for trial, data in trials.items():
            spec = data["trial"]
            if (spec["trial_id"] != trial or spec["factors"]["control_axis"] != "arrival_rate"
                    or data["engine"]["model"]["label"] != archived_model or data["trial_error"]):
                raise ValueError(f"unexpected archived trial {trial}")
        first, second = trials.values()
        if first["engine"] != second["engine"] or first["trial"]["segments"] != second["trial"]["segments"]:
            raise ValueError("archived repetitions use different deployment or workload settings")
        return split, trials
    meta = read_json(run_dir / "meta.json")
    if meta.get("profile") != "arrival-rate" or meta.get("status") != "completed" or meta.get("smoke"):
        raise ValueError("expected a completed arrival-rate campaign")
    split = meta["split"]
    trials = {trial["trial_id"]: trial for trial in meta["trials"]}
    if (set(trials) != set(split) or sorted(split.values()) != ["selection"] * 2 + ["test"] * 2 + ["train"] * 4
            or any(trial["status"] != "ok" for trial in trials.values())):
        raise ValueError("campaign does not match its preregistered trial split")
    if len(meta["plant_config"]["gpu_ids"]) != 1:
        raise ValueError("this model requires a single GPU")
    return split, trials


def align_trial(power: pd.DataFrame, control: pd.DataFrame, window: dict) -> pd.DataFrame:
    """Integrate reported power and piecewise-constant commands over common bins."""
    start, end = window["start_perf"], window["end_perf"]
    controls = control.sort_values("ts_perf")
    transitions = controls["ts_perf"].to_numpy(dtype=float)
    rates = controls["arrival_rate"].to_numpy(dtype=float)
    if (not len(rates) or not controls["mode"].eq("open").all()
            or not np.isfinite(transitions).all() or not np.isfinite(rates).all()
            or (rates < 0).any() or (np.diff(transitions) <= 0).any()
            or not 0 <= transitions[0] - start <= MAX_POWER_GAP_S or transitions[-1] >= end):
        raise ValueError("missing or invalid open-loop command schedule")

    start = transitions[0]  # The first command defines the first modeled interval.
    edges = start + np.arange(int(np.floor(end - start)) + 1)
    if len(edges) < 2:
        raise ValueError("measurement window contains no complete one-second bins")
    change_or_edge = np.unique(np.r_[edges, transitions])
    indexes = np.searchsorted(transitions, change_or_edge[:-1], side="right") - 1
    cumulative = np.r_[0.0, np.cumsum(np.diff(change_or_edge) * rates[indexes])]
    commanded = np.diff(np.interp(edges, change_or_edge, cumulative))

    # Include same-trial samples immediately outside the window to interpolate edges.
    frame = bin_power(power, edges)
    frame["rate_rps"] = commanded
    return frame[["bin", "start_perf", "rate_rps", "power_w", "power_gap_s", "valid"]]


def prepare_trials(run_dir: Path, trials: dict, ids: list[str]) -> tuple[list[Trace], pd.DataFrame]:
    power = pd.read_parquet(
        run_dir / "telemetry.parquet", columns=["trial_id", "source", "ts_perf", "power_w"],
        filters=[("trial_id", "in", ids), ("source", "==", "nvml")],
    )
    commands = pd.read_parquet(
        run_dir / "controls.parquet", columns=["trial_id", "phase", "mode", "ts_perf", "arrival_rate"],
        filters=[("trial_id", "in", ids), ("phase", "==", "measure")],
    )
    traces, frames = [], []
    max_lag = max(INPUT_LAGS)
    for trial in ids:
        bins = align_trial(power[power["trial_id"] == trial], commands[commands["trial_id"] == trial],
                           trials[trial]["windows"]["measure"])
        bins.insert(0, "trial_id", trial)
        frames.append(bins)
        good = bins[bins["valid"]]
        trial_traces = []
        for index, (_, run) in enumerate(good.groupby(good["bin"].diff().ne(1).cumsum())):
            if len(run) < max_lag + INITIAL_OBSERVATIONS + max(HORIZONS):
                continue
            rate = run["rate_rps"].to_numpy() / RATE_SCALE
            lags = np.lib.stride_tricks.sliding_window_view(rate, max_lag + 1)[:, ::-1]
            design = np.column_stack((np.ones(len(lags)), lags))
            bins_for_fit = run.iloc[max_lag:].reset_index(drop=True)
            trace = Trace(trial, index, bins_for_fit, design,
                          bins_for_fit["power_w"].to_numpy() / POWER_SCALE)
            trial_traces.append(trace)
        if not trial_traces:
            raise ValueError(f"trial {trial} lacks a sufficiently long gap-free power trace")
        traces.extend(trial_traces)
    return traces, pd.concat(frames, ignore_index=True)


def fit_candidate(
    traces: list[Trace], p: int, q: int, lag: int, *, features_per_lag: int = 1,
) -> tuple[dict | None, dict]:
    width = 1 + features_per_lag * (lag + 1)
    xs = np.vstack([trace.design[:, :width] for trace in traces])
    ys = np.concatenate([trace.power for trace in traces])
    record = {"order": [p, 0, q], "max_input_lag_s": lag}
    beta, _, rank, _ = np.linalg.lstsq(xs, ys, rcond=None)
    if rank < width:
        return None, {**record, "status": "rank-deficient"}
    variance = float(np.mean((ys - xs @ beta) ** 2))
    if not np.isfinite(variance) or variance <= 0:
        return None, {**record, "status": "nonpositive variance"}
    models = [SARIMAX(trace.power, exog=trace.design[:, :width], order=(p, 0, q),
                      initialization="stationary") for trace in traces]
    reference = models[0]
    count = width + p + q + 1

    def objective(unconstrained: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            params = reference.transform_params(unconstrained)
            try:
                value = -sum(model.loglike(params) for model in models)
            except (np.linalg.LinAlgError, ValueError):
                value = np.inf
        return float(value) if np.isfinite(value) else 1e15

    start = reference.untransform_params(np.r_[beta, np.zeros(p + q), variance])
    if p or q:
        result = minimize(objective, start, method="L-BFGS-B", options={"maxiter": 250})
        if not result.success or result.fun >= 1e15:
            # A single-series warm start can escape a flat likelihood near AR/MA cancellation.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    longest = max(models, key=lambda model: model.nobs)
                    initial = longest.fit(disp=False, maxiter=100).params
                    if np.isfinite(initial).all():
                        start = reference.untransform_params(initial)
                        result = minimize(objective, start, method="L-BFGS-B", options={"maxiter": 250})
                except (np.linalg.LinAlgError, ValueError):
                    pass
        if not result.success or result.fun >= 1e15:
            return None, {**record, "status": "optimizer failure", "message": str(result.message)}
        start = result.x
    params = reference.transform_params(start)
    reference.update(params)
    transition = reference.ssm["transition"]
    radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    if radius >= 1 or not np.isfinite(radius):
        return None, {**record, "status": "unstable"}
    if len(ys) <= count + 1:
        return None, {**record, "status": "insufficient samples"}
    aic = 2 * (count + objective(start))
    aicc = aic + 2 * count * (count + 1) / (len(ys) - count - 1)
    selection = reference.ssm["selection"]
    process_cov = selection @ reference.ssm["state_cov"] @ selection.T
    design = reference.ssm["design"][0]
    try:
        initial_cov = solve_discrete_lyapunov(transition, process_cov)
    except np.linalg.LinAlgError:
        return None, {**record, "status": "invalid stationary covariance"}
    if not np.isfinite(initial_cov).all():
        return None, {**record, "status": "invalid stationary covariance"}
    model = {
        **record, "aicc": float(aicc), "parameters": dict(zip(reference.param_names, params.tolist())),
        "rate_scale_rps": RATE_SCALE, "power_scale_w": POWER_SCALE,
        "regression": params[:width].tolist(), "transition": transition.tolist(),
        "observation": design.tolist(), "process_covariance": process_cov.tolist(),
        "observation_variance": float(reference.ssm["obs_cov"][0, 0]),
        "initial_state": np.zeros(len(transition)).tolist(),
        "initial_covariance": initial_cov.tolist(),
        "spectral_radius": radius,
    }
    return model, {**record, "status": "fit", "aicc": model["aicc"], "spectral_radius": radius}


def forecast_trace(
    model: dict, trace: Trace, static: np.ndarray, *, command_column: str = "rate_rps",
) -> tuple[list[dict], list[dict]]:
    """Use the exported matrices for causal filtering and command-only rollouts."""
    a = np.array(model["transition"])
    z = np.array(model["observation"])
    q = np.array(model["process_covariance"])
    r = model["observation_variance"]
    state = np.array(model["initial_state"])
    covariance = np.array(model["initial_covariance"])
    beta = np.array(model["regression"])
    command_mean = trace.design[:, :len(beta)] @ beta
    arimax_scale = model["power_scale_w"]
    origins, rollout = [], []
    free_state = None
    for i, measured in enumerate(trace.power):
        if i == INITIAL_OBSERVATIONS:
            free_state = state.copy()
        if free_state is not None:
            row = trace.bins.iloc[i]
            rollout.append({
                "trial_id": trace.trial_id, "trace": trace.index, "bin": int(row["bin"]),
                command_column: row[command_column], "measured_w": measured * arimax_scale,
                "arimax_w": (command_mean[i] + z @ free_state) * arimax_scale,
                "persistence_w": trace.power[INITIAL_OBSERVATIONS - 1] * arimax_scale,
                "static_w": trace.design[i, :len(static)] @ static * arimax_scale,
            })
            free_state = a @ free_state
        if INITIAL_OBSERVATIONS <= i <= len(trace.power) - max(HORIZONS):
            future = state.copy()
            for h in range(1, max(HORIZONS) + 1):
                j = i + h - 1
                if h in HORIZONS:
                    origins.append({
                        "trial_id": trace.trial_id, "trace": trace.index,
                        "origin_bin": int(trace.bins["bin"].iloc[i]) - 1,
                        "target_bin": int(trace.bins["bin"].iloc[j]), "horizon_s": h,
                        "measured_w": trace.power[j] * arimax_scale,
                        "arimax_w": (command_mean[j] + z @ future) * arimax_scale,
                        "persistence_w": trace.power[i - 1] * arimax_scale,
                        "static_w": trace.design[j, :len(static)] @ static * arimax_scale,
                    })
                future = a @ future
        cross = covariance @ z
        variance = float(z @ cross + r)
        if variance <= 0 or not np.isfinite(variance):
            raise ValueError("invalid forecast innovation variance")
        state = a @ (state + cross / variance * (measured - command_mean[i] - z @ state))
        covariance = a @ (covariance - np.outer(cross, cross) / variance) @ a.T + q
    return origins, rollout


def score(
    traces: list[Trace], model: dict, static: np.ndarray, *, command_column: str = "rate_rps",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    forecasts, rollouts = [], []
    for trace in traces:
        forecast, rollout = forecast_trace(model, trace, static, command_column=command_column)
        forecasts.extend(forecast)
        rollouts.extend(rollout)
    return pd.DataFrame(forecasts), pd.DataFrame(rollouts)


def rmse(rows: pd.DataFrame, key: str) -> float:
    return float(np.sqrt(np.mean((rows[key] - rows["measured_w"]) ** 2)))


def fit_run(
    run_dir: Path, output_dir: Path, archived: bool = False, *, archived_model: str = DEFAULT_ARCHIVED_MODEL,
) -> dict:
    split, trials = load_manifest(run_dir, archived, archived_model=archived_model)
    train, train_bins = prepare_trials(run_dir, trials, [key for key in split if split[key] == "train"])
    selection, select_bins = ([], pd.DataFrame()) if archived else prepare_trials(
        run_dir, trials, [key for key in split if split[key] == "selection"],
    )
    static, _, _, _ = np.linalg.lstsq(np.vstack([t.design[:, :2] for t in train]),
                                       np.concatenate([t.power for t in train]), rcond=None)
    candidates = []
    models = []
    for lag in INPUT_LAGS:
        for p in range(3):
            for q in range(3):
                model, info = fit_candidate(train, p, q, lag)
                if model is not None:
                    try:
                        if selection:
                            forecasts, _ = score(selection, model, static)
                            errors = {str(h): rmse(rows, "arimax_w")
                                      for h, rows in forecasts.groupby("horizon_s")}
                            info.update(selection_rmse_w=errors,
                                        selection_mean_rmse_w=float(np.mean(list(errors.values()))))
                        models.append((info.get("selection_mean_rmse_w", 0.0), model["aicc"], model))
                    except ValueError as exc:
                        info.update(status="forecast failure", message=str(exc))
                candidates.append(info)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "candidates.json", {"candidates": candidates})
    if not models:
        raise RuntimeError("no ARIMAX candidate converged with a usable forecast")
    _, _, best = min(models, key=lambda item: item[:2])
    meta = read_json(run_dir / "meta.json")
    deployment = {name: meta.get(name) for name in ("model_id", "model_revision", "engine_version", "hardware")}
    if archived:
        engine = next(iter(trials.values()))["engine"]
        deployment.update(model_id=engine["model"]["model_id"], model_label=archived_model,
                          engine_version=meta.get("mistralrs"), hardware=meta.get("gpu"), engine=engine)
    train_rates = train_bins["rate_rps"]
    best.update({
        "kind": "arimax", "format_version": 1, "sample_period_s": 1.0,
        "run_id": meta.get("run_id", run_dir.name), "split": split, "archived_pilot": archived,
        "selection_rule": "training AICc" if archived else "mean 1/5/10 s selection RMSE, then training AICc",
        "regressor_order": ["constant", *[f"rate[k-{i}]" for i in range(best["max_input_lag_s"] + 1)]],
        "timing": {
            "rate": "Time-weighted commanded requests/s over bin k, divided by rate_scale_rps.",
            "observation": "power_w[k] = power_scale_w * (regression @ regressors[k] + observation @ state[k] + noise[k]).",
            "transition": "state[k+1] = transition @ state[k] + process_noise[k]; filter bin k only after observing its power.",
            "initialization": "Reset at each trace. Drop the first seven bins for complete input history. Filter ten observations before scoring.",
        },
        "static_regression": static.tolist(),
        "training_samples": sum(len(trace.power) for trace in train),
        "training_rate_range_rps": [round(float(train_rates.min()), 6), round(float(train_rates.max()), 6)],
        "deployment": deployment,
        "fit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "validation_horizons_s": list(HORIZONS),
        "dependencies": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
    })
    write_json(output_dir / "model.json", best)
    pd.concat([train_bins, select_bins], ignore_index=True).to_parquet(output_dir / "fit_bins.parquet", index=False)
    return best


def error_summary(rows: pd.DataFrame) -> dict:
    errors = {}
    for name in ("arimax", "persistence", "static"):
        pred = f"{name}_w"
        if not np.isfinite(rows[pred]).all():
            raise ValueError(f"nonfinite {name} predictions")
        errors[name] = {
            "rmse_w": rmse(rows, pred),
            "mae_w": float((rows[pred] - rows["measured_w"]).abs().mean()),
            "bias_w": float((rows[pred] - rows["measured_w"]).mean()),
        }
    return {"n": len(rows), **errors}


def validation_plot(
    rollouts: pd.DataFrame, forecasts: pd.DataFrame, path: Path, *,
    command_column: str = "rate_rps", command_label: str = "Requests/s",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trial_groups = list(rollouts.groupby("trial_id", sort=False))
    fig, axes = plt.subplots(len(trial_groups), 3, figsize=(15, 3.5 * len(trial_groups)),
                             squeeze=False, layout="constrained")
    for (trial, rows), (command, power, residual) in zip(trial_groups, axes, strict=True):
        command.set_title("Command")
        command.set_ylabel(f"{trial}\n{command_label}")
        power.set_title("Free-running predictions")
        power.set_ylabel("GPU power (W)")
        residual.set_title("5-second forecast residual")
        residual.set_ylabel("Measured − forecast (W)")
        for index, trace in rows.groupby("trace", sort=False):
            bins = trace["bin"] + 1
            command.step(bins, trace[command_column], where="pre", color="#487462")
            for col, name, color in (
                ("measured_w", "Measured", "#23333f"), ("arimax_w", "ARIMAX", "#d0643a"),
                ("persistence_w", "Persistence", "#81758e"), ("static_w", "Static", "#487462"),
            ):
                power.plot(bins, trace[col], label=name if index == rows["trace"].iloc[0] else None,
                           color=color, linewidth=1.2, alpha=0.8)
            rolling = forecasts[(forecasts["trial_id"] == trial) & (forecasts["trace"] == index)
                                & (forecasts["horizon_s"] == 5)]
            residual.plot(rolling["target_bin"] + 1, rolling["measured_w"] - rolling["arimax_w"],
                          color="#d0643a", linewidth=1.0)
        power.legend(ncol=2, frameon=False, fontsize=8)
        residual.axhline(0, color="#23333f", linewidth=0.7)
        for ax in (command, power, residual):
            ax.set_xlabel("Measurement time (s)")
            ax.grid(alpha=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def campaign_quality(run_dir: Path, trials: dict) -> dict:
    controls = pd.read_parquet(
        run_dir / "controls.parquet", columns=["trial_id", "phase", "attempted", "admitted", "dropped"],
        filters=[("phase", "==", "measure")],
    )
    counts = controls.groupby("trial_id")[["attempted", "admitted", "dropped"]].sum().to_dict("index")
    collector = run_dir / "collector.parquet"
    events = {}
    if collector.exists():
        diagnostics = pd.read_parquet(collector, columns=["trial_id", "event"])
        for trial, rows in diagnostics.groupby("trial_id"):
            events[trial] = {name: int(n) for name, n in rows["event"].value_counts().items()}
    return {
        trial: {
            "admission": counts[trial], "collector_events": events.get(trial, {}),
            "baseline": data["windows"]["baseline"], "cooldown": data["windows"]["cooldown"],
            "request_statuses": data["request_statuses"],
        }
        for trial, data in trials.items()
    }


def validate_run(
    run_dir: Path, output_dir: Path, archived: bool = False, *, archived_model: str = DEFAULT_ARCHIVED_MODEL,
) -> dict:
    split, trials = load_manifest(run_dir, archived, archived_model=archived_model)
    model = read_json(output_dir / "model.json")
    meta = read_json(run_dir / "meta.json")
    if (model["run_id"] != meta.get("run_id", run_dir.name) or model["split"] != split
            or model["archived_pilot"] != archived):
        raise ValueError("fitted model does not match the run and trial split")
    test_ids = [key for key in split if split[key] == "test"]
    test, bins = prepare_trials(run_dir, trials, test_ids)
    forecasts, rollouts = score(test, model, np.array(model["static_regression"]))
    pooled = {str(h): error_summary(rows) for h, rows in forecasts.groupby("horizon_s")}
    comparisons = {}
    for h, summary in pooled.items():
        baseline = min(("persistence", "static"), key=lambda name: summary[name]["rmse_w"])
        reference_rmse = summary[baseline]["rmse_w"]
        max_ratio = 0.95 if h == "5" else 1.05
        comparisons[h] = {
            "stronger_baseline": baseline, "required_max_rmse_ratio": max_ratio,
            "rmse_ratio": summary["arimax"]["rmse_w"] / reference_rmse if reference_rmse > 0 else None,
            "passed": summary["arimax"]["rmse_w"] <= max_ratio * reference_rmse,
        }
    test_qc = {}
    for trial in test_ids:
        trial_bins = bins[bins["trial_id"] == trial]
        data = trials[trial]
        test_qc[trial] = {
            "total_bins": len(trial_bins), "power_bins_flagged": int((~trial_bins["valid"]).sum()),
            "largest_power_gap_s": float(trial_bins["power_gap_s"].max()),
            "traces_scored": sum(trace.trial_id == trial for trace in test),
            "baseline": data["windows"]["baseline"],
            "cooldown": data["windows"]["cooldown"],
            "request_statuses": data.get("request_statuses"),
        }
    report = {
        "run_id": model["run_id"], "archived_pilot": archived,
        "deployment": model.get("deployment"),
        "order": model["order"], "max_input_lag_s": model["max_input_lag_s"],
        "rolling_pooled": pooled, "comparison_by_horizon": comparisons,
        "accepted": None if archived else all(row["passed"] for row in comparisons.values()),
        "rolling_by_trial": {
            str(trial): {str(h): error_summary(rows) for h, rows in group.groupby("horizon_s")}
            for trial, group in forecasts.groupby("trial_id")
        },
        "free_running_pooled": error_summary(rollouts),
        "free_running_by_trial": {
            str(trial): error_summary(rows) for trial, rows in rollouts.groupby("trial_id")
        },
        "held_out_quality": test_qc,
        "campaign_quality": None if archived else campaign_quality(run_dir, trials),
    }
    bins.to_parquet(output_dir / "validation_bins.parquet", index=False)
    forecasts.to_parquet(output_dir / "forecasts.parquet", index=False)
    rollouts.to_parquet(output_dir / "free_running.parquet", index=False)
    validation_plot(rollouts, forecasts, output_dir / "validation.png")
    write_json(output_dir / "validation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "validate"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archived-pilot", action="store_true",
                        help="use the two archived single-GPU arrival-rate trials")
    parser.add_argument("--archived-model", help=f"model label for the archived pilot (default: {DEFAULT_ARCHIVED_MODEL})")
    args = parser.parse_args()
    if args.archived_model is not None and not args.archived_pilot:
        parser.error("--archived-model requires --archived-pilot")
    archived_model = args.archived_model if args.archived_model is not None else DEFAULT_ARCHIVED_MODEL
    if args.command == "fit":
        result = fit_run(args.run_dir, args.output_dir, args.archived_pilot, archived_model=archived_model)
        print(f"ARIMAX{tuple(result['order'])}, input lags 0–{result['max_input_lag_s']} s")
        print(args.output_dir / "model.json")
    else:
        result = validate_run(args.run_dir, args.output_dir, args.archived_pilot, archived_model=archived_model)
        for h, errors in result["rolling_pooled"].items():
            line = ", ".join(f"{key} {errors[key]['rmse_w']:.2f} W"
                             for key in ("arimax", "persistence", "static"))
            print(f"{h} s RMSE  {line}")
        if result["accepted"] is not None:
            print("Passed validation threshold" if result["accepted"] else "Missed validation threshold")
        print(args.output_dir / "validation.json")


if __name__ == "__main__":
    main()
