from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

from .store import read_json, write_json


def _load_windowed(run_dir: Path, model_label: str | None) -> pd.DataFrame:
    frame = pd.read_parquet(run_dir / "windowed.parquet")
    if model_label:
        frame = frame[frame["model_label"] == model_label]
    return frame


def _exog_columns(frame: pd.DataFrame) -> list[str]:
    candidates = [
        "concurrency",
        "arrival_rate",
        "prompt_tokens",
        "max_tokens",
        "temperature",
        "tokens_per_s",
        "running_mean",
        "waiting_mean",
    ]
    return [column for column in candidates if column in frame.columns and frame[column].notna().any()]


def fit_arimax(
    run_dir: str | Path,
    model_label: str | None = None,
    max_p: int = 2,
    max_q: int = 2,
    max_d: int = 1,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    frame = _load_windowed(run_dir, model_label)
    if frame.empty:
        raise ValueError("no windowed data")
    frame = frame.dropna(subset=["power_w"])
    exog = _exog_columns(frame)
    frame = frame.dropna(subset=exog)
    if frame.empty:
        raise ValueError("no complete rows for ARIMAX")
    frame = frame.sort_values(["trial_id", "t_rel_s"]).reset_index(drop=True)
    trials = list(dict.fromkeys(frame["trial_id"]))
    split = max(1, int(len(trials) * 0.8))
    train_trials = set(trials[:split])
    train = frame[frame["trial_id"].isin(train_trials)]
    test = frame[~frame["trial_id"].isin(train_trials)]
    if len(test) < 5:
        test = frame.iloc[-max(5, len(frame) // 5) :]
        train = frame.iloc[: len(frame) - len(test)]

    endog = train["power_w"].astype(float)
    exog_train = train[exog].astype(float) if exog else None
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    if p == 0 and q == 0 and d == 0:
                        continue
                    try:
                        model = ARIMA(
                            endog,
                            exog=exog_train,
                            order=(p, d, q),
                            trend="c" if d == 0 else "n",
                        )
                        fitted = model.fit()
                        results.append(
                            {
                                "order": [p, d, q],
                                "aic": float(fitted.aic),
                                "bic": float(fitted.bic),
                                "fit": fitted,
                            }
                        )
                    except Exception:
                        continue
    if not results:
        raise RuntimeError("all ARIMAX fits failed")
    best = min(results, key=lambda item: item["aic"])
    fitted = best["fit"]
    forecast = None
    rmse = None
    if len(test) > 0 and exog:
        try:
            pred = fitted.forecast(steps=len(test), exog=test[exog].astype(float))
            rmse = float(np.sqrt(np.mean((pred.to_numpy() - test["power_w"].to_numpy()) ** 2)))
            forecast = [float(value) for value in pred.to_numpy()[:10]]
        except Exception:
            rmse = None
    residual = fitted.resid.dropna()
    ljung = acorr_ljungbox(residual, lags=[min(10, max(1, len(residual) // 5))], return_df=True)
    pvalue = float(ljung["lb_pvalue"].iloc[-1]) if len(ljung) else None
    params = {str(key): float(value) for key, value in fitted.params.items()}
    pvalues = {str(key): float(value) for key, value in fitted.pvalues.items()}
    payload = {
        "kind": "arimax",
        "model_label": model_label,
        "order": best["order"],
        "aic": best["aic"],
        "bic": best["bic"],
        "exog": exog,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_rmse_w": rmse,
        "forecast_head": forecast,
        "params": params,
        "pvalues": pvalues,
        "ljung_box_pvalue": pvalue,
        "candidate_count": len(results),
    }
    write_json(run_dir / "fit_arimax.json", payload)
    return payload


def _linear_power(params: np.ndarray, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = np.column_stack([frame[column].to_numpy(dtype=float) for column in columns])
    return params[0] + values @ params[1:]


def fit_greybox(run_dir: str | Path, model_label: str | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    frame = pd.read_parquet(run_dir / "model_frame.parquet")
    if model_label:
        frame = frame[frame["model_label"] == model_label]
    frame = frame[frame["segment_label"] == "measure"].copy()
    frame = frame.dropna(subset=["power_mean_w", "tokens_per_s"])
    if frame.empty:
        raise ValueError("no steady-state rows for greybox fit")
    columns = []
    for column in ("tokens_per_s", "running_mean", "prompt_tokens", "temperature", "temp_mean_c"):
        if column in frame.columns and frame[column].notna().any():
            columns.append(column)
    values = np.column_stack([frame[column].to_numpy(dtype=float) for column in columns])
    y = frame["power_mean_w"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(values)), values])
    params, *_ = np.linalg.lstsq(design, y, rcond=None)
    prediction = design @ params
    residual = y - prediction
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    payload = {
        "kind": "greybox_static",
        "model_label": model_label,
        "features": columns,
        "intercept": float(params[0]),
        "coefficients": {column: float(value) for column, value in zip(columns, params[1:], strict=True)},
        "n": int(len(frame)),
        "r2": r2,
        "rmse_w": float(np.sqrt(np.mean(residual**2))),
        "power_mean_w": float(y.mean()),
    }
    write_json(run_dir / "fit_greybox.json", payload)
    return payload


def fit_step_response(
    run_dir: str | Path,
    model_label: str | None = None,
    max_fit_s: float = 60.0,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    telemetry = pd.read_parquet(run_dir / "telemetry.parquet")
    if model_label:
        telemetry = telemetry[telemetry["model_label"] == model_label]
    telemetry = telemetry[telemetry.get("source") == "nvml"] if "source" in telemetry.columns else telemetry
    results = []
    raw_dir = run_dir / "raw"
    for trial_dir in sorted(path for path in raw_dir.iterdir() if path.is_dir()):
        info_path = trial_dir / "trial.json"
        if not info_path.exists():
            continue
        info = read_json(info_path)
        trial_id = info["trial"]["trial_id"]
        windows = info.get("windows", {}).get("measure", {}).get("segments", [])
        if len(windows) < 2:
            continue
        trial_rows = telemetry[telemetry["trial_id"] == trial_id]
        if trial_rows.empty:
            continue
        for index in range(1, len(windows)):
            previous = windows[index - 1]
            current = windows[index]
            start = float(current["start_perf"])
            end = float(current["end_perf"])
            pre = trial_rows[
                (trial_rows["ts_perf"] >= max(previous["start_perf"], start - 5.0))
                & (trial_rows["ts_perf"] < start)
            ]
            post = trial_rows[(trial_rows["ts_perf"] >= start) & (trial_rows["ts_perf"] < end)]
            if pre.empty or post.empty:
                continue
            for variable in ("power_w", "temp_gpu_c"):
                if variable not in pre.columns or variable not in post.columns:
                    continue
                p0 = float(pre[variable].tail(10).mean())
                p1 = float(post[variable].tail(10).mean())
                if abs(p1 - p0) < (3.0 if variable == "power_w" else 0.5):
                    continue
                fit_rows = post.head(max(1, int(max_fit_s * 20)))
                t = (fit_rows["ts_perf"] - start).to_numpy(dtype=float)
                y = fit_rows[variable].to_numpy(dtype=float)
                if len(t) > 4:
                    bins = np.floor(t / 0.25).astype(int)
                    frame = pd.DataFrame({"bin": bins, "t": t, "y": y})
                    grouped = frame.groupby("bin").agg(t=("t", "mean"), y=("y", "mean"))
                    t = grouped["t"].to_numpy(dtype=float)
                    y = grouped["y"].to_numpy(dtype=float)

                def model(time: np.ndarray, tau: float, delay: float) -> np.ndarray:
                    response = 1.0 - np.exp(-np.clip(time - delay, 0.0, None) / max(tau, 1e-3))
                    return p0 + (p1 - p0) * response

                try:
                    popt, _ = curve_fit(
                        model,
                        t,
                        y,
                        p0=[5.0 if variable == "power_w" else 30.0, 0.0],
                        bounds=([0.01, 0.0], [600.0, 5.0]),
                        maxfev=40000,
                    )
                    prediction = model(t, *popt)
                    ss_res = float(np.sum((y - prediction) ** 2))
                    ss_tot = float(np.sum((y - y.mean()) ** 2))
                    results.append(
                        {
                            "trial_id": trial_id,
                            "variable": variable,
                            "from_segment": previous["label"],
                            "to_segment": current["label"],
                            "p0": p0,
                            "p1": p1,
                            "tau_s": float(popt[0]),
                            "delay_s": float(popt[1]),
                            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                            "samples": int(len(t)),
                        }
                    )
                except Exception:
                    continue
    payload = {"kind": "step_response", "model_label": model_label, "responses": results}
    write_json(run_dir / "fit_step_response.json", payload)
    return payload
