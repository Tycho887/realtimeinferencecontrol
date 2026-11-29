"""Offline model fits over a saved experiment run.

Reads only the parquet/meta.json artifacts written by experiment.py. No imports
from plantapi. Set RUN_DIR below (None = newest run under data/runs) and run
`uv run python analysis/fit.py`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

RUN_DIR: str | Path | None = None  # None -> newest run under data/runs


def resolve_run_dir(run_dir: str | Path | None = None) -> Path:
    if run_dir is not None:
        return Path(run_dir)
    root = Path(__file__).resolve().parent.parent / "data" / "runs"
    runs = []
    for path in root.iterdir():
        meta = path / "meta.json"
        if not path.is_dir() or not meta.exists():
            continue
        try:
            if "plant_config" in json.loads(meta.read_text()):
                runs.append(path)
        except ValueError:
            continue
    if not runs:
        raise FileNotFoundError(f"no experiment.py runs under {root}")
    return max(runs, key=lambda path: path.stat().st_mtime)


def load_run(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    data: dict[str, Any] = {}
    for name in ("telemetry", "metrics", "requests", "controls"):
        path = run_dir / f"{name}.parquet"
        data[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    meta_path = run_dir / "meta.json"
    data["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return data


def _write_json(run_dir: Path, name: str, payload: dict[str, Any]) -> None:
    (run_dir / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def segment_summary(run_dir: str | Path) -> pd.DataFrame:
    """One row per (trial_id, phase, segment_label): mean power/temp/util + throughput."""
    data = load_run(run_dir)
    telemetry = data["telemetry"]
    requests = data["requests"]
    controls = data["controls"]
    if telemetry.empty or controls.empty:
        return pd.DataFrame()
    keys = ["trial_id", "phase", "segment_label"]
    per_ts = (
        telemetry.groupby(keys + ["ts_perf"], as_index=False)["power_w"].sum()
    )
    env = per_ts.groupby(keys, as_index=False).agg(power_mean_w=("power_w", "mean"))
    extra = telemetry.groupby(keys, as_index=False).agg(
        temp_mean_c=("temp_gpu_c", "mean"),
        util_gpu_mean_pct=("util_gpu_pct", "mean"),
        clock_sm_mean_mhz=("clock_sm_mhz", "mean"),
    )
    summary = env.merge(extra, on=keys, how="left")
    if not requests.empty:
        ok = requests[requests["status"] == "ok"]
        if not ok.empty:
            req = ok.groupby(keys, as_index=False).agg(
                completion_tokens=("completion_tokens", "sum"),
                ttft_mean_ms=("ttft_s", lambda s: 1000.0 * float(np.nanmean(s))),
                first_start=("start_perf", "min"),
                last_end=("end_perf", "max"),
            )
            span = (req["last_end"] - req["first_start"]).clip(lower=1e-6)
            req["tokens_per_s"] = req["completion_tokens"] / span
            summary = summary.merge(
                req[keys + ["completion_tokens", "ttft_mean_ms", "tokens_per_s"]], on=keys, how="left"
            )
    ctrl = controls.groupby(["trial_id", "segment_label"], as_index=False).agg(
        mode=("mode", "first"),
        concurrency=("concurrency", "first"),
        arrival_rate=("arrival_rate", "first"),
        prompt_tokens=("prompt_tokens", "first"),
        max_tokens=("max_tokens", "first"),
    )
    return summary.merge(ctrl, on=["trial_id", "segment_label"], how="left")


def fit_greybox(run_dir: str | Path) -> dict[str, Any]:
    """Static linear model: mean power ~ throughput + load factors."""
    run_dir = Path(run_dir)
    frame = segment_summary(run_dir)
    frame = frame[frame["phase"] == "measure"].dropna(subset=["power_mean_w", "tokens_per_s"])
    if frame.empty:
        raise ValueError("no steady-state rows for greybox fit")
    columns = [
        c
        for c in ("tokens_per_s", "concurrency", "arrival_rate", "prompt_tokens", "temp_mean_c")
        if c in frame.columns and frame[c].notna().any()
    ]
    values = np.column_stack([frame[c].to_numpy(dtype=float) for c in columns])
    y = frame["power_mean_w"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(values)), values])
    params, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ params
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    payload = {
        "kind": "greybox_static",
        "features": columns,
        "intercept": float(params[0]),
        "coefficients": {c: float(v) for c, v in zip(columns, params[1:], strict=True)},
        "n": int(len(frame)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
        "rmse_w": float(np.sqrt(np.mean(residual**2))),
    }
    _write_json(run_dir, "fit_greybox.json", payload)
    return payload


def fit_step_response(run_dir: str | Path, max_fit_s: float = 60.0) -> dict[str, Any]:
    """First-order tau/delay fit of power and temperature at each segment transition."""
    run_dir = Path(run_dir)
    data = load_run(run_dir)
    telemetry, controls = data["telemetry"], data["controls"]
    if telemetry.empty or controls.empty:
        raise ValueError("no telemetry/controls for step-response fit")
    results = []
    for trial_id, ctrl in controls[controls["phase"] == "measure"].groupby("trial_id"):
        ctrl = ctrl.sort_values("ts_perf")
        rows = telemetry[telemetry["trial_id"] == trial_id]
        if rows.empty:
            continue
        rows = rows.groupby("ts_perf", as_index=False).agg(
            power_w=("power_w", "sum"), temp_gpu_c=("temp_gpu_c", "mean")
        )
        starts = list(ctrl["ts_perf"])
        labels = list(ctrl["segment_label"])
        for index in range(1, len(ctrl)):
            start = starts[index]
            end = starts[index + 1] if index + 1 < len(starts) else start + max_fit_s
            pre = rows[(rows["ts_perf"] >= start - 5.0) & (rows["ts_perf"] < start)]
            post = rows[(rows["ts_perf"] >= start) & (rows["ts_perf"] < end)]
            if pre.empty or len(post) < 8:
                continue
            for variable, threshold in (("power_w", 3.0), ("temp_gpu_c", 0.5)):
                p0 = float(pre[variable].tail(10).mean())
                p1 = float(post[variable].tail(10).mean())
                if abs(p1 - p0) < threshold:
                    continue
                fit_rows = post.head(max(8, int(max_fit_s * 20)))
                t = (fit_rows["ts_perf"] - start).to_numpy(dtype=float)
                y = fit_rows[variable].to_numpy(dtype=float)
                bins = np.floor(t / 0.25).astype(int)
                grouped = pd.DataFrame({"bin": bins, "t": t, "y": y}).groupby("bin").mean()
                t = grouped["t"].to_numpy(dtype=float)
                y = grouped["y"].to_numpy(dtype=float)

                def model(time_s: np.ndarray, tau: float, delay: float) -> np.ndarray:
                    response = 1.0 - np.exp(-np.clip(time_s - delay, 0.0, None) / max(tau, 1e-3))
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
                except Exception:
                    continue
                prediction = model(t, *popt)
                ss_res = float(np.sum((y - prediction) ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                results.append(
                    {
                        "trial_id": trial_id,
                        "variable": variable,
                        "from_segment": labels[index - 1],
                        "to_segment": labels[index],
                        "p0": p0,
                        "p1": p1,
                        "tau_s": float(popt[0]),
                        "delay_s": float(popt[1]),
                        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                        "samples": int(len(t)),
                    }
                )
    payload = {"kind": "step_response", "responses": results}
    _write_json(run_dir, "fit_step_response.json", payload)
    return payload


def fit_arimax(run_dir: str | Path, max_p: int = 2, max_q: int = 2, max_d: int = 1) -> dict[str, Any]:
    """ARIMAX of sampled GPU power with workload exogenous variables."""
    run_dir = Path(run_dir)
    data = load_run(run_dir)
    telemetry, controls = data["telemetry"], data["controls"]
    if telemetry.empty:
        raise ValueError("no telemetry for ARIMAX fit")
    frame = telemetry.groupby(["trial_id", "ts_perf"], as_index=False).agg(
        power_w=("power_w", "sum"),
        util_gpu_pct=("util_gpu_pct", "mean"),
        segment_label=("segment_label", "first"),
        phase=("phase", "first"),
    )
    frame = frame[frame["phase"] == "measure"]
    if not controls.empty:
        exog_map = controls.groupby(["trial_id", "segment_label"], as_index=False).agg(
            concurrency=("concurrency", "first"), arrival_rate=("arrival_rate", "first")
        )
        frame = frame.merge(exog_map, on=["trial_id", "segment_label"], how="left")
    frame = frame.dropna(subset=["power_w"]).sort_values(["trial_id", "ts_perf"])
    frame["t_rel_s"] = frame.groupby("trial_id")["ts_perf"].transform(lambda s: s - s.min())
    exog = [
        c
        for c in ("concurrency", "arrival_rate", "util_gpu_pct")
        if c in frame.columns and frame[c].notna().any()
    ]
    frame = frame.dropna(subset=exog)
    if len(frame) < 50:
        raise ValueError("not enough samples for ARIMAX fit")
    trials = list(dict.fromkeys(frame["trial_id"]))
    split = max(1, int(len(trials) * 0.8))
    train = frame[frame["trial_id"].isin(set(trials[:split]))]
    test = frame[~frame["trial_id"].isin(set(trials[:split]))]
    if len(test) < 5:
        test = frame.iloc[-max(5, len(frame) // 5):]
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
                        fitted = ARIMA(
                            endog, exog=exog_train, order=(p, d, q), trend="c" if d == 0 else "n"
                        ).fit()
                        results.append({"order": [p, d, q], "aic": float(fitted.aic), "fit": fitted})
                    except Exception:
                        continue
    if not results:
        raise RuntimeError("all ARIMAX fits failed")
    best = min(results, key=lambda item: item["aic"])
    fitted = best["fit"]
    rmse = None
    if len(test) > 0 and exog:
        try:
            pred = fitted.forecast(steps=len(test), exog=test[exog].astype(float))
            rmse = float(np.sqrt(np.mean((pred.to_numpy() - test["power_w"].to_numpy()) ** 2)))
        except Exception:
            rmse = None
    residual = fitted.resid.dropna()
    ljung = acorr_ljungbox(residual, lags=[min(10, max(1, len(residual) // 5))], return_df=True)
    payload = {
        "kind": "arimax",
        "order": best["order"],
        "aic": best["aic"],
        "exog": exog,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_rmse_w": rmse,
        "params": {str(k): float(v) for k, v in fitted.params.items()},
        "ljung_box_pvalue": float(ljung["lb_pvalue"].iloc[-1]) if len(ljung) else None,
        "candidate_count": len(results),
    }
    _write_json(run_dir, "fit_arimax.json", payload)
    return payload


if __name__ == "__main__":
    target = resolve_run_dir(RUN_DIR)
    print(f"fitting run: {target}")
    for fit in (fit_greybox, fit_step_response, fit_arimax):
        try:
            payload = fit(target)
            print(f"  {fit.__name__}: ok ({payload['kind']})")
        except Exception as exc:
            print(f"  {fit.__name__}: skipped ({exc!r})")
