"""Offline plots over a saved experiment run.

Reads only the parquet artifacts written by experiment.py. No imports from
plantapi. Set RUN_DIR below (None = newest run under data/runs) and run
`uv run python analysis/plot.py`. Figures land in <run_dir>/plots/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from fit import load_run, resolve_run_dir, segment_summary

RUN_DIR: str | Path | None = None  # None -> newest run under data/runs


def plot_trials(run_dir: str | Path, max_trials: int = 6) -> list[Path]:
    """Power/temp/throughput traces per trial with segment boundaries marked."""
    run_dir = Path(run_dir)
    data = load_run(run_dir)
    telemetry, requests, controls = data["telemetry"], data["requests"], data["controls"]
    if telemetry.empty:
        return []
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    outputs = []
    trial_ids = [t for t in dict.fromkeys(telemetry["trial_id"].dropna()) if t][:max_trials]
    for trial_id in trial_ids:
        rows = telemetry[telemetry["trial_id"] == trial_id]
        rows = rows.groupby("ts_perf", as_index=False).agg(
            power_w=("power_w", "sum"), temp_gpu_c=("temp_gpu_c", "mean")
        )
        t0 = rows["ts_perf"].min()
        req = requests[(requests["trial_id"] == trial_id) & (requests["status"] == "ok")] if not requests.empty else requests
        ctrl = controls[controls["trial_id"] == trial_id] if not controls.empty else controls

        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        axes[0].plot(rows["ts_perf"] - t0, rows["power_w"], color="tab:red")
        axes[0].set_ylabel("power [W]")
        axes[1].plot(rows["ts_perf"] - t0, rows["temp_gpu_c"], color="tab:blue")
        axes[1].set_ylabel("temp [C]")
        if not req.empty:
            req = req.assign(t=req["end_perf"] - t0)
            binned = req.groupby(req["t"].astype(int))["completion_tokens"].sum()
            axes[2].bar(binned.index, binned.values, width=1.0, color="tab:green", alpha=0.7)
        axes[2].set_ylabel("tokens/s")
        axes[2].set_xlabel("time since trial start [s]")
        for _, transition in ctrl.iterrows():
            for axis in axes:
                axis.axvline(transition["ts_perf"] - t0, color="black", alpha=0.15, linewidth=0.8)
        axes[0].set_title(trial_id)
        fig.tight_layout()
        path = plots_dir / f"trial_{trial_id.replace('/', '_')}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        outputs.append(path)
    return outputs


def plot_power_throughput(run_dir: str | Path) -> Path | None:
    """Steady-state scatter: mean power vs delivered throughput per segment."""
    run_dir = Path(run_dir)
    frame = segment_summary(run_dir)
    frame = frame[frame["phase"] == "measure"].dropna(subset=["power_mean_w", "tokens_per_s"])
    if frame.empty:
        return None
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 5))
    load = frame["concurrency"].fillna(frame["arrival_rate"])
    for level, group in frame.groupby(load):
        axis.scatter(group["tokens_per_s"], group["power_mean_w"], label=f"load={level:g}", alpha=0.75)
    axis.set_xlabel("tokens/s")
    axis.set_ylabel("mean power [W]")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    path = plots_dir / "power_vs_throughput.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


if __name__ == "__main__":
    target = resolve_run_dir(RUN_DIR)
    print(f"plotting run: {target}")
    for path in plot_trials(target):
        print(f"  wrote {path}")
    scatter = plot_power_throughput(target)
    if scatter:
        print(f"  wrote {scatter}")
