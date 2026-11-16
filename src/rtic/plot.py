from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .store import read_json


def _trial_info(run_dir: Path, trial_id: str) -> dict:
    return read_json(run_dir / "raw" / trial_id / "trial.json")


def plot_trial(run_dir: str | Path, trial_id: str | None = None, max_trials: int = 6) -> list[Path]:
    run_dir = Path(run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    frame = pd.read_parquet(run_dir / "windowed.parquet")
    if frame.empty:
        return []
    trial_ids = [trial_id] if trial_id else list(dict.fromkeys(frame["trial_id"]))[:max_trials]
    outputs = []
    for current in trial_ids:
        data = frame[frame["trial_id"] == current].sort_values("t_rel_s")
        if data.empty:
            continue
        info = _trial_info(run_dir, current)

        def series(name: str):
            if name in data.columns:
                return data[name]
            return pd.Series(float("nan"), index=data.index)

        fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        axes[0].plot(data["t_rel_s"], series("power_w"), color="tab:red", label="power W")
        if "power_instant_w" in data.columns:
            axes[0].plot(data["t_rel_s"], data["power_instant_w"], color="tab:orange", alpha=0.6, label="instant W")
        axes[0].set_ylabel("power [W]")
        axes[0].legend(loc="upper right")
        axes[1].plot(data["t_rel_s"], series("temp_gpu_c"), color="tab:blue", label="GPU temp")
        axes[1].set_ylabel("temp [C]")
        axes[1].legend(loc="upper right")
        axes[2].plot(data["t_rel_s"], series("tokens_per_s"), color="tab:green", label="tokens/s")
        axes[2].set_ylabel("tokens/s (batch)")
        axes[2].legend(loc="upper right")
        axes[3].plot(data["t_rel_s"], series("mistralrs_sequences_running"), color="tab:purple", label="running")
        axes[3].plot(data["t_rel_s"], series("mistralrs_sequences_waiting"), color="tab:gray", label="waiting")
        axes[3].set_ylabel("sequences")
        axes[3].set_xlabel("time since measurement start [s]")
        axes[3].legend(loc="upper right")
        for axis in axes:
            for segment in info.get("windows", {}).get("measure", {}).get("segments", []):
                start = segment["start_perf"] - info["windows"]["measure"]["start_perf"]
                axis.axvline(start, color="black", alpha=0.15, linewidth=0.8)
        model = info["engine"]["model"]["label"]
        axes[0].set_title(f"{model} / {current} / {info['trial']['segments'][0]['mode']}")
        fig.tight_layout()
        path = plots_dir / f"trial_{current}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        outputs.append(path)
    return outputs


def plot_power_throughput(run_dir: str | Path) -> Path | None:
    run_dir = Path(run_dir)
    frame = pd.read_parquet(run_dir / "model_frame.parquet")
    if frame.empty:
        return None
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 5))
    for model, group in frame.groupby("model_label"):
        axis.scatter(group["tokens_per_s"], group["power_mean_w"], label=model, alpha=0.75)
    axis.set_xlabel("tokens/s")
    axis.set_ylabel("mean power [W]")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    path = plots_dir / "power_vs_throughput.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_comparison(run_dirs: list[str | Path], output: str | Path) -> Path:
    frames = []
    for run_dir in map(Path, run_dirs):
        path = run_dir / "model_frame.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise ValueError("no model_frame.parquet files found")
    frame = pd.concat(frames, ignore_index=True, sort=False)
    plots_dir = Path(output) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 5))
    for model, group in frame.groupby("model_label"):
        axis.scatter(group["tokens_per_s"], group["power_mean_w"], label=model, alpha=0.75)
    axis.set_xlabel("tokens/s")
    axis.set_ylabel("mean power [W]")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    path = plots_dir / "model_comparison_power_vs_throughput.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
