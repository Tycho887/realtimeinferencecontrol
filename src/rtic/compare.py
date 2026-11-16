from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compare_runs(run_dirs: list[str | Path], output_dir: str | Path | None = None) -> pd.DataFrame:
    frames = []
    for run_dir in map(Path, run_dirs):
        path = run_dir / "model_frame.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame["run_dir"] = str(run_dir)
        frames.append(frame)
    if not frames:
        raise ValueError("no model_frame.parquet files found")
    frame = pd.concat(frames, ignore_index=True, sort=False)
    frame = frame[frame["segment_label"] == "measure"]
    group_columns = ["model_label", "model_architecture", "model_quantization"]
    group_columns = [column for column in group_columns if column in frame.columns]
    summary = (
        frame.groupby(group_columns, dropna=False)
        .agg(
            trials=("trial_id", "nunique"),
            power_mean_w=("power_mean_w", "mean"),
            power_std_w=("power_mean_w", "std"),
            tokens_per_s=("tokens_per_s", "mean"),
            energy_wh=("energy_wh", "mean"),
            completion_tokens=("completion_tokens", "mean"),
            temp_mean_c=("temp_mean_c", "mean"),
            fan_mean_pct=("fan_mean_pct", "mean"),
            ttft_ms_mean=("ttft_ms_mean", "mean"),
            latency_ms_mean=("latency_ms_mean", "mean"),
        )
        .reset_index()
    )
    summary["tokens_per_joule"] = summary["tokens_per_s"] / summary["power_mean_w"]
    summary["tokens_per_wh"] = summary["completion_tokens"] / summary["energy_wh"].replace(0.0, np.nan)

    matched_columns = [
        column
        for column in ("concurrency", "arrival_rate", "prompt_tokens", "max_tokens", "temperature")
        if column in frame.columns
    ]
    matched = pd.DataFrame()
    if matched_columns:
        matched = (
            frame.groupby(group_columns + matched_columns, dropna=False)
            .agg(
                power_mean_w=("power_mean_w", "mean"),
                tokens_per_s=("tokens_per_s", "mean"),
                temp_mean_c=("temp_mean_c", "mean"),
            )
            .reset_index()
        )
    target_dir = Path(output_dir) if output_dir else Path(run_dirs[0])
    target_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(target_dir / "model_comparison.csv", index=False)
    if not matched.empty:
        matched.to_csv(target_dir / "model_comparison_matched.csv", index=False)
    return summary


def comparison_table(run_dirs: list[str | Path]) -> dict[str, Any]:
    summary = compare_runs(run_dirs)
    return {"rows": summary.to_dict(orient="records")}
