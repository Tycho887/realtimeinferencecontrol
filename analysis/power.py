"""One-second integration of timestamped GPU power samples."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


MAX_POWER_GAP_S = 0.25


def bin_power(power: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    """Interpolate bin edges using nearby samples and reject gaps over 250 ms."""
    samples = power.loc[np.isfinite(power["power_w"]) & np.isfinite(power["ts_perf"])]
    samples = samples.groupby("ts_perf", sort=True)["power_w"].mean()
    times = samples.index.to_numpy(dtype=float)
    watts = samples.to_numpy(dtype=float)
    rows = []
    for i, (left, right) in enumerate(zip(edges, edges[1:])):
        first = np.searchsorted(times, left, side="right") - 1
        last = np.searchsorted(times, right, side="left")
        value, gap = np.nan, np.nan
        if first >= 0 and last < len(times):
            gap = float(np.diff(times[first:last + 1]).max())
            if gap <= MAX_POWER_GAP_S:
                points = np.r_[left, times[first + 1:last], right]
                value = float(np.trapezoid(np.interp(points, times, watts), points))
        rows.append({"bin": i, "start_perf": left, "power_w": value,
                     "power_gap_s": gap, "valid": np.isfinite(value)})
    return pd.DataFrame(rows)


CONDITIONS = (
    ("background", "Server off"),
    ("loaded_idle", "Model loaded, idle"),
    ("concurrency_1", "1 concurrent request"),
    ("concurrency_2", "2 concurrent requests"),
    ("concurrency_4", "4 concurrent requests"),
)
EXPECTED_PHASES = {
    "background_pre", "background_post", "loaded_idle",
    "concurrency_1", "concurrency_2", "concurrency_4",
}


def summarize_power(telemetry: pd.DataFrame, windows: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Summarize all valid bins and compare each block with its paired background."""
    if not windows:
        return pd.DataFrame(), {"conditions": {}, "windows": [], "paired": []}
    sets = []
    stats = []
    for w in windows:
        phase = w["phase"]
        rows = telemetry.loc[(telemetry["block"] == w["block"]) & (telemetry["phase"] == phase)]
        edges = w["start_perf"] + np.arange(w["duration_s"] + 1)
        bins = bin_power(rows, edges)
        condition = "background" if phase.startswith("background_") else phase
        bins["condition"] = condition
        bins["block"] = w["block"]
        sets.append(bins)
        scored = rows.loc[(rows["ts_perf"] >= edges[0]) & (rows["ts_perf"] < edges[-1])]
        stats.append({
            **w,
            "condition": condition,
            "valid_bins": int(bins["valid"].sum()),
            "mean_w": bins["power_w"].mean(),
            "mean_util_pct": scored["util_gpu_pct"].mean(),
            "mean_temp_c": scored["temp_gpu_c"].mean(),
            "peak_mem_mib": scored["mem_used_mib"].max(),
        })
    frame = pd.concat(sets, ignore_index=True)
    summary = {}
    for condition, _ in CONDITIONS:
        bins = frame.loc[frame["condition"] == condition, "power_w"].dropna()
        if bins.empty:
            continue
        stats_for_condition = [w for w in stats if w["condition"] == condition]
        mean_w = float(bins.mean())
        var_w2 = float(bins.var(ddof=1))
        # Each window contributes in proportion to its scored duration.
        def mean_of_windows(metric: str) -> float:
            values = [(w[metric], w["duration_s"]) for w in stats_for_condition if np.isfinite(w[metric])]
            if not values:
                return np.nan
            return sum(value * duration for value, duration in values) / sum(duration for _, duration in values)

        n_completed = sum(w.get("completed_in_window", 0) for w in stats_for_condition)
        seconds = sum(w["duration_s"] for w in stats_for_condition)
        summary[condition] = {
            "mean_w": mean_w, "variance_w2": var_w2, "std_w": float(np.sqrt(var_w2)),
            "valid_bins": len(bins), "mean_util_pct": mean_of_windows("mean_util_pct"),
            "mean_temp_c": mean_of_windows("mean_temp_c"),
            "peak_mem_mib": max(w["peak_mem_mib"] for w in stats_for_condition),
            "throughput_rps": n_completed / seconds if condition.startswith("concurrency_") else None,
        }
    report = {"conditions": summary, "windows": stats, "paired": []}
    for block in sorted({w["block"] for w in stats}):
        phases = {w["phase"]: w for w in stats if w["block"] == block}
        if not {"background_pre", "background_post"} <= phases.keys():
            continue
        pre = phases["background_pre"]["mean_w"]
        post = phases["background_post"]["mean_w"]
        baseline = (pre + post) / 2.0
        report["paired"].append({
            "block": block, "baseline_w": baseline, "drift_w": post - pre,
            "increments_w": {name: phases[name]["mean_w"] - baseline
                             for name, _ in CONDITIONS[1:] if name in phases},
        })
    return frame, report


def campaign_issues(metadata: dict, report: dict) -> list[str]:
    issues = []
    for w in report["windows"]:
        label = f"block {w['block']} {w['phase']}"
        if w["valid_bins"] < 0.9 * w["duration_s"]:
            issues.append(f"{label} has only {w['valid_bins']}/{w['duration_s']} valid power bins.")
        if w["phase"].startswith("concurrency_") and (
            w["completed_in_window"] < 1 or w["admitted"] != w["successful_with_output"]
            or w["peak_in_flight"] != w["concurrency"] or w["warnings"]
        ):
            issues.append(f"{label} has incomplete request results.")
    counts = Counter((w["block"], w["phase"]) for w in report["windows"])
    phases = {"background_pre"} if metadata["background_only"] else EXPECTED_PHASES
    expected = {(block, phase) for block in (1, 2, 3) for phase in phases}
    if counts.keys() != expected or any(n != 1 for n in counts.values()):
        issues.append(f"The campaign contains {len(counts)}/{len(expected)} distinct measurement windows.")
    if metadata.get("error"):
        issues.append(metadata["error"])
    return issues


def report_text(metadata: dict, report: dict, issues: list[str]) -> str:
    mode = "Background only" if metadata["background_only"] else "Complete"
    if issues:
        mode = "Incomplete"
    lines = [
        "# RTX 3080 power campaign", "",
        f"**{mode}.** Llama 3.1 8B Instruct Q4_K_M and the normal desktop workload.",
        "Power is NVML-reported device power. The table uses one-second bins across runs.", "",
        "| Condition | Mean W | Variance W² | SD W | Valid bins | GPU util. | Requests/s | Increase W [range] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    increases = {
        name: [b["increments_w"][name] for b in report["paired"]
               if name in b["increments_w"] and np.isfinite(b["increments_w"][name])]
        for name, _ in CONDITIONS
    }
    for name, label in CONDITIONS:
        if name not in report["conditions"]:
            continue
        row = report["conditions"][name]
        throughput = row["throughput_rps"]
        throughput_text = "—" if throughput is None else f"{throughput:.2f}"
        values = increases[name]
        increment = f"{np.mean(values):+.2f} [{min(values):+.2f}, {max(values):+.2f}]" if values else "—"
        lines.append(f"| {label} | {row['mean_w']:.2f} | {row['variance_w2']:.2f} | "
                     f"{row['std_w']:.2f} | {row['valid_bins']} | {row['mean_util_pct']:.1f}% | "
                     f"{throughput_text} | {increment} |")
    if report["paired"]:
        drift = ", ".join(f"{b['drift_w']:+.2f} W" for b in report["paired"])
        lines.extend(["", "Each block uses the average of its pre- and post-run server-off means as zero. "
                      f"Post-minus-pre background drift by block was {drift}. "
                      "The blocks are the units of replication."])
        primary = increases["concurrency_4"]
        if primary:
            lines.append("The zero hypothesis is no sustained increase at four concurrent requests.")
            lines.append(f"The four-request condition increased power in "
                         f"{sum(value > 0 for value in primary)}/{len(primary)} blocks.")
    lines.extend(["", "[Power plot](power.png) · [Raw measurements](raw/)", ""])
    if issues:
        lines.extend(["## Collection issues", "", *(f"- {issue}" for issue in issues), ""])
    return "\n".join(lines)


def plot_power(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [(n, label) for n, label in CONDITIONS if n in report["conditions"]]
    state = report["conditions"]
    paired = bool(report["paired"]) and len(present) > 1
    fig, axes = plt.subplots(1, 2 if paired else 1, figsize=(11 if paired else 6, 4),
                             squeeze=False, layout="constrained")
    absolute = axes[0][0]
    ys = np.arange(len(present))
    absolute.errorbar([state[n]["mean_w"] for n, _ in present], ys,
                      xerr=np.nan_to_num([state[n]["std_w"] for n, _ in present]), fmt="o", capsize=4,
                      color="#235a69")
    absolute.set_yticks(ys, [label for _, label in present])
    absolute.invert_yaxis()
    absolute.set_xlabel("Reported GPU power (W)")
    absolute.set_title("Mean ± one-second standard deviation")
    if paired:
        increment = axes[0][1]
        loaded = [(n, label) for n, label in present if n != "background"]
        for i, (name, _) in enumerate(loaded):
            values = [b["increments_w"][name] for b in report["paired"]
                      if name in b["increments_w"] and np.isfinite(b["increments_w"][name])]
            if values:
                increment.scatter(values, [i] * len(values), color="#2f7668", alpha=0.7)
                increment.scatter([np.mean(values)], [i], marker="D", color="#b65d3f", zorder=3)
        increment.axvline(0, color="#60656a", linewidth=0.8)
        increment.set_yticks(range(len(loaded)), [label for _, label in loaded])
        increment.invert_yaxis()
        increment.set_xlabel("Increase above paired background (W)")
        increment.set_title("Individual blocks and mean")
    for ax in axes[0]:
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(run_dir: Path) -> list[str]:
    raw = run_dir / "raw"
    metadata = json.loads((raw / "meta.json").read_text(encoding="utf-8"))
    columns = ["phase", "block", "power_w", "ts_perf", "util_gpu_pct", "temp_gpu_c", "mem_used_mib"]
    table_path = raw / "telemetry.parquet"
    table = pd.read_parquet(table_path) if table_path.exists() else pd.DataFrame()
    table = table.reindex(columns=columns)
    _, report = summarize_power(table, metadata["windows"])
    issues = campaign_issues(metadata, report)
    (run_dir / "summary.md").write_text(report_text(metadata, report, issues), encoding="utf-8")
    plot_power(report, run_dir / "power.png")
    return issues


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate a saved power campaign report.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    for issue in write_report(args.run_dir):
        print(issue)
