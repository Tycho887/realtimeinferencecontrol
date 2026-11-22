"""Reports for control experiments and scored agent workloads."""
from __future__ import annotations

from pathlib import Path
import hashlib
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .store import read_json, trial_dirs, write_json


def fit_arx_demo(windowed: pd.DataFrame) -> list[dict]:
    results = []
    if "control_axis" not in windowed:
        return results
    for (model, axis), source in windowed.dropna(subset=["control_axis"]).groupby(["model_label", "control_axis"]):
        for output in ("power_w", "stream_chunks_per_s"):
            if output not in source:
                continue
            parts = []
            for tid, trial in source.groupby("trial_id"):
                trial = trial.sort_values("t_rel_s").copy()
                trial = trial[trial.duration_s >= .95]
                trial["previous_y"] = trial[output].shift()
                trial["previous_u"] = trial[axis].shift()
                parts.append(trial.dropna(subset=[output, "previous_y", "previous_u"]))
            data = pd.concat(parts, ignore_index=True)
            train, test = data[data.rep == 1], data[data.rep == 2]
            row = {"model_label": model, "input": axis, "output": output,
                   "n_train": len(train), "n_test": len(test),
                   "kind": "ARX(1), one-step conditional on previous observed output"}
            if len(train) < 10 or len(test) < 10:
                results.append({**row, "status": "insufficient_complete_repetitions"})
                continue
            x = np.column_stack([np.ones(len(train)), train.previous_y, train.previous_u]).astype(float)
            if np.linalg.matrix_rank(x) < 3:
                results.append({**row, "status": "rank_deficient"})
                continue
            coefficients = np.linalg.lstsq(x, train[output].to_numpy(), rcond=None)[0]
            prediction = np.column_stack([np.ones(len(test)), test.previous_y, test.previous_u]) @ coefficients
            residual = prediction - test[output].to_numpy()
            persistence = test.previous_y.to_numpy() - test[output].to_numpy()
            rollout_errors = []
            for _, trial in test.groupby("trial_id"):
                yhat = float(trial.previous_y.iloc[0])
                for previous_u, observed in zip(trial.previous_u, trial[output], strict=True):
                    yhat = coefficients[0] + coefficients[1] * yhat + coefficients[2] * previous_u
                    if not np.isfinite(yhat) or abs(yhat) > 1e12:
                        rollout_errors = []
                        break
                    rollout_errors.append((yhat - observed) ** 2)
            row.update(status="fitted", intercept=float(coefficients[0]), a=float(coefficients[1]),
                       b=float(coefficients[2]), test_rmse=float(np.sqrt(np.mean(residual**2))),
                       persistence_rmse=float(np.sqrt(np.mean(persistence**2))),
                       rollout_rmse=float(np.sqrt(np.mean(rollout_errors))) if rollout_errors else None)
            results.append(row)
    return results


def report_campaign(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    frame = pd.read_parquet(run_dir / "windowed.parquet")
    model_frame = pd.read_parquet(run_dir / "model_frame.parquet")
    status = read_json(run_dir / "run.json")
    meta = read_json(run_dir / "meta.json")
    analysis_files = [Path(__file__), Path(__file__).with_name("aggregate.py"), Path(__file__).with_name("campaign.py")]
    meta["analysis_source_sha256"] = {}
    for source in analysis_files:
        meta["analysis_source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        destination = run_dir / "source_analysis" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    write_json(run_dir / "meta.json", meta)
    quality = read_json(run_dir / "qc.json")
    plots = run_dir / "plots"
    plots.mkdir(exist_ok=True)
    if frame.empty:
        path = run_dir / "report.md"
        path.write_text(f"Campaign status: {status['status']}. No measurement windows were saved.\n")
        return path
    levels, swarms, plot_paths = [], [], []
    for directory in trial_dirs(run_dir / "raw"):
        info = read_json(directory / "trial.json")
        trial = info["trial"]
        tid, factors = trial["trial_id"], trial["factors"]
        data = frame[frame.trial_id == tid].sort_values("t_rel_s")
        if data.empty:
            continue
        if factors.get("kind") == "swarm":
            summary = info.get("windows", {}).get("measure", {}).get("swarm")
            if summary:
                aggregate = model_frame[model_frame.trial_id == tid].iloc[0]
                swarms.append({"model_label": trial["model_label"], "trial_id": tid,
                    "rep": trial["rep"], **{k: v for k, v in summary.items() if k not in {"counts", "synthesis", "worker_errors"}},
                    "power_mean_w": aggregate.power_mean_w,
                    "energy_wh": aggregate.energy_wh,
                    "ttft_ms_mean": aggregate.ttft_ms_mean,
                    "waiting_mean": aggregate.waiting_mean,
                    "running_mean": aggregate.running_mean})
            continue
        axis = factors.get("control_axis")
        if not axis:
            continue
        # Millisecond-sized remainder bins are valid accounting intervals, but their
        # individual rates do not represent a useful one-second trace for a plot.
        plotted = data[data.duration_s >= .5]
        if plotted.empty:
            plotted = data
        for label, segment in data.groupby("segment_label", sort=False):
            # Tail means use real interval durations; do not overweight a tiny final bin.
            tail_end = float((segment.t_rel_s + segment.duration_s).max())
            cutoff = tail_end - 10
            tail = segment[(segment.t_rel_s + segment.duration_s) > cutoff].copy()
            tail["tail_weight_s"] = np.minimum(tail.t_rel_s + tail.duration_s, tail_end) - np.maximum(tail.t_rel_s, cutoff)
            def mean(column):
                if column not in tail or tail[column].notna().sum() == 0:
                    return np.nan
                valid = tail[column].notna()
                return float(np.average(tail.loc[valid, column], weights=tail.loc[valid, "tail_weight_s"]))
            levels.append({"trial_id": tid, "model_label": trial["model_label"], "rep": trial["rep"],
                "control_axis": axis, "segment": label, "value": float(segment[axis].iloc[0]),
                "duration_s": float(segment.duration_s.sum()), "power_last10_w": mean("power_w"),
                "instant_last10_w": mean("power_instant_w"), "stream_chunks_s": mean("stream_chunks_per_s"),
                "running_mean": mean("mistralrs_sequences_running"), "waiting_mean": mean("mistralrs_sequences_waiting")})
        fig, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
        axes[0].step(plotted.t_rel_s, plotted[axis], where="post", color="black", label=axis)
        axes[0].set_ylabel("command")
        axes[1].plot(plotted.t_rel_s, plotted.get("power_w"), label="NVML reported W", color="tab:red")
        if "power_instant_w" in data:
            axes[1].plot(plotted.t_rel_s, plotted.power_instant_w, label="nvidia-smi instant W", alpha=.65)
        axes[1].set_ylabel("power [W]")
        if "stream_chunks_per_s" in data:
            axes[2].plot(plotted.t_rel_s, plotted.stream_chunks_per_s, label="streamed content chunks/s")
        axes[2].set_ylabel("output/s")
        for name, label in [("mistralrs_sequences_running", "running"), ("mistralrs_sequences_waiting", "waiting")]:
            if name in data:
                axes[3].plot(plotted.t_rel_s, plotted[name], label=label)
        axes[3].set_ylabel("sequences")
        for name, label in [("host_cpu_pct", "host CPU %"), ("process_cpu_pct", "server CPU %, sum of cores")]:
            if name in data:
                axes[4].plot(plotted.t_rel_s, plotted[name], label=label)
        axes[4].set_ylabel("CPU [%]")
        for name, label in [("ttft_ms_mean", "first content latency"), ("latency_ms_mean", "completion latency")]:
            if name in data:
                axes[5].plot(plotted.t_rel_s, plotted[name], label=label)
        axes[5].set_ylabel("latency [ms]")
        axes[5].set_xlabel("seconds since measurement start; latency grouped by request completion")
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(loc="upper right")
        axes[0].set_title(f"{trial['model_label']} / live {axis} / repetition {trial['rep']}")
        fig.tight_layout()
        path = plots / f"control_{tid}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        plot_paths.append(path)
    level_frame = pd.DataFrame(levels)
    level_frame.to_csv(run_dir / "control_levels.csv", index=False)
    effects = []
    if not level_frame.empty:
        for (model, axis, rep), group in level_frame.groupby(["model_label", "control_axis", "rep"]):
            baseline = group[group.value == group.value.iloc[0]]
            for value, high in group[group.value != group.value.iloc[0]].groupby("value"):
                effects.append({"model_label": model, "control_axis": axis, "rep": rep,
                    "baseline_value": float(baseline.value.iloc[0]), "value": value,
                    "baseline_power_w": baseline.power_last10_w.mean(), "power_w": high.power_last10_w.mean(),
                    "delta_power_w": high.power_last10_w.mean() - baseline.power_last10_w.mean(),
                    "stream_chunks_s": high.stream_chunks_s.mean(),
                    "delta_stream_chunks_s": high.stream_chunks_s.mean() - baseline.stream_chunks_s.mean()})
    effects_frame = pd.DataFrame(effects)
    effects_frame.to_csv(run_dir / "control_effects.csv", index=False)
    swarm_frame = pd.DataFrame(swarms)
    if not swarm_frame.empty:
        swarm_frame["speedup"] = np.nan
        for (_, _), group in swarm_frame.groupby(["model_label", "rep"]):
            baseline = group[(group.concurrency == 1) & group.complete]
            if not baseline.empty:
                mask = group.complete
                swarm_frame.loc[group.index[mask], "speedup"] = float(baseline.duration_s.iloc[0]) / group.loc[mask, "duration_s"]
        swarm_frame.to_csv(run_dir / "swarm_summary.csv", index=False)
        complete_swarms = swarm_frame[swarm_frame.complete]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for model, group in complete_swarms.groupby("model_label"):
            grouped = group.groupby("concurrency")
            for ax, column in zip(axes, ("speedup", "accuracy", "power_mean_w"), strict=True):
                means = grouped[column].mean()
                ax.plot(means.index, means.values, "o-", label=model)
                ax.set_xlabel("concurrent agent sessions")
                ax.set_ylabel(column)
                ax.grid(alpha=.2)
                ax.legend(fontsize=7)
        axes[0].set_ylabel("speedup vs one agent")
        axes[1].set_ylabel("verified report accuracy")
        axes[1].set_ylim(0, 1.05)
        axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axes[2].set_ylabel("mean reported power [W]")
        fig.tight_layout()
        path = plots / "swarm_comparison.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        plot_paths.append(path)
    fits = fit_arx_demo(frame)
    write_json(run_dir / "fit_arx_demo.json", fits)
    pd.DataFrame(fits).to_csv(run_dir / "fit_arx_demo.csv", index=False)
    power_fits = [f for f in fits if f.get("status") == "fitted"
                  and f["input"] == "arrival_rate" and f["output"] == "power_w"]
    if power_fits:
        fig, axes = plt.subplots(len(power_fits), 1, figsize=(11, 3.5 * len(power_fits)), sharex=True)
        for ax, fit in zip(np.atleast_1d(axes), power_fits, strict=True):
            test = frame[(frame.model_label == fit["model_label"]) & (frame.rep == 2)
                         & (frame.control_axis == "arrival_rate") & (frame.duration_s >= .95)].sort_values("t_rel_s").copy()
            test["previous_y"] = test.power_w.shift()
            test["previous_u"] = test.arrival_rate.shift()
            test = test.dropna(subset=["power_w", "previous_y", "previous_u"])
            prediction = fit["intercept"] + fit["a"] * test.previous_y + fit["b"] * test.previous_u
            ax.plot(test.t_rel_s, test.power_w, label="observed NVML W", color="black", linewidth=1)
            ax.plot(test.t_rel_s, prediction, label="conditional one-step prediction", color="tab:red", alpha=.8)
            if fit.get("rollout_rmse") is not None:
                yhat = float(test.previous_y.iloc[0])
                rollout = []
                for value in test.previous_u:
                    yhat = fit["intercept"] + fit["a"] * yhat + fit["b"] * value
                    rollout.append(yhat)
                ax.plot(test.t_rel_s, rollout, label="free-running rollout", color="tab:blue", linestyle="--")
            ax.set_title(f"{fit['model_label']} / held-out repetition two")
            ax.set_ylabel("reported power [W]")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        np.atleast_1d(axes)[-1].set_xlabel("time since measurement start [s]; arrival command 2 → 8 → 2 → 16 → 2 requests/s")
        fig.tight_layout()
        path = plots / "arx_arrival_power.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        plot_paths.append(path)
    requests = pd.read_parquet(run_dir / "requests.parquet")
    errors = int((requests.status != "ok").sum())
    timeouts = sum(q.get("cooldown_timed_out", False) for q in quality.values())
    sources = requests.token_count_source.value_counts().to_dict() if "token_count_source" in requests else {}
    lines = [f"**Preliminary control and agent-swarm results: {meta['run_id']}**", "",
        f"Status: `{status['status']}`. Saved {len(quality)} measured trials of {status['planned_trials']} planned; "
        f"{len(requests)} requests, {errors} errors/cancellations. "
        f"GPU campaign elapsed time: {status['elapsed_minutes']:.1f} minutes.", "",
        "These experiments change request admission and per-request output length while each mistral.rs model remains loaded. "
        "Engine batching and prefill settings remain fixed. Power channels are provisional measurements; "
        "external power data will be aligned later using UTC and monotonic event timestamps.", "",
        f"Recorded output count sources: `{sources}`. Live throughput plots count streamed content chunks, "
        "which are a throughput proxy and can differ from model tokens, especially during reasoning. "
        f"{timeouts} trial cooldowns timed out; baseline and thermal effects remain visible in the raw telemetry.", "",
        "Control comparisons use the last ten seconds of each available segment. Higher-level power is compared "
        "with the mean of repeated low-level segments in the same trial. Differences between repetitions show drift and variability. "
        "Trace plots omit remainder bins shorter than half a second; those intervals remain in the raw data and duration-weighted accounting.", ""]
    if meta.get("resumes"):
        lines += [f"The campaign resumed {len(meta['resumes'])} time(s) from checkpoints. "
                  f"Active runtime excludes recovery downtime; wall elapsed time was {status.get('wall_elapsed_minutes', 0):.1f} minutes. "
                  "Interrupted trial logs are preserved in `interrupted/`, and unfinished trials were rerun. "
                  "Collection source snapshots are retained for each session; final analysis sources are archived separately.", ""]
    if not effects_frame.empty:
        lines += ["| Model | Control | Level | Mean Δ reported W | Difference across repetitions |", "|---|---|---:|---:|---:|"]
        for (model, axis, value), group in effects_frame.groupby(["model_label", "control_axis", "value"]):
            spread = group.delta_power_w.max() - group.delta_power_w.min()
            variability = f"{spread:.1f} W" if group.rep.nunique() > 1 else "one repetition"
            lines.append(f"| {model} | {axis} | {value:g} | {group.delta_power_w.mean():+.1f} | {variability} |")
        lines.append("")
    if not swarm_frame.empty:
        task_count = int(swarm_frame.task_count.iloc[0])
        lines += [f"The swarm runs {task_count} fixed incident reports through extraction and verification turns, then synthesizes "
                  f"the combined counts. Accuracy is exact-match correctness over all {task_count} expected reports. "
                  "Accuracy scores the verified worker facts; coordinator prose is saved for review. "
                  "Speedup, accuracy and power averages below use complete workflows. Partial batches remain in the CSV "
                  "and are identified separately from model mistakes.", "",
                  "| Model | Agents | Complete/attempted batches | Mean speedup | Mean accuracy | Mean reported W |", "|---|---:|---:|---:|---:|---:|"]
        for (model, count), group in swarm_frame.groupby(["model_label", "concurrency"]):
            complete = group[group.complete]
            if complete.empty:
                lines.append(f"| {model} | {count} | 0/{len(group)} | — | — | — |")
            else:
                lines.append(f"| {model} | {count} | {len(complete)}/{len(group)} | {complete.speedup.mean():.2f}× | {complete.accuracy.mean():.1%} | {complete.power_mean_w.mean():.1f} |")
        lines.append("")
    lines += ["The ARX demonstration fits `y[t] = c + a*y[t-1] + b*u[t-1]` on repetition one and evaluates "
              "repetition two separately for each model, input and output. It exports one-step prediction RMSE, "
              "a persistence baseline, and a free-running rollout RMSE. Previous measured output is available "
              "only to the one-step predictor. Fit quality is a measured outcome, not a campaign acceptance gate.", "",
              "Artifacts: [control levels](control_levels.csv), [control effects](control_effects.csv), "
              "[ARX demonstration](fit_arx_demo.json), [raw trial files](raw/)."]
    fitted = [f for f in fits if f.get("status") == "fitted"]
    if fitted:
        lines += ["", "| Model | Input | Output | One-step test RMSE | Persistence RMSE | Rollout RMSE |",
                  "|---|---|---|---:|---:|---:|"]
        for fit in fitted:
            rollout = f"{fit['rollout_rmse']:.2f}" if fit.get("rollout_rmse") is not None else "unbounded"
            lines.append(f"| {fit['model_label']} | {fit['input']} | {fit['output']} | {fit['test_rmse']:.2f} | {fit['persistence_rmse']:.2f} | {rollout} |")
    if not swarm_frame.empty:
        lines.append("[Swarm comparisons](swarm_summary.csv) and per-turn prompts/responses in `raw/*/swarm_results.jsonl`.")
    for path in plot_paths:
        lines.extend(["", f"![{path.stem}](plots/{path.name})"])
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
