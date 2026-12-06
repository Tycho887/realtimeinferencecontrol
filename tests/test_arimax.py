import json

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from analysis.arimax import (
    HORIZONS,
    INITIAL_OBSERVATIONS,
    POWER_SCALE,
    Trace,
    align_trial,
    fit_candidate,
    forecast_trace,
    load_manifest,
    prepare_trials,
)
from experiment import ARRIVAL_DWELLS, ARRIVAL_RATES, arrival_schedule


def test_archived_split_uses_matching_model_and_repetition(tmp_path):
    def row(trial_id, model, rep, axis="arrival_rate"):
        return {"trial_id": trial_id, "model_label": model, "rep": rep,
                "kind": "controls", "control_axis": axis}

    pd.DataFrame([
        row("t3", "large", 2), row("t2", "large", 1),
        row("t1", "small", 1), row("t4", "large", 1, "concurrency"),
    ]).to_parquet(tmp_path / "trials.parquet", index=False)
    for trial in ("t2", "t3"):
        raw = tmp_path / "raw" / trial
        raw.mkdir(parents=True)
        data = {"trial": {"trial_id": trial, "factors": {"control_axis": "arrival_rate"}, "segments": []},
                "engine": {"model": {"label": "large"}, "max_seqs": 8},
                "trial_error": ""}
        (raw / "trial.json").write_text(json.dumps(data))

    split, _ = load_manifest(tmp_path, True, archived_model="large")
    assert list(split.items()) == [("t2", "train"), ("t3", "test")]
    with pytest.raises(ValueError, match="expected two arrival-rate repetitions"):
        load_manifest(tmp_path, True, archived_model="small")

    data["engine"]["max_seqs"] = 4
    (raw / "trial.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different deployment"):
        load_manifest(tmp_path, True, archived_model="large")


def test_schedule_balances_levels_and_dwells():
    blocks = arrival_schedule(13)
    assert blocks == arrival_schedule(13)
    assert blocks != arrival_schedule(14)
    assert {(s.arrival_rate, s.duration_s) for s in blocks} == {
        (rate, dwell) for rate in ARRIVAL_RATES for dwell in ARRIVAL_DWELLS
    }
    assert all(one.arrival_rate != two.arrival_rate for one, two in zip(blocks, blocks[1:]))


def test_alignment_integrates_controls_and_power_by_timestamp():
    times = np.arange(-0.1, 4.1, 0.05)
    power = pd.DataFrame({"ts_perf": times, "power_w": 20 + 10 * times})
    control = pd.DataFrame({"ts_perf": [0.0, 0.25, 2.4], "mode": "open",
                            "arrival_rate": [2, 6, 10], "segment_label": ["a", "b", "a"]})
    frame = align_trial(power, control, {"start_perf": 0.0, "end_perf": 4.0})
    assert frame["rate_rps"].to_list() == pytest.approx([5, 6, 8.4, 10])
    assert frame["power_w"].to_list() == pytest.approx([25, 35, 45, 55])


def test_invalid_power_breaks_a_trace_and_trials_start_independently(tmp_path):
    rows, controls, trials = [], [], {}
    for trial_id, bad in (("one", True), ("two", False)):
        t = np.round(np.arange(-0.1, 64.1, 0.05), decimals=2)
        values = np.full(len(t), 40.0 if bad else 80.0)
        if bad:
            values[(t > 31.2) & (t < 31.6)] = np.nan
        rows.extend({"trial_id": trial_id, "source": "nvml", "ts_perf": time, "power_w": power}
                    for time, power in zip(t, values, strict=True))
        controls.append({"trial_id": trial_id, "phase": "measure", "mode": "open",
                         "ts_perf": 0.0, "arrival_rate": 2.0 if bad else 12.0})
        trials[trial_id] = {"windows": {"measure": {"start_perf": 0.0, "end_perf": 64.0}}}
    pd.DataFrame(rows).to_parquet(tmp_path / "telemetry.parquet")
    pd.DataFrame(controls).to_parquet(tmp_path / "controls.parquet")
    traces, bins = prepare_trials(tmp_path, trials, ["one", "two"])
    assert bins.loc[~bins["valid"], "bin"].tolist() == [31]
    assert [(trace.trial_id, trace.bins["bin"].iloc[0]) for trace in traces] == [
        ("one", 7), ("one", 39), ("two", 7),
    ]
    assert traces[2].design[0, 1:] == pytest.approx([1.2] * 8)
    assert traces[2].power == pytest.approx([0.8] * len(traces[2].power))


def test_exported_rollout_replays_statsmodels_without_future_power():
    rng = np.random.default_rng(19)
    x = np.column_stack([np.ones(160), rng.choice([0.2, 0.4, 0.8, 1.2], 160)])
    residual = np.zeros(len(x))
    for i, noise in enumerate(rng.normal(scale=0.1, size=len(x) - 1), start=1):
        residual[i] = 0.7 * residual[i - 1] + noise
    y = x @ np.array([0.8, 0.5]) + residual
    bins = pd.DataFrame({"bin": np.arange(len(x)), "rate_rps": x[:, 1] * 10})
    trace = Trace("example", 0, bins, x, y)
    other = Trace("second", 0, bins, x, y + 0.01)
    model, record = fit_candidate([trace, other], 1, 0, 0)
    assert record["status"] == "fit"

    reference = SARIMAX(y[:INITIAL_OBSERVATIONS], exog=x[:INITIAL_OBSERVATIONS],
                        order=(1, 0, 0), initialization="stationary")
    fitted = reference.filter([model["parameters"][name] for name in reference.param_names])
    expected = fitted.forecast(max(HORIZONS), exog=x[INITIAL_OBSERVATIONS:INITIAL_OBSERVATIONS + max(HORIZONS)])
    forecasts, rollout = forecast_trace(model, trace, np.asarray(model["regression"]))
    assert [f["arimax_w"] for f in forecasts[:len(HORIZONS)]] == pytest.approx(
        [expected[h - 1] * POWER_SCALE for h in HORIZONS]
    )
    changed = y.copy()
    changed[INITIAL_OBSERVATIONS:] += 10
    perturbed = Trace(trace.trial_id, trace.index, bins, x, changed)
    changed_forecast, changed_rollout = forecast_trace(model, perturbed, np.asarray(model["regression"]))
    assert [f["arimax_w"] for f in forecasts[:len(HORIZONS)]] == [
        f["arimax_w"] for f in changed_forecast[:len(HORIZONS)]
    ]
    assert [row["arimax_w"] for row in rollout] == [row["arimax_w"] for row in changed_rollout]
