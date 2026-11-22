**Experiment audit, 22 November 2026**

This audit describes the saved November 8 experiments and the implementation before the live-control
campaign changes. The repository's immediate purpose is experiment execution, control-signal injection,
and telemetry collection. External power is recorded separately; the fitting examples demonstrate
identification plumbing, so model-validation limitations are not blockers for preliminary results.
The subsequent campaign implementation corrects the segmentation, counter differencing, and cooldown
QC findings below, adds continuous admission control and Linux telemetry, and archives its source.

The saved experiments demonstrate a working collection pipeline and useful preliminary workload effects. They do not yet establish a validated plant model, power estimator, or controller. This audit covers all five local runs in `data/runs`, their raw trial files, saved fits, and the current implementation. All runs were collected on 8 November using mistral.rs 0.9.5. The README identifies the platform as an RTX 3080 10 GB under WSL2.

There are 15 trials, 2,949 recorded requests including warmup, and approximately 303 seconds of measurement. Every saved request has status `ok`; run status files show completion and collector error files are empty. Raw trial Parquet files concatenate exactly to the run files, and rerunning aggregation in temporary directories reproduces the saved windowed frames, model frames, and QC tables exactly.

| Saved run | Method | Coverage and principal result |
|---|---|---|
| `smoke-2` | Seeded discrete Latin-hypercube sampling plus an anchor; fixed concurrent clients | Four 8-second settings on Qwen2.5 0.5B. Recalculated throughput proxy spans 255–514/s at 187–234 W. |
| `smoke-2b-1` | Same workload protocol for Qwen3.5 2B | Two 10-second settings; 248–283/s at 296–307 W. Both actually use concurrency 1. |
| `model-compare-1` | Matched workload anchors across three deployments | Two 8-second trials per model. The 0.5B deployment has the highest throughput and lowest reported power. |
| `steps-1` | Poisson arrivals at 2 → 8 → 2 → 16 → 2 requests/s | One trial with five approximately 20-second segments. Mean power rises from roughly 145–151 W at the low level to 186 W and 212 W at the higher levels. |
| `telemetry-1` | 10-second idle, 30-second load, 10-second idle; eight concurrent clients | One trial each for 0.5B and 4B. Initial idle is roughly 36 W; load is 200 W and 324 W; power remains elevated during the short recovery interval. |

The collection method combines NVML at a target 20 Hz, engine Prometheus metrics at 5 Hz, and nvidia-smi power sampling at 2 Hz or 5 Hz. Request timing records time to first response content, completion latency, and gaps between streamed chunks. The pipeline builds one-second modelling frames and segment aggregates. The implemented fits are ARIMAX with an AIC-selected order, static linear least squares labelled grey-box, and first-order-plus-delay step responses.

The following comparison uses the complete recorded measurement windows, rather than the saved segment bin assignments. Power is a time-weighted integral of raw NVML `power_w`, with interpolation at the window boundaries. Output counts are assigned by request completion timestamp. The two anchors are `(concurrency, prompt length, output length, temperature) = (1, 128, 16, 0)` and `(2, 512, 32, 0.7)`; there is one observation per anchor and model.

| Deployment | Mean reported power | Output proxy/s | Output proxy/reported joule |
|---|---:|---:|---:|
| Qwen2.5 0.5B, BF16 | 206.6 W | 262.5 | 1.270 |
| Qwen3.5 2B, q4k | 291.5 W | 249.8 | 0.857 |
| Qwen3 4B, q4k | 329.0 W | 174.9 | 0.532 |

Here “output proxy” means nonempty streamed chunks: every request has empty server `usage`, so the workload code substitutes chunk counts for completion tokens. All recorded chunk counts equal the requested output length, which supports their use as a pilot proxy, but does not independently validate token accounting. Prompt-length QC likewise checks local tokenization rather than server-reported usage. Model family, architecture, precision, and engine settings differ: the 2B loader uses a much smaller batching budget, and KV-cache budgets also differ. These figures compare deployments; they cannot isolate a model-size effect. Both anchors also change several workload factors together.

The material audit findings are:

1. **Cooldown QC hides 13 timeouts out of 15 trials.** Every saved QC row says `cooldown_timed_out: false`, whereas raw trial metadata records 13 failures. Aggregation reads a top-level `cooldown` key, but the persisted value is under `windows.cooldown`. Short warmups, failed cooldowns, and several noisy initial baselines weaken steady-state and cross-model claims. Missing-sample and throttle QC also count the entire trial against measurement duration; actual measurement sampling is approximately 19.8–20.0 Hz. See [aggregate.py](../src/rtic/aggregate.py), `_qc_trial`, and each `raw/<trial>/trial.json`.

2. **Segment boundaries and energy integration bias the saved summaries.** Comparing integer bin starts with slightly later segment starts excludes the first bin of each segment and includes mixed or partial bins at its end. In `telemetry-1`, 512 load output chunks are attributed to `idle_pre`; direct timestamp assignment gives zero idle completions. Saved comparison throughput is 235, 225, and 156/s, versus 262.5, 249.8, and 174.9/s using full windows. Trapezoidal integration of one-second bin means also spans one interval fewer than the reported bin-count duration. See [aggregate.py](../src/rtic/aggregate.py), segment selection and `_energy_wh`.

3. **Power channels disagree without an independent reference.** Across the six comparison trials, cumulative NVML energy deltas are 21.3–23.8% lower than the integral of reported NVML power over the same windows. This supports investigating telemetry definitions, scale, and lag; it does not identify either channel as ground truth. No external meter rows are saved. Software power-cap throttle flags appear throughout the 2B and 4B comparison measurement windows despite a recorded 370 W power limit; their effect should be investigated before interpreting model differences.

4. **The saved model fits are insufficient for control.** Both static fits report `R² = 1`, but estimate six parameters from only four observations in `smoke-2` and two observations in the 2B comparison. Their design matrices have ranks four and two, so coefficients are not uniquely identified. The smoke ARIMAX has held-out RMSE 113 W, versus 10.5 W for a constant last-observation baseline. The 2B ARIMAX uses nine training seconds from one trial and nine test seconds from another: RMSE is 10.2 W, versus 11.5 W for that baseline. Its five exogenous features have training rank two. Trial traces are concatenated across physical gaps, and observed throughput is supplied as future exogenous information. These fits do not establish a model that predicts power from commanded knobs alone. See [fit.py](../src/rtic/fit.py).

5. **Dynamic identification has weak fit quality and incomplete model inputs.** Power step fits have `R²` from −1.23 to 0.44; thermal fits range from −0.30 to 0.035. Some estimated power time constants are 0.01–0.025 seconds after averaging into 0.25-second bins. Those values are not resolved by the fit data. Arrival-rate levels and other segment controls remain in raw trial definitions, but are absent from the exported step modelling frame. Within-bin counter `max − min` also misses increments between bins: for example, the 16 requests/s segment exports about 384 decode tokens/s versus about 485/s from boundary-interpolated cumulative counters. See [fit.py](../src/rtic/fit.py), [design.py](../src/rtic/design.py), and [aggregate.py](../src/rtic/aggregate.py).

6. **Full experimental coverage and provenance remain incomplete.** There are no saved runs of the larger repeated steady-state design or the longer model comparison. Kalman filtering, MPC, and cap-tracking validation remain project-plan items. Every run records commit `de1cb16`, which contains only the initial README and gitignore; the experiment implementation was committed later. Dirty-state information, GPU/driver identifiers, and checkpoint revisions are not preserved in run metadata, and `data/` is ignored by Git. Local artifact reproduction succeeds, but a checkout of the recorded commit cannot reproduce the pipeline.

The first priority is to repair timestamp-based aggregation, cumulative-counter differencing, token accounting, and QC, then regenerate summaries from the existing raw files. Next, collect repeated randomized anchors after a verified stable baseline, use longer thermal segments and repeated power steps, and evaluate identifiable per-model fits against simple held-out baselines. Independent power measurement is needed before claiming reconstructed true power or validated energy efficiency.

The audit calculations for all 23 segments are saved in [experiment_audit_windows.csv](experiment_audit_windows.csv). They retain each recorded start/end timestamp, workload setting, integrated reported power, cumulative energy delta, completed output proxy, and request-weighted latency. Model-comparison means above divide summed output and energy by summed duration. Completion counts cover requests ending inside each segment; they are not a reconstruction of individual token emission times. All original experiment artifacts and pipeline source files were preserved.
